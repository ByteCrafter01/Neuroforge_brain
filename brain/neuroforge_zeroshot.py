import serial
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib
import faiss
import json
import clip
import time
import threading
import cv2
import mne
from collections import deque

PORT           = "/dev/ttyUSB0"
BAUD           = 115200
SAMPLE_RATE    = 256
RECORD_SEC     = 3
RECORD_SIZE    = SAMPLE_RATE * RECORD_SEC
CONFIDENCE_THR = 0.75
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class EEGNet(nn.Module):
    def __init__(self, input_size=63*65, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 256), nn.ReLU(),
            nn.BatchNorm1d(256), nn.Dropout(0.6),
            nn.Linear(256, 128), nn.ReLU(),
            nn.BatchNorm1d(128), nn.Dropout(0.6),
            nn.Linear(128, num_classes)
        )
    def forward(self, x): return self.net(x)

class EEGNetZeroShot(nn.Module):
    def __init__(self, base, clip_dim=768):
        super().__init__()
        self.base = base
        self.proj = nn.Sequential(
            nn.Linear(3, 128), nn.ReLU(), nn.Linear(128, clip_dim)
        )
    def forward(self, x):
        logits = self.base(x)
        emb    = F.normalize(self.proj(logits), dim=-1)
        return emb, logits

def load_all():
    print("  Loading EEGNet...")
    base = EEGNet().to(DEVICE)
    base.load_state_dict(torch.load("final_model.pth",
                         map_location=DEVICE, weights_only=True))
    base.eval()
    model = EEGNetZeroShot(base).to(DEVICE)
    model.eval()
    scaler = joblib.load("scaler.pkl")
    le     = joblib.load("label_encoder.pkl")
    print("  ✓ EEGNet loaded")

    print("  Loading CLIP...")
    clip_model, _ = clip.load("ViT-L/14", device=DEVICE)
    clip_model.eval()
    print("  ✓ CLIP loaded")

    print("  Loading concept database...")
    index    = faiss.read_index("concept_index.faiss")
    concepts = json.load(open("concepts.json"))
    print(f"  ✓ {len(concepts)} concepts loaded")

    print("  Loading Stable Diffusion...")
    try:
        from diffusers import StableDiffusionPipeline
        pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=torch.float16
        ).to(DEVICE)
        pipe.safety_checker = None
        print("  ✓ Stable Diffusion loaded")
    except Exception as e:
        print(f"  ⚠ SD not available — using placeholders")
        pipe = None

    return model, scaler, le, clip_model, index, concepts, pipe

def preprocess_eeg(raw_samples, scaler, target_shape=(63, 65)):
    n_ch = target_shape[0]
    info = mne.create_info(
        ch_names=[f"EEG{i:03d}" for i in range(n_ch)],
        sfreq=SAMPLE_RATE, ch_types="eeg"
    )
    eeg_multi = np.tile(raw_samples, (n_ch, 1))
    raw       = mne.io.RawArray(eeg_multi, info, verbose=False)
    raw.resample(128, verbose=False)
    raw.filter(1., 40., method='iir', verbose=False)
    raw.notch_filter(50, method='iir', verbose=False)
    data = raw.get_data()
    t    = target_shape[1]
    if data.shape[1] >= t:
        data = data[:, :t]
    else:
        data = np.pad(data, ((0,0),(0, t-data.shape[1])))
    flat = data.reshape(1, -1)
    return scaler.transform(flat)

@torch.no_grad()
def predict_word(eeg_flat, model, index, concepts):
    x               = torch.tensor(eeg_flat, dtype=torch.float32).to(DEVICE)
    emb, logits     = model(x)
    probs           = torch.softmax(logits, dim=-1)
    base_pred       = probs.argmax().item()
    base_conf       = probs.max().item()
    base_words      = {0: "fire", 1: "water", 2: "apple"}
    base_word       = base_words.get(base_pred, "unknown")
    emb_np          = emb.cpu().numpy().astype(np.float32)
    scores, indices = index.search(emb_np, 5)
    results = [(concepts[idx], float(s))
               for s, idx in zip(scores[0], indices[0])]
    if base_conf > 0.85:
        for i, (w, s) in enumerate(results):
            if w == base_word:
                results[i] = (w, min(s*1.2, 1.0))
        results.sort(key=lambda x: x[1], reverse=True)
    return results, base_word, base_conf

def generate_image(word, pipe):
    if pipe is None:
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        img[:] = (30, 30, 80)
        cv2.putText(img, word.upper(),
                    (50, 280), cv2.FONT_HERSHEY_SIMPLEX,
                    2, (255,255,255), 4)
        return img
    prompt = (f"a stunning photorealistic image of {word}, "
              f"dramatic lighting, 8k, highly detailed")
    result = pipe(prompt, num_inference_steps=25, guidance_scale=8.0)
    import PIL
    return cv2.cvtColor(np.array(result.images[0]), cv2.COLOR_RGB2BGR)

class Display:
    def __init__(self):
        self.img=None; self.word=None; self.conf=0.0
        self.top5=[]; self.eeg_buf=deque([0.0]*512,maxlen=512)
        self.W=1920; self.H=1080; self.wave_h=140

    def update(self, word, conf, top5, img):
        self.word=word; self.conf=conf; self.top5=top5; self.img=img

    def push_eeg(self, v): self.eeg_buf.append(v)

    def render(self):
        f=np.zeros((self.H,self.W,3),dtype=np.uint8); f[:]=(5,10,20)
        cv2.putText(f,"NEUROFORGE",(40,58),cv2.FONT_HERSHEY_SIMPLEX,1.8,(255,200,0),3,cv2.LINE_AA)
        cv2.putText(f,"Think It. Forge It. See It.",(44,90),cv2.FONT_HERSHEY_SIMPLEX,0.65,(70,70,70),1,cv2.LINE_AA)
        cv2.line(f,(0,102),(self.W,102),(20,40,70),1)
        iw=int(self.W*0.60); ih=self.H-self.wave_h-112
        if self.img is not None:
            img_r=cv2.resize(self.img,(iw,ih))
            f[112:112+ih,0:iw]=img_r
            cv2.rectangle(f,(0,112),(iw,112+ih),(255,200,0),2)
        else:
            cv2.rectangle(f,(0,112),(iw,112+ih),(15,30,50),-1)
            cv2.putText(f,"Awaiting thought...",(iw//2-160,112+ih//2),cv2.FONT_HERSHEY_SIMPLEX,1.0,(50,50,50),2,cv2.LINE_AA)
        px=int(self.W*0.63)
        if self.word:
            cv2.putText(f,"You thought:",(px,160),cv2.FONT_HERSHEY_SIMPLEX,0.85,(200,200,200),1,cv2.LINE_AA)
            cv2.putText(f,self.word.upper(),(px,255),cv2.FONT_HERSHEY_SIMPLEX,2.5,(50,170,255),5,cv2.LINE_AA)
            bw=self.W-px-50; fill=int(bw*min(self.conf,1.0))
            cv2.rectangle(f,(px,275),(px+bw,305),(20,40,60),-1)
            cv2.rectangle(f,(px,275),(px+fill,305),(50,170,255),-1)
            cv2.putText(f,f"Confidence: {self.conf*100:.0f}%",(px,330),cv2.FONT_HERSHEY_SIMPLEX,0.75,(200,200,200),1,cv2.LINE_AA)
            cv2.putText(f,"Top matches:",(px,390),cv2.FONT_HERSHEY_SIMPLEX,0.65,(100,100,100),1,cv2.LINE_AA)
            for i,(w,s) in enumerate(self.top5[:5]):
                col=(50,170,255) if i==0 else (80,80,80)
                cv2.putText(f,f"{i+1}. {w:15s} {s*100:.0f}%",(px,420+i*35),cv2.FONT_HERSHEY_SIMPLEX,0.65,col,1,cv2.LINE_AA)
        else:
            cv2.putText(f,"WAITING...",(px,200),cv2.FONT_HERSHEY_SIMPLEX,1.2,(50,50,50),2,cv2.LINE_AA)
            hints=["fire","water","ocean","lion","love","mountain","dragon","music","space","peace"]
            cv2.putText(f,"Try thinking of:",(px,310),cv2.FONT_HERSHEY_SIMPLEX,0.6,(40,40,40),1,cv2.LINE_AA)
            for i,h in enumerate(hints):
                cv2.putText(f,f"• {h}",(px+(i%2)*150,340+(i//2)*30),cv2.FONT_HERSHEY_SIMPLEX,0.55,(40,40,40),1,cv2.LINE_AA)
        wy=self.H-self.wave_h
        eeg=np.array(list(self.eeg_buf)); eeg=eeg-eeg.mean()
        mx=np.abs(eeg).max()+1e-6; eeg=eeg/mx*(self.wave_h//2-15)
        mid=wy+self.wave_h//2
        pts=[(int(i*self.W/len(eeg)),int(mid-v)) for i,v in enumerate(eeg)]
        cv2.line(f,(0,wy),(self.W,wy),(20,40,70),1)
        for i in range(1,len(pts)): cv2.line(f,pts[i-1],pts[i],(255,200,0),1)
        return f

class ArduinoReader:
    def __init__(self,port,baud):
        self.buf=deque(maxlen=RECORD_SIZE*2); self.running=False
        self.connected=False; self._lock=threading.Lock()
        self.port=port; self.baud=baud
    def start(self):
        self.running=True
        threading.Thread(target=self._read,daemon=True).start()
    def _read(self):
        try:
            ser=serial.Serial(self.port,self.baud,timeout=2)
            time.sleep(2); ser.flushInput(); self.connected=True
            print(f"  ✓ Arduino on {self.port}")
            while self.running:
                try:
                    line=ser.readline().decode("utf-8",errors="ignore").strip()
                    if "," in line:
                        parts=line.split(",")
                        if len(parts)==2:
                            raw=float(parts[1]); uv=(raw/1023.0*5000.0)-2500.0
                            with self._lock: self.buf.append(uv)
                except Exception: pass
        except Exception as e:
            print(f"  ✗ Arduino: {e}"); self.connected=False
    def get_window(self):
        with self._lock: d=list(self.buf)
        if len(d)<RECORD_SIZE: return None
        return np.array(d[-RECORD_SIZE:],dtype=np.float32)

def main():
    print("="*55)
    print("  NeuroForge — Zero Shot Live (95 concepts)")
    print("="*55)
    model,scaler,le,clip_model,index,concepts,pipe = load_all()
    display=Display(); reader=ArduinoReader(PORT,BAUD)
    reader.start()
    print("\n  Waiting for Arduino...")
    for _ in range(10):
        if reader.connected: break
        time.sleep(1)
    if not reader.connected:
        print(f"  ✗ Cannot connect to {PORT}"); return
    cv2.namedWindow("NeuroForge",cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("NeuroForge",cv2.WND_PROP_FULLSCREEN,cv2.WINDOW_FULLSCREEN)
    print("\n  ✓ LIVE — Think of any concept!")
    print("  Press Q to quit\n")
    last_pred=0; gen_thread=None
    while True:
        window=reader.get_window()
        if window is not None: display.push_eeg(window[-1])
        now=time.time()
        if now-last_pred>=RECORD_SEC and window is not None:
            last_pred=now
            try:
                eeg_flat=preprocess_eeg(window,scaler)
                results,base_word,base_conf=predict_word(eeg_flat,model,index,concepts)
                top_word,top_score=results[0]
                print(f"  → {top_word.upper():15s} {top_score*100:.0f}%  (base: {base_word} {base_conf*100:.0f}%)")
                def gen_and_update(w,s,r):
                    img=generate_image(w,pipe); display.update(w,s,r,img)
                if top_score>=CONFIDENCE_THR:
                    if gen_thread is None or not gen_thread.is_alive():
                        gen_thread=threading.Thread(target=gen_and_update,args=(top_word,top_score,results),daemon=True)
                        gen_thread.start()
                else:
                    display.update(top_word,top_score,results,None)
            except Exception as e: print(f"  ⚠ Error: {e}")
        frame=display.render()
        cv2.imshow("NeuroForge",frame)
        if cv2.waitKey(16)&0xFF==ord('q'): break
    cv2.destroyAllWindows(); reader.running=False
    print("\n  Stopped.")

if __name__=="__main__":
    main()
