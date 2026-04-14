import os, json, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm
from neuroforge_combined_dataloader import build_combined_dataloaders

CONFIG = {
    "data_dir":        "./alljoined_data",
    "things_dir":      "./things-eeg2",
    "checkpoint_dir":  "./checkpoints",
    "batch_size":      512,       # Safe for all 4 GPUs
    "epochs":          50,
    "lr":              3e-4,       # Conservative for stability
    "weight_decay":    1e-4,
    "warmup_epochs":   2,          # Adjusted for 10-epoch run
    "eeg_channels":    64,
    "eeg_samples":     250,
    "embed_dim":       768,
    "temperature":     0.07,
    "device":          "cuda",
}
os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)

class EEGConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=kernel//2),
            nn.BatchNorm1d(out_ch), nn.GELU(), nn.Dropout(0.3)
        )
    def forward(self, x): return self.block(x)

class NICEEEGEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.conv = nn.Sequential(
            EEGConvBlock(config["eeg_channels"], 128, 7),
            EEGConvBlock(128, 256, 5),
            EEGConvBlock(256, 512, 3),
            EEGConvBlock(512, 512, 3),
            nn.AdaptiveAvgPool1d(64),
        )
        enc = nn.TransformerEncoderLayer(
            d_model=512, nhead=8, dim_feedforward=2048,
            dropout=0.1, activation='gelu',
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=6)
        self.proj = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 1024),
            nn.GELU(), nn.Dropout(0.3), nn.Linear(1024, config["embed_dim"])
        )
        self.cls = nn.Parameter(torch.randn(1, 1, 512) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, 65, 512) * 0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        B = x.shape[0]
        x = self.conv(x).permute(0, 2, 1)
        x = torch.cat([self.cls.expand(B,-1,-1), x], dim=1) + self.pos
        x = self.transformer(x)
        return F.normalize(self.proj(x[:,0]), dim=-1)

class ContrastiveLoss(nn.Module):
    """Fixed-temperature contrastive loss — avoids logit_scale NaN explosions."""
    def __init__(self, temp=0.07):
        super().__init__()
        self.temp = temp  # fixed, not learnable

    def forward(self, a, b):
        B = a.shape[0]
        # a, b are model and CLIP embeddings
        # Use a slightly larger epsilon for numerical safety
        a = F.normalize(a.float(), p=2, dim=-1, eps=1e-8)
        b = F.normalize(b.float(), p=2, dim=-1, eps=1e-8)
        
        # Fixed temperature (0.07) for stability
        s = torch.matmul(a, b.T) / self.temp
        l = torch.arange(B, device=a.device)
        
        loss = (F.cross_entropy(s, l) + F.cross_entropy(s.T, l)) / 2
        return loss

def train_epoch(model, loader, opt, crit, scaler, device, epoch):
    model.train(); total=0; cor=0; losses=0
    for batch in tqdm(loader, desc=f"Ep{epoch:03d} TRAIN", leave=False):
        eeg  = batch["eeg"].to(device, non_blocking=True)
        cemb = batch["clip_embedding"].to(device, non_blocking=True).float()

        norms = cemb.norm(dim=-1)
        valid = norms > 0.01
        if not valid.any(): continue
        eeg, cemb = eeg[valid], cemb[valid]

        opt.zero_grad(set_to_none=True)
        # Full precision for stability
        emb  = model(eeg)
        loss = crit(emb, cemb)

        if torch.isnan(loss) or torch.isinf(loss):
            raise ValueError(f"CRITICAL: NaN/Inf loss at Epoch {epoch}. Check model/data.")

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        if torch.isnan(grad_norm) or torch.isinf(grad_norm):
             raise ValueError(f"CRITICAL: NaN/Inf gradients at Epoch {epoch}. Scaling failed.")
             
        opt.step()

        B = eeg.shape[0]
        with torch.no_grad():
            sim = torch.matmul(emb.float(), cemb.T)
            cor += (sim.argmax(1)==torch.arange(B,device=device)).sum().item()
        total += B; losses += loss.item()

    return losses/max(len(loader),1), 100*cor/max(total,1)

@torch.no_grad()
def val_epoch(model, loader, crit, device, epoch):
    model.eval(); total=0; cor=0; losses=0
    for batch in tqdm(loader, desc=f"Ep{epoch:03d} VAL  ", leave=False):
        eeg  = batch["eeg"].to(device, non_blocking=True)
        cemb = batch["clip_embedding"].to(device, non_blocking=True).float()
        
        # Filter
        norms = cemb.norm(dim=-1)
        valid = norms > 0.01
        if not valid.any(): continue
        eeg, cemb = eeg[valid], cemb[valid]
        
        # Full precision
        emb  = model(eeg)
        loss = crit(emb, cemb)
            
        if torch.isnan(loss): continue
        
        B   = eeg.shape[0]
        sim = torch.matmul(emb.float(), cemb.T)
        cor += (sim.argmax(1)==torch.arange(B,device=device)).sum().item()
        total+=B; losses+=loss.item()
    return losses/max(len(loader),1), 100*cor/max(total,1)

def main():
    print("="*60)
    print("  NeuroForge — Combined Training (Alljoined + THINGS-EEG2)")
    print("="*60)
    device = torch.device(CONFIG["device"])

    print("\n  Loading combined dataset...")
    train_loader, val_loader, _ = build_combined_dataloaders(
        alljoined_dir = CONFIG["data_dir"],
        things_dir    = CONFIG["things_dir"],
        batch_size    = CONFIG["batch_size"],
        use_clip      = True,
        device        = CONFIG["device"],
    )

    # Verify CLIP embeddings
    batch = next(iter(train_loader))
    norms = batch["clip_embedding"].norm(dim=-1)
    print(f"\n  CLIP norms (should be >0.9): {norms[:5].tolist()}")
    if norms.mean() < 0.1:
        print("  ✗ CLIP embeddings zero — stopping")
        return
    print("  ✓ CLIP embeddings valid")

    print("\n  Building model (64ch input)...")
    model  = NICEEEGEncoder(CONFIG)
    if torch.cuda.device_count() > 1:
        print(f"  ★ Utilizing {torch.cuda.device_count()} GPUs via DataParallel")
        model = nn.DataParallel(model)
    model = model.to(device)
    
    params = sum(p.numel() for p in model.parameters())/1e6
    print(f"  Params: {params:.1f}M")

    crit   = ContrastiveLoss(CONFIG["temperature"]).to(device)
    opt    = torch.optim.AdamW(
        list(model.parameters())+list(crit.parameters()),
        lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"]
    )
    
    start_epoch = 1
    best_val_acc = 0.0
    history = []
    
    last_ckpt = os.path.join(CONFIG["checkpoint_dir"], "neuroforge_last.pt")
    if os.path.exists(last_ckpt):
        print(f"  ➜ Resuming from {last_ckpt}")
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        state_dict = ckpt["model_state"]
        # Strip logit_scale key left from old ContrastiveLoss (now removed)
        state_dict = {k: v for k, v in state_dict.items() if "logit_scale" not in k}
        if isinstance(model, nn.DataParallel) and not any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {"module." + k: v for k, v in state_dict.items()}
        elif not isinstance(model, nn.DataParallel) and any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict, strict=False)
        # Skip poisoned optimizer state - start optimizer fresh to clear NaN momentum
        start_epoch = ckpt["epoch"] + 1
        history = ckpt.get("history", [])
        best_val_acc = max([h["va"] for h in history]) if history else 0.0
        print(f"  ✓ Resumed from epoch {ckpt['epoch']} (Best: {best_val_acc:.1f}%)")
        print(f"  ℹ Optimizer reset (fresh start to clear NaN momentum buffers)")
        # Ensure initial_lr is set for scheduler resume
        for group in opt.param_groups:
            group['initial_lr'] = CONFIG["lr"]

    def lr_fn(e):
        if e < CONFIG["warmup_epochs"]:
            return (e+1)/CONFIG["warmup_epochs"]
        p = (e-CONFIG["warmup_epochs"])/(CONFIG["epochs"]-CONFIG["warmup_epochs"])
        return 0.5*(1+np.cos(np.pi*p))
    sched  = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn, last_epoch=start_epoch-2)
    scaler = None # Disabled for full precision stability

    print("\n  Training started...\n")
    for epoch in range(start_epoch, CONFIG["epochs"]+1):
        t0 = time.time()
        tl,ta = train_epoch(model,train_loader,opt,crit,scaler,device,epoch)
        vl,va = val_epoch(model,val_loader,crit,device,epoch)
        sched.step()
        elapsed = time.time()-t0
        print(f"  Ep {epoch:03d} | TLoss:{tl:.4f} TAcc:{ta:.1f}% | VLoss:{vl:.4f} VAcc:{va:.1f}% | {elapsed:.0f}s")
        history.append({"epoch":epoch,"tl":tl,"ta":ta,"vl":vl,"va":va})
        if va > best_val_acc:
            best_val_acc = va
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_acc":     va,
                "config":      CONFIG,
            }, os.path.join(CONFIG["checkpoint_dir"], "neuroforge_best.pt"))
            print(f"  ★ Best: {va:.1f}% → saved")
        torch.save({
            "epoch":       epoch,
            "model_state": model.state_dict(),
            "optimizer":   opt.state_dict(),
            "scheduler":   sched.state_dict(),
            "history":     history,
            "config":      CONFIG,
        }, os.path.join(CONFIG["checkpoint_dir"], "neuroforge_last.pt"))

    with open(os.path.join(CONFIG["checkpoint_dir"],"history.json"),"w") as f:
        json.dump(history, f, indent=2)

    print(f"\n  ✓ Training complete!")
    print(f"  ✓ Best val acc : {best_val_acc:.1f}%")
    print(f"  Next: python3 neuroforge_adapter.py")

if __name__=="__main__":
    main()
