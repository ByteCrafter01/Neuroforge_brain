# 🧠 NeuroForge — EEG to Image

An experimental research project that reads **brain signals (EEG)** from a low-cost Arduino headset, guesses which visual concept the person is thinking of, and turns it into a picture with **Stable Diffusion**.

> Built as a team project (NeuroForge Team).

---

## 🔄 Pipeline

```
6-channel EEG (Arduino UNO + BioAmp EXG Pill, 256 Hz)
        │
        ▼
Signal processing (filtering, epoching)
        │
        ▼
EEG encoder (PyTorch) ──► embedding in CLIP space
        │
        ▼
FAISS search over 100 concept embeddings ──► top-5 concepts
        │
        ▼
LLM builds a text prompt ──► Stable Diffusion ──► image
```

## 🛠️ Tech stack

| Area | Tools |
|---|---|
| Hardware | Arduino UNO, BioAmp EXG Pill ×6 |
| Signal processing | NumPy, MNE |
| Models | PyTorch, OpenAI CLIP |
| Search | FAISS |
| Generation | Stable Diffusion |

## 📁 Project structure

```
brain/
├── neuroforge_6ch_arduino.ino    # Arduino firmware (6-channel EEG)
├── eeg_extractor.py              # Read live EEG over serial
├── build_word_database.py        # Build CLIP embeddings + FAISS index
├── neuroforge_train_combined.py  # Train the EEG encoder
├── neuroforge_final.py           # End-to-end pipeline
└── src/                          # Modules: arduino, processor, encoder, search, prompt, image
```

## 🚀 Running it

```bash
cd brain
pip install -r requirements.txt
python build_word_database.py     # one-time: build the concept index
python neuroforge_final.py        # needs the EEG hardware connected
```

The serial port defaults to `/dev/ttyUSB0`. To change it, set an environment variable, e.g. `export NF_PORT=COM3`.

## ⚠️ Honest limitations

- Consumer EEG is very noisy; results are **exploratory**, not reliable "mind reading".
- Training used public EEG datasets (THINGS-EEG2, Alljoined); they are not included here.

## 💡 What I learned

- Collecting and cleaning biosignals from real hardware
- Aligning two different data types (EEG and images) in a shared embedding space
- Using vector search (FAISS) for fast nearest-concept lookup
