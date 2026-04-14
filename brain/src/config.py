"""
NeuroForge Configuration
========================
Single source of truth for all system parameters.
"""

import os
import torch

# Load .env file if present (no extra dependency needed)
_env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
if os.path.exists(_env_path):
    with open(_env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _key, _val = _line.split("=", 1)
                os.environ.setdefault(_key.strip(), _val.strip())


class Config:
    # ── Hardware ──────────────────────────────────────────────
    SERIAL_PORT = os.environ.get("NF_PORT", "/dev/ttyUSB0")
    BAUD_RATE = 115200
    SAMPLE_RATE = 256                       # Hz (must match firmware)
    N_CHANNELS_HW = 6                       # Physical Arduino channels
    CHANNEL_NAMES = ["Fz", "Cz", "Pz", "O1", "O2", "REF"]
    CHANNEL_MAP = {                         # Pin → 10-20 position
        0: "Fz", 1: "Cz", 2: "Pz",
        3: "O1", 4: "O2", 5: "REF",
    }

    # ── EEG Capture ───────────────────────────────────────────
    PREDICTION_INTERVAL = 3                 # Seconds between predictions
    RECORD_SIZE = SAMPLE_RATE * PREDICTION_INTERVAL
    ADC_BITS = 10                           # Arduino UNO = 10-bit ADC
    ADC_VREF = 5.0                          # Volts
    ADC_MAX = (2 ** ADC_BITS) - 1           # 1023

    # ── Signal Processing ─────────────────────────────────────
    BANDPASS_LOW = 1.0                      # Hz
    BANDPASS_HIGH = 40.0                    # Hz
    NOTCH_FREQ = 50.0                       # Hz (power line)
    RESAMPLE_RATE = 128                     # Hz (target for model)

    # ── Model Architecture ────────────────────────────────────
    MODEL_INPUT_CHANNELS = 63               # Channels expected by model
    MODEL_INPUT_SAMPLES = 65                # Time samples expected
    MODEL_INPUT_SIZE = MODEL_INPUT_CHANNELS * MODEL_INPUT_SAMPLES
    NUM_CLASSES = 3                         # fire / water / apple
    CLIP_DIM = 768                          # CLIP ViT-L/14 embedding dim
    CLASS_NAMES = {0: "fire", 1: "water", 2: "apple"}

    # ── NICEEEGEncoder (research-grade) ───────────────────────
    NICE_CHANNELS = 64
    NICE_SAMPLES = 250
    NICE_EMBED_DIM = 768

    # ── Paths ─────────────────────────────────────────────────
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_PATH = os.path.join(BASE_DIR, "final_model.pth")
    SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")
    LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.pkl")
    FAISS_INDEX_PATH = os.path.join(BASE_DIR, "concept_index.faiss")
    CONCEPTS_PATH = os.path.join(BASE_DIR, "concepts.json")
    CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
    EPOCH_DIR = os.path.join(BASE_DIR, "eeg_epochs")

    # ── CLIP ──────────────────────────────────────────────────
    CLIP_MODEL = "ViT-L/14"

    # ── Stable Diffusion ──────────────────────────────────────
    SD_MODEL = "runwayml/stable-diffusion-v1-5"
    SD_STEPS = 30
    SD_GUIDANCE = 9.0
    SD_WIDTH = 768
    SD_HEIGHT = 768

    # ── Hugging Face (Stable Diffusion downloads) ──────────
    HF_TOKEN = os.environ.get("HF_TOKEN", "")

    # ── OpenRouter API (LLM Prompt Builder) ──────────────────
    OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
    OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
    LLM_MODEL = "anthropic/claude-sonnet-4"  # via OpenRouter
    LLM_MAX_TOKENS = 150
    LLM_TIMEOUT = 15                        # Seconds

    # ── Inference Thresholds ──────────────────────────────────
    CONFIDENCE_THRESHOLD = 0.45             # Min confidence for generation
    TOP_K_CONCEPTS = 5                      # Concepts to feed into LLM
    BASE_BOOST_FACTOR = 1.3                 # Boost factor for base model match
    BASE_BOOST_THRESHOLD = 0.85             # Min base confidence for boost

    # ── Display ───────────────────────────────────────────────
    DISPLAY_WIDTH = 1920
    DISPLAY_HEIGHT = 1080
    DISPLAY_FPS = 60
    WAVE_HEIGHT = 130
    FULLSCREEN = True

    # ── Device ────────────────────────────────────────────────
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SD_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

    # ── EEG Frequency Bands ───────────────────────────────────
    BANDS = {
        "Delta": (0.5, 4.0, (245, 158, 11)),
        "Theta": (4.0, 8.0, (139, 92, 246)),
        "Alpha": (8.0, 13.0, (16, 185, 129)),
        "Beta":  (13.0, 30.0, (59, 130, 246)),
        "Gamma": (30.0, 45.0, (239, 68, 68)),
    }

    # ── 6ch → 63ch Spatial Mapping ────────────────────────────
    # Maps each of the 6 hardware channels to the 63-channel
    # standard 10-20 montage positions using spatial proximity.
    # Channels near a hardware electrode get its signal;
    # channels between electrodes get interpolated.
    SPATIAL_MAP_6_TO_63 = {
        # Frontal region → Fz (ch0)
        "Fp1": (0, 1.0), "Fp2": (0, 1.0), "AF7": (0, 0.8),
        "AF3": (0, 0.9), "AFz": (0, 0.95), "AF4": (0, 0.9),
        "AF8": (0, 0.8), "F7": (0, 0.7), "F5": (0, 0.8),
        "F3": (0, 0.85), "F1": (0, 0.95), "Fz": (0, 1.0),
        "F2": (0, 0.95), "F4": (0, 0.85), "F6": (0, 0.8),
        "F8": (0, 0.7), "FT7": (0, 0.5), "FT9": (0, 0.4),
        "FT8": (0, 0.5), "FT10": (0, 0.4),
        # Fronto-central → blend Fz(0) + Cz(1)
        "FC5": [(0, 0.4), (1, 0.6)], "FC3": [(0, 0.4), (1, 0.6)],
        "FC1": [(0, 0.45), (1, 0.55)], "FCz": [(0, 0.5), (1, 0.5)],
        "FC2": [(0, 0.45), (1, 0.55)], "FC4": [(0, 0.4), (1, 0.6)],
        "FC6": [(0, 0.4), (1, 0.6)],
        # Central region → Cz (ch1)
        "C5": (1, 0.8), "C3": (1, 0.9), "C1": (1, 0.95),
        "Cz": (1, 1.0), "C2": (1, 0.95), "C4": (1, 0.9),
        "C6": (1, 0.8), "T7": (1, 0.5), "T8": (1, 0.5),
        # Centro-parietal → blend Cz(1) + Pz(2)
        "CP5": [(1, 0.4), (2, 0.6)], "CP3": [(1, 0.4), (2, 0.6)],
        "CP1": [(1, 0.45), (2, 0.55)], "CPz": [(1, 0.5), (2, 0.5)],
        "CP2": [(1, 0.45), (2, 0.55)], "CP4": [(1, 0.4), (2, 0.6)],
        "CP6": [(1, 0.4), (2, 0.6)],
        "TP7": [(1, 0.3), (2, 0.3), (5, 0.4)],
        "TP9": [(1, 0.2), (2, 0.2), (5, 0.6)],
        "TP8": [(1, 0.3), (2, 0.3)],
        "TP10": [(1, 0.3), (2, 0.3)],
        # Parietal region → Pz (ch2)
        "P7": (2, 0.7), "P5": (2, 0.8), "P3": (2, 0.9),
        "P1": (2, 0.95), "Pz": (2, 1.0), "P2": (2, 0.95),
        "P4": (2, 0.9), "P6": (2, 0.8), "P8": (2, 0.7),
        # Parieto-occipital → blend Pz(2) + O1(3) + O2(4)
        "PO7": [(2, 0.3), (3, 0.7)], "PO3": [(2, 0.35), (3, 0.65)],
        "POz": [(2, 0.4), (3, 0.3), (4, 0.3)],
        "PO4": [(2, 0.35), (4, 0.65)], "PO8": [(2, 0.3), (4, 0.7)],
        # Occipital region → O1 (ch3) + O2 (ch4)
        "O1": (3, 1.0), "Oz": [(3, 0.5), (4, 0.5)], "O2": (4, 1.0),
    }

    @classmethod
    def validate(cls):
        """Check that required files exist."""
        missing = []
        for name, path in [
            ("Model weights", cls.MODEL_PATH),
            ("Scaler", cls.SCALER_PATH),
            ("FAISS index", cls.FAISS_INDEX_PATH),
            ("Concepts", cls.CONCEPTS_PATH),
        ]:
            if not os.path.exists(path):
                missing.append(f"  - {name}: {path}")
        if missing:
            print("  [WARN] Missing files:")
            for m in missing:
                print(m)
            return False
        return True
