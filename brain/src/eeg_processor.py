"""
NeuroForge — EEG Signal Processing Pipeline
=============================================
Converts raw 6-channel Arduino EEG data into model-ready
feature vectors using spatial interpolation, filtering,
and standardization.

Pipeline:
    1. Raw 6ch @ 256Hz → Spatial interpolation → 63ch
    2. Bandpass filter (1-40 Hz) + Notch (50 Hz)
    3. Resample 256Hz → 128Hz
    4. Crop/pad to target shape (63, 65)
    5. StandardScaler normalization
    6. Flatten to (1, 63*65)

Also provides:
    - Band power analysis (Delta/Theta/Alpha/Beta/Gamma)
    - Mental state detection
    - Signal quality metrics
"""

import numpy as np
from scipy import signal as sp_signal
from scipy.signal import resample
import mne
import joblib
from .config import Config


# Standard 10-20 channel names used by the model (63 channels)
STANDARD_63_CHANNELS = [
    "Fp1", "Fz", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7",
    "TP9", "CP5", "CP1", "Pz", "P3", "P7", "O1", "Oz", "O2",
    "P4", "P8", "TP10", "CP6", "CP2", "C4", "T8", "FT10", "FC6",
    "FC2", "F4", "F8", "Fp2", "AF7", "AF3", "AFz", "F1", "F5",
    "FT7", "FC3", "C1", "C5", "TP7", "CP3", "P1", "P5", "PO7",
    "PO3", "POz", "PO4", "PO8", "P6", "P2", "CPz", "CP4", "TP8",
    "C6", "C2", "FC4", "FT8", "F6", "AF8", "AF4", "F2", "FCz"
]


class EEGProcessor:
    """
    Production EEG preprocessing pipeline.
    Transforms 6-channel Arduino data into model-ready features.
    """

    def __init__(self, scaler_path=None):
        self.scaler = None
        if scaler_path and scaler_path != "":
            try:
                self.scaler = joblib.load(scaler_path)
                print(f"  [EEG] Scaler loaded from {scaler_path}")
            except Exception as e:
                print(f"  [EEG] Scaler load failed: {e} - using z-score")

        self._build_interpolation_matrix()

    def _build_interpolation_matrix(self):
        """
        Build the spatial interpolation matrix that maps
        6 hardware channels to 63 standard channels.

        Uses the spatial proximity map from Config to create
        weighted combinations of hardware channels for each
        standard channel position.
        """
        n_hw = Config.N_CHANNELS_HW
        n_model = len(STANDARD_63_CHANNELS)
        self.interp_matrix = np.zeros((n_model, n_hw), dtype=np.float32)

        spatial_map = Config.SPATIAL_MAP_6_TO_63

        for i, ch_name in enumerate(STANDARD_63_CHANNELS):
            if ch_name in spatial_map:
                mapping = spatial_map[ch_name]
                if isinstance(mapping, tuple):
                    # Single source: (channel_idx, weight)
                    ch_idx, weight = mapping
                    self.interp_matrix[i, ch_idx] = weight
                elif isinstance(mapping, list):
                    # Multiple sources: [(ch_idx, weight), ...]
                    for ch_idx, weight in mapping:
                        self.interp_matrix[i, ch_idx] = weight
            else:
                # Fallback: average of all channels
                self.interp_matrix[i, :] = 1.0 / n_hw

        # Normalize rows so weights sum to 1
        row_sums = self.interp_matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        self.interp_matrix = self.interp_matrix / row_sums

    def spatial_interpolate(self, data_6ch):
        """
        Map 6-channel data to 63 channels using spatial interpolation.

        Args:
            data_6ch: (6, T) array of raw EEG data

        Returns:
            (63, T) array of interpolated EEG data
        """
        return self.interp_matrix @ data_6ch

    def process_for_model(self, raw_6ch):
        """
        Full preprocessing pipeline: raw 6ch → model-ready feature vector.

        Args:
            raw_6ch: (6, T) or (T,) array of raw EEG samples.
                     If 1D, assumed to be single-channel and tiled.

        Returns:
            (1, 63*65) numpy array ready for model input.
        """
        # Handle single-channel input
        if raw_6ch.ndim == 1:
            raw_6ch = np.tile(raw_6ch, (Config.N_CHANNELS_HW, 1))
        elif raw_6ch.shape[0] != Config.N_CHANNELS_HW:
            raw_6ch = np.tile(raw_6ch[0], (Config.N_CHANNELS_HW, 1))

        # Step 1: Spatial interpolation 6ch → 63ch
        data_63ch = self.spatial_interpolate(raw_6ch)

        # Step 2: MNE-based filtering
        n_ch = data_63ch.shape[0]
        info = mne.create_info(
            ch_names=[f"EEG{i:03d}" for i in range(n_ch)],
            sfreq=Config.SAMPLE_RATE,
            ch_types="eeg"
        )
        raw = mne.io.RawArray(data_63ch, info, verbose=False)

        # Resample to 128 Hz
        raw.resample(Config.RESAMPLE_RATE, verbose=False)

        # Bandpass 1-40 Hz
        raw.filter(
            Config.BANDPASS_LOW, Config.BANDPASS_HIGH,
            method='iir', verbose=False
        )

        # Notch at 50 Hz power line
        raw.notch_filter(Config.NOTCH_FREQ, method='iir', verbose=False)

        # Step 3: Extract and reshape
        data = raw.get_data()
        target_t = Config.MODEL_INPUT_SAMPLES  # 65

        if data.shape[1] >= target_t:
            data = data[:, :target_t]
        else:
            data = np.pad(data, ((0, 0), (0, target_t - data.shape[1])))

        # Step 4: Flatten and scale
        flat = data.reshape(1, -1)

        if self.scaler is not None:
            flat = self.scaler.transform(flat)
        else:
            # Z-score normalization fallback
            mean = flat.mean()
            std = flat.std() + 1e-8
            flat = (flat - mean) / std

        return flat.astype(np.float32)


class BandAnalyzer:
    """
    Real-time EEG frequency band power analysis.
    Computes Delta/Theta/Alpha/Beta/Gamma power ratios
    and detects mental states.
    """

    @staticmethod
    def bandpass(data, low, high, fs=Config.SAMPLE_RATE, order=4):
        """Apply Butterworth bandpass filter."""
        nyq = fs / 2.0
        lo = max(0.01, low / nyq)
        hi = min(0.99, high / nyq)
        if lo >= hi:
            return data
        b, a = sp_signal.butter(order, [lo, hi], btype='band')
        return sp_signal.filtfilt(b, a, data)

    @staticmethod
    def notch(data, freq=50.0, fs=Config.SAMPLE_RATE, Q=30.0):
        """Apply IIR notch filter."""
        b, a = sp_signal.iirnotch(freq, Q, fs)
        return sp_signal.filtfilt(b, a, data)

    @staticmethod
    def compute_band_powers(data, fs=Config.SAMPLE_RATE):
        """
        Compute relative band powers using Welch's method.

        Returns:
            Dict of band_name → relative power (0-1).
        """
        if len(data) < 256:
            return {name: 0.0 for name in Config.BANDS}

        data = data - np.mean(data)
        freqs, psd = sp_signal.welch(
            data, fs=fs,
            nperseg=min(256, len(data)),
            noverlap=128, window='hann'
        )

        powers = {}
        for name, (lo, hi, _) in Config.BANDS.items():
            idx = np.where((freqs >= lo) & (freqs <= hi))[0]
            if len(idx) > 0:
                powers[name] = float(np.trapz(psd[idx], freqs[idx]))
            else:
                powers[name] = 0.0

        total = sum(powers.values()) + 1e-10
        return {k: min(1.0, v / total * 2.5) for k, v in powers.items()}

    @staticmethod
    def detect_mental_state(powers):
        """
        Classify mental state from band power ratios.

        Returns:
            (state_name, color_bgr) tuple.
        """
        a = powers.get("Alpha", 0)
        b = powers.get("Beta", 0)
        t = powers.get("Theta", 0)
        g = powers.get("Gamma", 0)
        d = powers.get("Delta", 0)

        if a > 0.6 and b < 0.3:
            return "RELAXED", (129, 185, 16)
        elif b > 0.6 and g > 0.3:
            return "FOCUSED", (246, 130, 59)
        elif t > 0.55 and b < 0.35:
            return "MEDITATIVE", (246, 92, 139)
        elif d > 0.5 and t > 0.4:
            return "DROWSY", (11, 158, 245)
        elif b > 0.5 and a < 0.3:
            return "ACTIVE", (68, 68, 239)
        elif a > 0.5 and t > 0.4:
            return "CREATIVE", (153, 72, 236)
        else:
            return "NEUTRAL", (128, 128, 107)

    @staticmethod
    def signal_quality(data):
        """
        Estimate signal quality (0-100).
        Checks for flat lines, excessive noise, and clipping.
        """
        if len(data) < 50:
            return 0

        std = np.std(data)
        peak = np.max(np.abs(data))

        # Flat line check
        if std < 1.0:
            return 10

        # Clipping check (near ADC limits)
        clip_ratio = np.mean(np.abs(data) > 2400)
        if clip_ratio > 0.1:
            return 20

        # Noise check (too much high-frequency content)
        diff = np.diff(data)
        diff_std = np.std(diff)
        snr = std / (diff_std + 1e-8)

        quality = min(100, int(snr * 50))
        return max(10, quality)
