"""
NeuroForge — Arduino Serial Reader
====================================
Production-grade 6-channel EEG acquisition from Arduino UNO
with BioAmp EXG Pill bioamplifiers.

Features:
    - Background thread with lock-free ring buffer
    - Auto-reconnection on serial loss
    - Handshake protocol validation
    - ADC → microvolt conversion
    - Per-channel deque buffers for real-time access
"""

import serial
import numpy as np
import threading
import time
from collections import deque
from .config import Config


class ArduinoReader:
    """
    Thread-safe serial reader for 6-channel EEG data.

    Protocol: CSV over USB serial at 115200 baud
    Format: timestamp_us,ch1,ch2,ch3,ch4,ch5,ch6
    """

    def __init__(self, port=None, baud=None):
        self.port = port or Config.SERIAL_PORT
        self.baud = baud or Config.BAUD_RATE
        self.n_channels = Config.N_CHANNELS_HW
        self.record_size = Config.RECORD_SIZE

        # Per-channel ring buffers (2x record size for safety)
        self._buffers = [
            deque(maxlen=self.record_size * 2)
            for _ in range(self.n_channels)
        ]
        self._lock = threading.Lock()
        self._running = False
        self._connected = False
        self._sample_count = 0
        self._last_value = 0.0  # Most recent sample for display

    @property
    def connected(self):
        return self._connected

    @property
    def sample_count(self):
        return self._sample_count

    def start(self):
        """Start background acquisition thread."""
        self._running = True
        t = threading.Thread(target=self._reader_loop, daemon=True)
        t.start()
        return t

    def stop(self):
        """Signal reader thread to stop."""
        self._running = False

    def _adc_to_uv(self, raw_adc):
        """Convert 10-bit ADC value to microvolts, centered at 0."""
        return (raw_adc / Config.ADC_MAX * Config.ADC_VREF * 1000.0) - 2500.0

    def _reader_loop(self):
        """Main serial reading loop with auto-reconnect."""
        while self._running:
            try:
                self._connect_and_read()
            except serial.SerialException as e:
                print(f"  [SERIAL] Connection lost: {e}")
                self._connected = False
                if self._running:
                    print(f"  [SERIAL] Reconnecting in 3s...")
                    time.sleep(3)
            except Exception as e:
                print(f"  [SERIAL] Unexpected error: {e}")
                self._connected = False
                if self._running:
                    time.sleep(3)

    def _connect_and_read(self):
        """Establish connection and stream data."""
        print(f"  [SERIAL] Opening {self.port} @ {self.baud}...")
        ser = serial.Serial(self.port, self.baud, timeout=2)
        time.sleep(1.5)  # Let Arduino reset
        ser.flushInput()

        # Wait for handshake
        handshake = False
        deadline = time.time() + 5
        while time.time() < deadline:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if "NEUROFORGE_START" in line:
                handshake = True
                break
            if line.startswith("#"):
                print(f"  [FW] {line}")

        if handshake:
            print(f"  [SERIAL] Handshake OK - streaming 6ch @ {Config.SAMPLE_RATE}Hz")
        else:
            print(f"  [SERIAL] No handshake - reading raw data")

        self._connected = True

        while self._running:
            try:
                raw = ser.readline().decode("utf-8", errors="ignore").strip()
                if not raw or raw.startswith("#"):
                    continue

                parts = raw.split(",")

                # Accept both 2-field (timestamp,single_ch) and 7-field formats
                if len(parts) == 7:
                    # Full 6-channel: timestamp_us,ch1,ch2,ch3,ch4,ch5,ch6
                    values = [float(p) for p in parts[1:]]
                    uv = [self._adc_to_uv(v) for v in values]
                    with self._lock:
                        for i in range(self.n_channels):
                            self._buffers[i].append(uv[i])
                        self._sample_count += 1
                        self._last_value = uv[3]  # O1 for display

                elif len(parts) == 2:
                    # Single channel: timestamp,value (legacy)
                    uv = self._adc_to_uv(float(parts[1]))
                    with self._lock:
                        for buf in self._buffers:
                            buf.append(uv)
                        self._sample_count += 1
                        self._last_value = uv

            except (ValueError, UnicodeDecodeError):
                continue

        ser.close()

    def get_window(self, channel=None):
        """
        Get the latest RECORD_SIZE samples.

        Args:
            channel: If None, returns all channels as (6, N) array.
                     If int, returns single channel as (N,) array.

        Returns:
            numpy array or None if insufficient data.
        """
        with self._lock:
            if channel is not None:
                data = list(self._buffers[channel])
                if len(data) < self.record_size:
                    return None
                return np.array(data[-self.record_size:], dtype=np.float32)
            else:
                # All channels
                min_len = min(len(b) for b in self._buffers)
                if min_len < self.record_size:
                    return None
                return np.array(
                    [list(b)[-self.record_size:] for b in self._buffers],
                    dtype=np.float32
                )

    def get_latest_value(self):
        """Get the most recent sample value (for waveform display)."""
        return self._last_value

    def get_all_channels_snapshot(self, n_samples=512):
        """Get latest N samples from all channels for visualization."""
        with self._lock:
            result = []
            for buf in self._buffers:
                data = list(buf)
                if len(data) >= n_samples:
                    result.append(data[-n_samples:])
                else:
                    padded = [0.0] * (n_samples - len(data)) + data
                    result.append(padded)
            return np.array(result, dtype=np.float32)
