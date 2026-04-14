"""
NeuroForge — Fullscreen Display Engine
========================================
World-class real-time visualization for the EEG-to-Image
pipeline. Renders a cinematic fullscreen UI showing:

    - Generated image (60% left panel)
    - Pipeline state indicator
    - Top-5 concept predictions with confidence bars
    - LLM-generated prompt display
    - Live EEG waveform strip at bottom
    - Band power visualization
    - Signal quality indicator

Color scheme: Deep space blue (#050A14) with gold (#FFC800)
              and cyan (#00C8FF) accents.
"""

import numpy as np
import cv2
import time
from collections import deque
from .config import Config


# Color palette (BGR)
C_BG = (20, 10, 5)
C_PANEL = (31, 17, 7)
C_GOLD = (0, 200, 255)
C_CYAN = (255, 200, 0)
C_WHITE = (255, 255, 255)
C_DIM = (80, 80, 80)
C_DIMMER = (40, 40, 40)
C_LINE = (70, 40, 20)
C_GREEN = (100, 200, 50)
C_RED = (50, 50, 230)
C_ORANGE = (30, 150, 255)


class Display:
    """
    Real-time fullscreen display for the NeuroForge pipeline.
    Thread-safe: update() can be called from any thread.
    render() should be called from the main thread.
    """

    def __init__(self, width=None, height=None):
        self.W = width or Config.DISPLAY_WIDTH
        self.H = height or Config.DISPLAY_HEIGHT
        self.wave_h = Config.WAVE_HEIGHT

        # State
        self.image = None
        self.top5 = []
        self.prompt = ""
        self.state = "INITIALIZING"
        self.confidence = 0.0
        self.mental_state = ("NEUTRAL", C_DIM)
        self.band_powers = {}
        self.signal_quality = 0

        # EEG waveform buffer (6 channels)
        self.eeg_bufs = [
            deque([0.0] * 512, maxlen=512)
            for _ in range(Config.N_CHANNELS_HW)
        ]

        # Timing
        self._fps_counter = deque(maxlen=30)
        self._start_time = time.time()
        self._gen_count = 0

    def update_predictions(self, top5, prompt, image=None):
        """Update with new prediction results."""
        self.top5 = top5
        self.prompt = prompt
        self.confidence = top5[0][1] if top5 else 0.0
        if image is not None:
            self.image = image
            self._gen_count += 1

    def update_state(self, state):
        """Update pipeline state: WAITING/THINKING/GENERATING/DONE"""
        self.state = state

    def update_eeg(self, values_6ch):
        """Push new EEG sample values (list of 6 floats)."""
        if isinstance(values_6ch, (int, float)):
            for buf in self.eeg_bufs:
                buf.append(float(values_6ch))
        else:
            for i, v in enumerate(values_6ch[:len(self.eeg_bufs)]):
                self.eeg_bufs[i].append(float(v))

    def update_band_powers(self, powers, mental_state=None):
        """Update frequency band powers and mental state."""
        self.band_powers = powers
        if mental_state:
            self.mental_state = mental_state

    def update_signal_quality(self, quality):
        """Update signal quality metric (0-100)."""
        self.signal_quality = quality

    def render(self):
        """
        Render the full display frame.

        Returns:
            BGR numpy array (H, W, 3) uint8
        """
        t0 = time.time()
        frame = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        frame[:] = C_BG

        self._draw_header(frame)
        self._draw_image_panel(frame)
        self._draw_info_panel(frame)
        self._draw_eeg_strip(frame)

        # FPS tracking
        self._fps_counter.append(time.time() - t0)

        return frame

    def _draw_header(self, f):
        """Draw the top header bar."""
        # Background bar
        cv2.rectangle(f, (0, 0), (self.W, 100), C_PANEL, -1)

        # Title
        cv2.putText(
            f, "NEUROFORGE", (30, 55),
            cv2.FONT_HERSHEY_SIMPLEX, 1.8, C_GOLD, 3, cv2.LINE_AA,
        )

        # Subtitle
        cv2.putText(
            f, "Think It. Forge It. See It.", (34, 85),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, C_DIMMER, 1, cv2.LINE_AA,
        )

        # State indicator (right side)
        state_colors = {
            "INITIALIZING": C_ORANGE,
            "WAITING": C_DIM,
            "THINKING": C_CYAN,
            "GENERATING": C_ORANGE,
            "DONE": C_GREEN,
        }
        state_col = state_colors.get(self.state, C_DIM)

        # Pulsing dot for active states
        if self.state in ("THINKING", "GENERATING"):
            pulse = int(abs(np.sin(time.time() * 3)) * 255)
            state_col = tuple(int(c * pulse / 255) for c in state_col)

        cv2.circle(f, (self.W - 220, 45), 8, state_col, -1, cv2.LINE_AA)
        cv2.putText(
            f, self.state, (self.W - 200, 52),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_col, 2, cv2.LINE_AA,
        )

        # Uptime
        uptime = int(time.time() - self._start_time)
        mins, secs = divmod(uptime, 60)
        cv2.putText(
            f, f"{mins:02d}:{secs:02d}", (self.W - 100, 85),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_DIMMER, 1, cv2.LINE_AA,
        )

        # Separator line
        cv2.line(f, (0, 100), (self.W, 100), C_LINE, 1)

    def _draw_image_panel(self, f):
        """Draw the main image display (left 60%)."""
        iw = int(self.W * 0.58)
        ih = self.H - self.wave_h - 110
        x0, y0 = 10, 108

        if self.image is not None:
            img_resized = cv2.resize(self.image, (iw, ih))
            f[y0:y0 + ih, x0:x0 + iw] = img_resized

            # Gold border
            cv2.rectangle(f, (x0, y0), (x0 + iw, y0 + ih), C_GOLD, 2)

            # Generation count badge
            cv2.rectangle(
                f, (x0 + 8, y0 + 8), (x0 + 120, y0 + 35), (0, 0, 0), -1,
            )
            cv2.putText(
                f, f"Gen #{self._gen_count}", (x0 + 14, y0 + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_GOLD, 1, cv2.LINE_AA,
            )
        else:
            # Empty state
            cv2.rectangle(f, (x0, y0), (x0 + iw, y0 + ih), C_PANEL, -1)
            cv2.rectangle(f, (x0, y0), (x0 + iw, y0 + ih), C_LINE, 1)

            # Centered message based on state
            msgs = {
                "INITIALIZING": "Loading models...",
                "WAITING": "Think of anything...",
                "THINKING": "Reading your brain...",
                "GENERATING": "Generating your thought...",
            }
            msg = msgs.get(self.state, "Awaiting thought...")

            text_size = cv2.getTextSize(
                msg, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2
            )[0]
            tx = x0 + (iw - text_size[0]) // 2
            ty = y0 + ih // 2

            cv2.putText(
                f, msg, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, C_DIMMER, 2, cv2.LINE_AA,
            )

            # Hint concepts
            if self.state == "WAITING":
                hints = [
                    "fire", "ocean", "lion", "mountain",
                    "love", "dragon", "music", "space",
                ]
                cv2.putText(
                    f, "Try thinking of:", (tx - 20, ty + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_DIMMER, 1, cv2.LINE_AA,
                )
                for i, h in enumerate(hints):
                    col = i % 4
                    row = i // 4
                    cv2.putText(
                        f, f"  {h}",
                        (tx - 20 + col * 130, ty + 80 + row * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_DIM, 1, cv2.LINE_AA,
                    )

    def _draw_info_panel(self, f):
        """Draw the right information panel (predictions, prompt, bands)."""
        px = int(self.W * 0.60)
        py = 118
        pw = self.W - px - 15

        # --- Top-5 Predictions ---
        cv2.putText(
            f, "BRAIN DETECTED", (px, py),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, C_DIM, 1, cv2.LINE_AA,
        )
        py += 10

        if self.top5:
            for i, (word, score) in enumerate(self.top5[:5]):
                y = py + i * 48

                # Rank number
                rank_col = C_GOLD if i == 0 else C_DIM
                cv2.putText(
                    f, f"{i + 1}.", (px, y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, rank_col, 1, cv2.LINE_AA,
                )

                # Concept name
                name_col = C_WHITE if i == 0 else (180, 180, 180)
                font_scale = 0.75 if i == 0 else 0.6
                thickness = 2 if i == 0 else 1
                cv2.putText(
                    f, word.upper(), (px + 30, y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    name_col, thickness, cv2.LINE_AA,
                )

                # Confidence bar
                bar_x = px + 200
                bar_w = pw - 220
                bar_h = 16
                fill_w = int(bar_w * min(score, 1.0))

                # Bar background
                cv2.rectangle(
                    f, (bar_x, y + 8), (bar_x + bar_w, y + 8 + bar_h),
                    C_PANEL, -1,
                )
                # Bar fill
                if i == 0:
                    bar_col = C_GOLD
                elif i == 1:
                    bar_col = (200, 150, 0)
                else:
                    bar_col = C_DIM
                cv2.rectangle(
                    f, (bar_x, y + 8), (bar_x + fill_w, y + 8 + bar_h),
                    bar_col, -1,
                )
                # Percentage
                cv2.putText(
                    f, f"{score * 100:.0f}%", (bar_x + bar_w + 8, y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, rank_col, 1, cv2.LINE_AA,
                )

            py += 5 * 48 + 15
        else:
            cv2.putText(
                f, "No predictions yet", (px + 30, py + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_DIMMER, 1, cv2.LINE_AA,
            )
            py += 50

        # --- Confidence Meter ---
        cv2.putText(
            f, "CONFIDENCE", (px, py),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_DIM, 1, cv2.LINE_AA,
        )
        py += 8
        meter_w = pw - 20
        fill = int(meter_w * min(self.confidence, 1.0))
        cv2.rectangle(f, (px, py), (px + meter_w, py + 20), C_PANEL, -1)

        if self.confidence >= Config.CONFIDENCE_THRESHOLD:
            cv2.rectangle(f, (px, py), (px + fill, py + 20), C_GREEN, -1)
        else:
            cv2.rectangle(f, (px, py), (px + fill, py + 20), C_ORANGE, -1)

        threshold_x = px + int(meter_w * Config.CONFIDENCE_THRESHOLD)
        cv2.line(f, (threshold_x, py - 3), (threshold_x, py + 23), C_WHITE, 1)

        cv2.putText(
            f, f"{self.confidence * 100:.0f}%", (px + fill + 5, py + 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_WHITE, 1, cv2.LINE_AA,
        )
        py += 35

        # --- Generated Prompt ---
        cv2.putText(
            f, "LLM PROMPT", (px, py),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_DIM, 1, cv2.LINE_AA,
        )
        py += 5

        if self.prompt:
            words = self.prompt.split()
            line = ""
            max_chars = (pw - 10) // 10
            line_y = py
            for word in words:
                if len(line) + len(word) + 1 > max_chars:
                    cv2.putText(
                        f, line.strip(), (px + 5, line_y + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (150, 150, 150), 1, cv2.LINE_AA,
                    )
                    line_y += 18
                    line = word + " "
                else:
                    line += word + " "
            if line.strip():
                cv2.putText(
                    f, line.strip(), (px + 5, line_y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (150, 150, 150), 1, cv2.LINE_AA,
                )
            py = line_y + 35
        else:
            cv2.putText(
                f, "Waiting for prediction...", (px + 5, py + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_DIMMER, 1, cv2.LINE_AA,
            )
            py += 35

        # --- Band Powers ---
        if self.band_powers:
            cv2.putText(
                f, "BRAIN WAVES", (px, py),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_DIM, 1, cv2.LINE_AA,
            )
            py += 8

            band_colors = {
                "Delta": (11, 158, 245),
                "Theta": (246, 92, 139),
                "Alpha": (129, 185, 16),
                "Beta": (246, 130, 59),
                "Gamma": (68, 68, 239),
            }

            for name in ["Delta", "Theta", "Alpha", "Beta", "Gamma"]:
                power = self.band_powers.get(name, 0)
                col = band_colors.get(name, C_DIM)
                bar_w = int((pw - 100) * min(power, 1.0))

                cv2.putText(
                    f, f"{name[:2]}", (px, py + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA,
                )
                cv2.rectangle(
                    f, (px + 35, py + 3), (px + 35 + bar_w, py + 15),
                    col, -1,
                )
                cv2.putText(
                    f, f"{power * 100:.0f}%",
                    (px + pw - 55, py + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA,
                )
                py += 20

            # Mental state
            state_name, state_col = self.mental_state
            py += 5
            cv2.putText(
                f, f"STATE: {state_name}", (px, py + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, state_col, 2, cv2.LINE_AA,
            )

        # --- Signal Quality ---
        sq_y = self.H - self.wave_h - 35
        cv2.putText(
            f, f"Signal: {self.signal_quality}%",
            (px, sq_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
            C_GREEN if self.signal_quality > 60 else C_ORANGE,
            1, cv2.LINE_AA,
        )

    def _draw_eeg_strip(self, f):
        """Draw the live EEG waveform strip at the bottom."""
        wy = self.H - self.wave_h
        strip_h = self.wave_h

        # Background
        cv2.rectangle(f, (0, wy), (self.W, self.H), (10, 5, 2), -1)
        cv2.line(f, (0, wy), (self.W, wy), C_LINE, 1)

        # Label
        cv2.putText(
            f, "LIVE EEG", (15, wy + 16),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_DIMMER, 1, cv2.LINE_AA,
        )

        # Channel names and colors
        ch_display = [
            (3, "O1", (68, 68, 239)),     # Red - Visual L
            (4, "O2", (68, 130, 239)),     # Orange - Visual R
            (0, "Fz", (246, 130, 59)),     # Blue - Frontal
            (1, "Cz", (246, 92, 139)),     # Purple - Central
        ]

        n_channels_show = len(ch_display)
        lane_h = (strip_h - 25) // n_channels_show

        for lane_idx, (ch_idx, ch_name, ch_color) in enumerate(ch_display):
            lane_top = wy + 22 + lane_idx * lane_h
            lane_mid = lane_top + lane_h // 2

            # Channel label
            cv2.putText(
                f, ch_name, (5, lane_mid + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, ch_color, 1, cv2.LINE_AA,
            )

            # Waveform
            eeg = np.array(list(self.eeg_bufs[ch_idx]))
            if len(eeg) < 2:
                continue

            eeg = eeg - eeg.mean()
            mx = np.abs(eeg).max() + 1e-6
            eeg = eeg / mx * (lane_h // 2 - 4)

            draw_w = self.W - 40
            pts = []
            for i, v in enumerate(eeg):
                x = 35 + int(i * draw_w / len(eeg))
                y = int(lane_mid - v)
                pts.append((x, y))

            for i in range(1, len(pts)):
                cv2.line(f, pts[i - 1], pts[i], ch_color, 1, cv2.LINE_AA)

            # Center line (faint)
            cv2.line(
                f, (35, lane_mid), (self.W - 5, lane_mid),
                (20, 15, 5), 1,
            )
