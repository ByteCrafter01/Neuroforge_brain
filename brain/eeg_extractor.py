"""
NeuroForge — 6-Channel EEG Extractor
======================================
Reads live 6-channel EEG from Arduino UNO + BioAmp EXG Pill x6
Parses: timestamp_us,ch1,ch2,ch3,ch4,ch5,ch6

CHANGE PORT BELOW, then run:
    python eeg_extractor.py

CHANNELS:
    A0 = Fz  (frontal midline)
    A1 = Cz  (central midline)
    A2 = Pz  (parietal midline)
    A3 = O1  (visual cortex LEFT  — most important)
    A4 = O2  (visual cortex RIGHT — most important)
    A5 = REF (left earlobe reference)
"""

import serial
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.animation as animation
from scipy import signal as sp_signal
from collections import deque
import threading
import time
import os

# ══════════════════════════════════════
# CONFIG — CHANGE PORT TO YOUR PORT
# ══════════════════════════════════════
PORT        = "COM9"       # Windows: COM3/COM4/COM9  |  Linux: /dev/ttyUSB0
BAUD        = 115200
SAMPLE_RATE = 256          # Hz — must match firmware
WINDOW_SEC  = 5
WINDOW_SIZE = SAMPLE_RATE * WINDOW_SEC   # 1280 samples per channel
UPDATE_MS   = 50

# ══════════════════════════════════════
# CHANNEL NAMES
# ══════════════════════════════════════
CH_NAMES    = ["Fz", "Cz", "Pz", "O1", "O2", "REF"]
N_CHANNELS  = 6

# ══════════════════════════════════════
# EEG BANDS
# ══════════════════════════════════════
BANDS = {
    "Delta": (0.5,  4.0,  "#F59E0B"),
    "Theta": (4.0,  8.0,  "#8B5CF6"),
    "Alpha": (8.0,  13.0, "#10B981"),
    "Beta":  (13.0, 30.0, "#3B82F6"),
    "Gamma": (30.0, 45.0, "#EF4444"),
}

# ══════════════════════════════════════
# SHARED BUFFERS — one per channel
# ══════════════════════════════════════
ch_bufs = [deque([512.0] * WINDOW_SIZE, maxlen=WINDOW_SIZE) for _ in range(N_CHANNELS)]
band_powers   = {k: 0.0 for k in BANDS}
band_history  = {k: deque([0.0] * 100, maxlen=100) for k in BANDS}
sample_count  = [0]
is_connected  = [False]
lock          = threading.Lock()

# ══════════════════════════════════════
# EPOCH RECORDING STATE
# ══════════════════════════════════════
EPOCH_DIR       = "eeg_epochs"
recording       = [False]
epoch_buf       = [None]    # filled when recording starts
epoch_label     = [""]
epoch_samples   = [0]
EPOCH_SAMPLES   = SAMPLE_RATE  # 1 second = 256 samples

os.makedirs(EPOCH_DIR, exist_ok=True)


# ══════════════════════════════════════
# SIGNAL PROCESSING
# ══════════════════════════════════════
def bandpass_filter(data, low, high, fs=SAMPLE_RATE, order=4):
    try:
        nyq  = fs / 2.0
        lo   = max(0.01, low  / nyq)
        hi   = min(0.99, high / nyq)
        if lo >= hi:
            return data
        b, a = sp_signal.butter(order, [lo, hi], btype='band')
        return sp_signal.filtfilt(b, a, data)
    except Exception:
        return data


def notch_filter(data, freq=50.0, fs=SAMPLE_RATE, Q=30.0):
    try:
        b, a = sp_signal.iirnotch(freq, Q, fs)
        return sp_signal.filtfilt(b, a, data)
    except Exception:
        return data


def compute_band_powers(data, fs=SAMPLE_RATE):
    if len(data) < 256:
        return {k: 0.0 for k in BANDS}
    data = data - np.mean(data)
    freqs, psd = sp_signal.welch(
        data, fs=fs, nperseg=min(256, len(data)),
        noverlap=128, window='hann'
    )
    powers = {}
    for name, (lo, hi, _) in BANDS.items():
        idx = np.where((freqs >= lo) & (freqs <= hi))[0]
        powers[name] = float(np.trapz(psd[idx], freqs[idx])) if len(idx) > 0 else 0.0
    total = sum(powers.values()) + 1e-10
    return {k: min(1.0, v / total * 2.5) for k, v in powers.items()}


def detect_mental_state(powers):
    a = powers.get("Alpha", 0)
    b = powers.get("Beta",  0)
    t = powers.get("Theta", 0)
    g = powers.get("Gamma", 0)
    d = powers.get("Delta", 0)
    if a > 0.6 and b < 0.3:     return "RELAXED",    "#10B981"
    elif b > 0.6 and g > 0.3:   return "FOCUSED",    "#3B82F6"
    elif t > 0.55 and b < 0.35: return "MEDITATIVE", "#8B5CF6"
    elif d > 0.5 and t > 0.4:   return "DROWSY",     "#F59E0B"
    elif b > 0.5 and a < 0.3:   return "ACTIVE",     "#EF4444"
    elif a > 0.5 and t > 0.4:   return "CREATIVE",   "#EC4899"
    else:                        return "NEUTRAL",    "#6B7280"


# ══════════════════════════════════════
# EPOCH SAVER
# ══════════════════════════════════════
def save_epoch(label: str, data_6ch: np.ndarray):
    """
    Save a (6, 250) epoch as a labeled .npy file.
    data_6ch: shape (6, SAMPLE_RATE) — 6 channels x 1 second
    """
    fname = os.path.join(EPOCH_DIR, f"{label}_{int(time.time())}.npy")
    # Resample 256 → 250 samples along time axis
    from scipy.signal import resample
    data_250 = resample(data_6ch, 250, axis=1)
    np.save(fname, data_250.astype(np.float32))
    print(f"\n[SAVED] {fname}  shape={data_250.shape}  label={label}")
    return fname


def start_recording(label: str):
    with lock:
        recording[0]      = True
        epoch_label[0]    = label.strip().replace(" ", "_")
        epoch_buf[0]      = np.zeros((N_CHANNELS, EPOCH_SAMPLES), dtype=np.float32)
        epoch_samples[0]  = 0
    print(f"\n[REC] Recording epoch for label='{label}' ({EPOCH_SAMPLES} samples)...")


def stop_recording_and_save():
    with lock:
        recording[0] = False
        data  = epoch_buf[0].copy()
        label = epoch_label[0]
    save_epoch(label, data)


# ══════════════════════════════════════
# SERIAL READER THREAD
# ══════════════════════════════════════
def serial_reader():
    print(f"\n[NEUROFORGE] Connecting to {PORT} at {BAUD} baud...")
    try:
        ser = serial.Serial(PORT, BAUD, timeout=2)
        print(f"[NEUROFORGE] Connected to {PORT}")

        # Wait for handshake
        deadline = time.time() + 6
        while time.time() < deadline:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if "NEUROFORGE_START" in line:
                print("[NEUROFORGE] Arduino ready — streaming 6-ch EEG")
                is_connected[0] = True
                break
            if line.startswith("#"):
                print(f"[INFO] {line}")

        if not is_connected[0]:
            print("[WARN] No handshake received — reading anyway")
            is_connected[0] = True

        while True:
            try:
                raw = ser.readline().decode("utf-8", errors="ignore").strip()

                # Skip comment lines
                if not raw or raw.startswith("#"):
                    continue

                parts = raw.split(",")
                if len(parts) != 7:
                    continue

                # Parse: timestamp_us, ch1..ch6
                values = [float(p) for p in parts]
                # Convert ADC (0-1023) to microvolts: centre at 2500 µV
                uv = [(v / 1023.0 * 5000.0) - 2500.0 for v in values[1:]]

                with lock:
                    for i in range(N_CHANNELS):
                        ch_bufs[i].append(uv[i])
                    sample_count[0] += 1

                    # Epoch recording — fill buffer
                    if recording[0] and epoch_samples[0] < EPOCH_SAMPLES:
                        for i in range(N_CHANNELS):
                            epoch_buf[0][i, epoch_samples[0]] = uv[i]
                        epoch_samples[0] += 1
                        if epoch_samples[0] >= EPOCH_SAMPLES:
                            # Done — save in background
                            threading.Thread(
                                target=stop_recording_and_save, daemon=True
                            ).start()

            except (ValueError, UnicodeDecodeError):
                pass
            except Exception as e:
                print(f"[SERIAL] Error: {e}")
                break

        ser.close()

    except serial.SerialException as e:
        print(f"\n[ERROR] Cannot open {PORT}: {e}")
        print(f"[FIX]   Change PORT = '{PORT}' to your actual COM port")
        is_connected[0] = False


# ══════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════
PANEL = "#07111F"
BG    = "#050A14"

def build_dashboard():
    fig = plt.figure(figsize=(18, 10))
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        "NeuroForge — Live 6-Channel EEG  |  Press R=Record  Q=Quit",
        color="white", fontsize=14, fontweight="bold", y=0.98
    )

    gs = gridspec.GridSpec(
        3, 6, figure=fig,
        hspace=0.55, wspace=0.4,
        top=0.93, bottom=0.07, left=0.05, right=0.97
    )

    # ── Row 1: O1 + O2 (visual cortex — full width split) ──
    axes_visual = []
    lines_visual = []
    for i, (ch_idx, name) in enumerate([(3, "O1 — Visual cortex LEFT"),
                                         (4, "O2 — Visual cortex RIGHT")]):
        ax = fig.add_subplot(gs[0, i*3:(i+1)*3])
        ax.set_facecolor(PANEL)
        ax.set_title(name, color="#FCA5A5", fontsize=9, loc="left", pad=5)
        ax.set_xlim(0, WINDOW_SIZE)
        ax.set_ylim(-2500, 2500)
        ax.tick_params(colors="#4B5563", labelsize=7)
        ax.grid(True, color="#0F2035", linewidth=0.4)
        for sp in ax.spines.values(): sp.set_edgecolor("#1A3A5C")
        ln, = ax.plot(np.zeros(WINDOW_SIZE), color="#EF4444", linewidth=0.8)
        axes_visual.append(ax)
        lines_visual.append(ln)

    # ── Row 2: Remaining 4 channels (Fz, Cz, Pz, REF) ──
    axes_other = []
    lines_other = []
    colors_other = ["#60A5FA", "#818CF8", "#34D399", "#94A3B8"]
    for i, (ch_idx, name, col) in enumerate(zip(
        [0, 1, 2, 5],
        ["Fz — Frontal", "Cz — Central", "Pz — Parietal", "REF — Earlobe"],
        colors_other
    )):
        col_span = gs[1, i] if i < 4 else gs[1, 4:6]
        ax = fig.add_subplot(gs[1, i] if i < 5 else gs[1, 5])
        ax.set_facecolor(PANEL)
        ax.set_title(name, color=col, fontsize=8, loc="left", pad=4)
        ax.set_xlim(0, WINDOW_SIZE)
        ax.set_ylim(-2500, 2500)
        ax.tick_params(colors="#4B5563", labelsize=6)
        ax.grid(True, color="#0F2035", linewidth=0.3)
        for sp in ax.spines.values(): sp.set_edgecolor("#1A3A5C")
        ln, = ax.plot(np.zeros(WINDOW_SIZE), color=col, linewidth=0.7)
        axes_other.append((ax, ch_idx))
        lines_other.append(ln)

    # ── Row 3: Band power bars + history + status ──
    ax_bars = fig.add_subplot(gs[2, :3])
    ax_bars.set_facecolor(PANEL)
    ax_bars.set_title("Band power (O1+O2 average)",
                       color="#93C5FD", fontsize=9, loc="left", pad=5)
    ax_bars.set_xlim(0, 1.0)
    ax_bars.set_ylim(-0.5, len(BANDS) - 0.5)
    ax_bars.set_yticks(range(len(BANDS)))
    ax_bars.set_yticklabels(list(BANDS.keys()), color="white", fontsize=9)
    ax_bars.tick_params(axis='x', colors="#4B5563", labelsize=7)
    ax_bars.grid(True, axis='x', color="#0F2035", linewidth=0.4)
    for sp in ax_bars.spines.values(): sp.set_edgecolor("#1A3A5C")

    power_bars, power_txts = [], []
    for i, (name, (lo, hi, col)) in enumerate(BANDS.items()):
        bar = ax_bars.barh(i, 0, color=col, alpha=0.85, height=0.6)
        power_bars.append(bar)
        txt = ax_bars.text(0.02, i, "0%", va='center',
                           color="white", fontsize=8, fontweight="bold")
        power_txts.append(txt)

    ax_hist = fig.add_subplot(gs[2, 3:5])
    ax_hist.set_facecolor(PANEL)
    ax_hist.set_title("Power history (5 s)", color="#93C5FD",
                       fontsize=9, loc="left", pad=5)
    ax_hist.set_xlim(0, 100)
    ax_hist.set_ylim(0, 1.0)
    ax_hist.tick_params(colors="#4B5563", labelsize=7)
    ax_hist.grid(True, color="#0F2035", linewidth=0.4)
    for sp in ax_hist.spines.values(): sp.set_edgecolor("#1A3A5C")
    hist_lines = {}
    for name, (_, _, col) in BANDS.items():
        ln, = ax_hist.plot(list(band_history[name]), color=col,
                           linewidth=1.1, label=name)
        hist_lines[name] = ln
    ax_hist.legend(loc='upper right', fontsize=7,
                   facecolor="#07111F", labelcolor="white", edgecolor="#1A3A5C")

    # Status box
    ax_status = fig.add_subplot(gs[2, 5])
    ax_status.set_facecolor(PANEL)
    ax_status.axis('off')
    for sp in ax_status.spines.values(): sp.set_edgecolor("#1A3A5C")
    st_conn  = ax_status.text(0.1, 0.88, "● CONNECTING", color="#F59E0B",
                               fontsize=9, fontweight="bold",
                               transform=ax_status.transAxes)
    st_state = ax_status.text(0.1, 0.70, "STATE: —", color="white",
                               fontsize=10, fontweight="bold",
                               transform=ax_status.transAxes)
    st_samp  = ax_status.text(0.1, 0.54, "Samples: 0", color="#4B5563",
                               fontsize=8, transform=ax_status.transAxes)
    st_rec   = ax_status.text(0.1, 0.38, "", color="#EF4444",
                               fontsize=9, fontweight="bold",
                               transform=ax_status.transAxes)
    st_hint  = ax_status.text(0.1, 0.14,
                               "R = Record epoch\nQ = Quit",
                               color="#4B5563", fontsize=8,
                               transform=ax_status.transAxes)

    return (fig, lines_visual, lines_other, axes_other,
            power_bars, power_txts, hist_lines,
            st_conn, st_state, st_samp, st_rec)


# ══════════════════════════════════════
# KEYBOARD HANDLER
# ══════════════════════════════════════
def on_key(event, fig):
    if event.key == 'q':
        print("\n[QUIT] Closing dashboard...")
        plt.close('all')
        return

    if event.key == 'r':
        if recording[0]:
            print("[REC] Already recording — wait for it to finish")
            return
        label = input("\n[REC] Enter label for this epoch (e.g. dog, car, face): ").strip()
        if label:
            start_recording(label)


# ══════════════════════════════════════
# ANIMATION UPDATER
# ══════════════════════════════════════
update_counter = [0]

def make_updater(lines_visual, lines_other, axes_other,
                 power_bars, power_txts, hist_lines,
                 st_conn, st_state, st_samp, st_rec):

    def update(frame):
        update_counter[0] += 1

        with lock:
            ch_data = [np.array(list(buf), dtype=np.float32) for buf in ch_bufs]
            sc      = sample_count[0]
            conn    = is_connected[0]
            rec     = recording[0]
            ep_s    = epoch_samples[0]

        # ── Visual cortex channels (O1=3, O2=4) ──────────────
        for i, (ln, ch_idx) in enumerate(zip(lines_visual, [3, 4])):
            ln.set_ydata(ch_data[ch_idx])

        # ── Other channels ────────────────────────────────────
        if update_counter[0] % 2 == 0:
            for ln, (ax, ch_idx) in zip(lines_other, axes_other):
                ln.set_ydata(ch_data[ch_idx])

        # ── Status ────────────────────────────────────────────
        if conn:
            st_conn.set_text("● LIVE — 6ch streaming")
            st_conn.set_color("#10B981")
        else:
            st_conn.set_text("● CONNECTING...")
            st_conn.set_color("#F59E0B")

        st_samp.set_text(f"Samples: {sc}  ({SAMPLE_RATE} Hz)")

        if rec:
            pct = int(ep_s / EPOCH_SAMPLES * 100)
            st_rec.set_text(f"● REC  {ep_s}/{EPOCH_SAMPLES}  {pct}%")
        else:
            st_rec.set_text("")

        # ── Band powers (from O1+O2 average) — every 10 frames ──
        if update_counter[0] % 10 == 0 and sc > 256:
            o1 = ch_data[3]
            o2 = ch_data[4]
            avg_visual = (o1 + o2) / 2.0
            # Apply notch + bandpass before power calc
            clean = notch_filter(avg_visual)
            clean = bandpass_filter(clean, 0.5, 45.0)
            powers = compute_band_powers(clean)

            for name in BANDS:
                band_history[name].append(powers.get(name, 0))

            for i, (name, (_, _, col)) in enumerate(BANDS.items()):
                pwr = powers.get(name, 0)
                power_bars[i][0].set_width(pwr)
                power_txts[i].set_text(f"{pwr*100:.0f}%")
                power_txts[i].set_x(min(pwr + 0.01, 0.93))

            for name in BANDS:
                hist_lines[name].set_ydata(list(band_history[name]))

            state, scol = detect_mental_state(powers)
            st_state.set_text(f"STATE: {state}")
            st_state.set_color(scol)

        # ── Auto-scale visual cortex Y axes every 20 frames ──
        if update_counter[0] % 20 == 0:
            for ax, ln in zip([None, None], lines_visual):
                pass   # keep fixed ±2500 for stability

        artists  = lines_visual + [ln for ln in lines_other]
        artists += [bar[0] for bar in power_bars]
        artists += power_txts + list(hist_lines.values())
        artists += [st_conn, st_state, st_samp, st_rec]
        return artists

    return update


# ══════════════════════════════════════
# MAIN
# ══════════════════════════════════════
def main():
    print("=" * 60)
    print("  NeuroForge — 6-Channel EEG Extractor")
    print("=" * 60)
    print(f"  Port         : {PORT}")
    print(f"  Baud         : {BAUD}")
    print(f"  Sample rate  : {SAMPLE_RATE} Hz")
    print(f"  Window       : {WINDOW_SEC}s ({WINDOW_SIZE} samples)")
    print(f"  Channels     : {', '.join(CH_NAMES)}")
    print(f"  Epoch dir    : ./{EPOCH_DIR}/")
    print("=" * 60)
    print()
    print("  Controls:")
    print("    R  →  record a 1-second labeled epoch")
    print("    Q  →  quit")
    print()
    print("  Verify signal:")
    print("    Blink hard    → artifact spike visible on all channels")
    print("    Close eyes    → Alpha (8-13 Hz) rises on O1/O2")
    print("    Focus hard    → Beta  (13-30 Hz) rises on Fz/Cz")
    print()

    # Start serial reader
    t = threading.Thread(target=serial_reader, daemon=True)
    t.start()
    time.sleep(1)

    # Build dashboard
    result = build_dashboard()
    fig          = result[0]
    lines_visual = result[1]
    lines_other  = result[2]
    axes_other   = result[3]
    power_bars   = result[4]
    power_txts   = result[5]
    hist_lines   = result[6]
    st_conn      = result[7]
    st_state     = result[8]
    st_samp      = result[9]
    st_rec       = result[10]

    fig.canvas.mpl_connect('key_press_event',
                           lambda e: on_key(e, fig))

    updater = make_updater(
        lines_visual, lines_other, axes_other,
        power_bars, power_txts, hist_lines,
        st_conn, st_state, st_samp, st_rec
    )

    ani = animation.FuncAnimation(
        fig, updater,
        interval=UPDATE_MS,
        blit=False,
        cache_frame_data=False
    )

    print("  Dashboard opening...")
    plt.show()
    print("  Session ended.")


if __name__ == "__main__":
    main()
