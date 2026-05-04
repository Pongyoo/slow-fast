"""
phase0_quickcheck_tdms_10k.py
- FS = 10,000
- ไม่มี downsample
- เซฟรูปไว้โฟลเดอร์เดียวกับไฟล์โค้ด
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nptdms import TdmsFile

# ── CONFIG ─────────────────────────────────────
TDMS_FILE  = r"C:\Users\ploy\Desktop\UTHwithT\data\1000_.tdms"
TDMS_GROUP = "Log"
FS_RAW     = 10_000

# ต้องต่ำกว่า 5000 (Nyquist)
BPF_LO, BPF_HI, FILTER_ORD = 500, 3000, 4

RMS_WIN_MS = 50
CALIB_SEC  = 20.0
SMOOTH_SEC = 1.0
PEAK_PROM  = 0.005
# ──────────────────────────────────────────────

def bpf(x, lo, hi, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lo/nyq, hi/nyq], btype="bandpass")
    return filtfilt(b, a, x)

def rms_env(x, win):
    x = np.asarray(x, dtype=np.float64)
    cs = np.cumsum(np.insert(x**2, 0, 0.0))
    return np.sqrt((cs[win:] - cs[:-win]) / win)

def calibrate_T(A, fs, calib_sec):
    n = int(calib_sec * fs)
    seg = A[:n].copy()
    seg -= np.polyval(np.polyfit(np.arange(n), seg, 1), np.arange(n))
    seg -= seg.mean()
    c = np.correlate(seg, seg, mode="full")[n-1:]
    if c[0] == 0:
        return 6.25
    c /= c[0]
    lmin, lmax = int(2*fs), min(int(15*fs), len(c)-1)
    pks, props = find_peaks(c[lmin:lmax], prominence=0.05)
    if not len(pks):
        pks, props = find_peaks(c[lmin:lmax], prominence=0.01)
    if not len(pks):
        return 6.25
    return (pks[np.argmax(props["prominences"])] + lmin) / fs

def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(TDMS_FILE)
    if not path.exists():
        print(f"[ERROR] ไม่พบไฟล์: {path}")
        sys.exit(1)

    print(f"\n=== Quick Check: {path.name} ===")

    g = TdmsFile.read(str(path))[TDMS_GROUP]
    disp = g['Displacement'].data.astype(np.float64)
    curr = g['Current'].data.astype(np.float64)
    volt = g['Voltage'].data.astype(np.float64)
    pzt  = g['PZT'].data.astype(np.float64)
    tool = g['Tool_temp'].data.astype(np.float64)

    dur = len(disp) / FS_RAW
    print(f"Samples: {len(disp):,} | Duration: {dur:.1f}s")

    disp -= np.mean(disp)
    curr -= np.mean(curr)
    volt -= np.mean(volt)

    print("Filtering...")
    disp_f = bpf(disp, BPF_LO, BPF_HI, FS_RAW)
    curr_f = bpf(curr, BPF_LO, BPF_HI, FS_RAW)
    volt_f = bpf(volt, BPF_LO, BPF_HI, FS_RAW)

    print("RMS...")
    win = int(FS_RAW * RMS_WIN_MS / 1000)
    A = rms_env(disp_f, win)
    I = rms_env(curr_f, win)
    V = rms_env(volt_f, win)

    fs = FS_RAW
    t  = np.arange(len(A)) / fs

    skip = win - 1
    P = pzt[skip:][:len(A)]
    T = tool[skip:][:len(A)]

    n = min(len(A), len(I), len(V), len(P), len(T))
    A, I, V, t, P, T = A[:n], I[:n], V[:n], t[:n], P[:n], T[:n]

    print("Calibrating...")
    Th = calibrate_T(A, fs, min(CALIB_SEC, dur*0.3))

    win_ma = max(int(Th * fs), 1)
    A_clean = pd.Series(A).rolling(win_ma, center=True, min_periods=1).mean().values

    print(f"T̂ ≈ {Th:.3f}s")

    print("Plotting...")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(t, A, lw=0.5, label='A')
    axes[0].plot(t, A_clean, lw=1.5, label='A_clean')
    axes[0].legend()
    axes[0].grid()

    axes[1].plot(t, I, label='I')
    axes[1].plot(t, V, label='V')
    axes[1].legend()
    axes[1].grid()

    # ✅ เซฟไว้ที่เดียวกับไฟล์ .py
    output_path = Path(__file__).parent / "quickcheck.png"

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()

    print(f"✔ บันทึกรูปที่: {output_path}")

if __name__ == "__main__":
    main()