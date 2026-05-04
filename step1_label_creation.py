"""
Step 1: โหลด CSV → Process Pipeline → สร้าง label delta_drop
=============================================================
Pipeline: raw Displacement (100kHz)
          → bandpass filter (15–25 kHz)
          → rolling RMS (50 ms window)
          → downsample ×100 → 1000 Hz
          → A_meas
          → rolling mean baseline
          → delta_drop  (label สำหรับ GRU)
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

CSV_PATH   = r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_exp5.csv"   # ← ใส่ path ไฟล์จริง
OUTPUT_DIR = r"C:\Users\ploy\Desktop\ML\GRU_2\processed_periodic_drop\step1_label_creation"

import os
os.makedirs(OUTPUT_DIR, exist_ok=True)

FS_RAW     = 100_000   # Hz  (raw CSV)
DOWNSAMPLE = 100       # ×100  →  FS_PROC = 1000 Hz
FS_PROC    = FS_RAW // DOWNSAMPLE   # = 1000 Hz

BP_LOW     = 15_000    # Hz  bandpass low
BP_HIGH    = 25_000    # Hz  bandpass high
BP_ORDER   = 4

RMS_WINDOW_SEC      = 0.05   # 50 ms rolling RMS
T_HAT               = 6.0    # วินาที  (period ที่ประมาณไว้แล้ว)
BASELINE_WINDOW_SEC = 30.0   # วินาที  (~5 × T_hat)


# ─────────────────────────────────────────────
# STEP 1A: โหลด CSV
# ─────────────────────────────────────────────

def load_csv(path):
    df = pd.read_csv(path)

    for col in ["Time", "Displacement"]:
        if col not in df.columns:
            raise ValueError(f"ไม่พบ column '{col}' ใน CSV\n"
                             f"columns ที่มี: {list(df.columns)}")

    t_raw    = df["Time"].values.astype(np.float64)
    disp_raw = df["Displacement"].values.astype(np.float64)

    print(f"[Load]  {len(t_raw):,} samples  |  "
          f"duration = {t_raw[-1] - t_raw[0]:.1f} s  |  "
          f"columns: {list(df.columns)}")

    return t_raw, disp_raw


# ─────────────────────────────────────────────
# STEP 1B: Bandpass Filter
# ─────────────────────────────────────────────

def bandpass_filter(signal, fs, low, high, order=4):
    nyq  = fs / 2.0
    b, a = butter(order, [low / nyq, high / nyq], btype='band')
    return filtfilt(b, a, signal)


# ─────────────────────────────────────────────
# STEP 1C: Rolling RMS
# ─────────────────────────────────────────────

def rolling_rms(signal, fs, window_sec):
    window_samples = int(window_sec * fs)
    s = pd.Series(signal ** 2)
    rms = np.sqrt(
        s.rolling(window=window_samples, min_periods=1, center=True)
         .mean()
         .values
    )
    return rms


# ─────────────────────────────────────────────
# STEP 1D: Downsample
# ─────────────────────────────────────────────

def downsample(signal, t, factor):
    return signal[::factor], t[::factor]


# ─────────────────────────────────────────────
# STEP 1E: สร้าง label delta_drop
# ─────────────────────────────────────────────

def create_delta_drop_label(A_meas, fs, baseline_window_sec):
    window_samples = int(baseline_window_sec * fs)

    A_baseline = (
        pd.Series(A_meas)
        .rolling(window=window_samples, center=True, min_periods=1)
        .mean()
        .values
    )

    delta_drop = A_meas - A_baseline

    # Sanity check
    mean_dd   = float(np.mean(delta_drop))
    std_dd    = float(np.std(delta_drop))
    std_Ameas = float(np.std(A_meas))
    ratio     = std_dd / std_Ameas if std_Ameas > 0 else float('nan')

    print(f"\n[Label] delta_drop  mean={mean_dd:.5f}  "
          f"std={std_dd:.5f}  ratio(dd/Ameas)={ratio:.3f}")

    if abs(mean_dd) > 0.05 * std_Ameas:
        print("[WARNING] mean ไม่ใกล้ 0 → อาจมี residual trend, "
              "ลอง BASELINE_WINDOW_SEC ที่ใหญ่ขึ้น")
    if ratio > 0.8:
        print("[WARNING] std ratio สูง → baseline smooth ไม่พอ หรือ drop ใหญ่มาก")

    return delta_drop, A_baseline


# ─────────────────────────────────────────────
# PLOT: เช็ค label ก่อนไป Step 2
# ─────────────────────────────────────────────

def plot_label_check(t, A_meas, A_baseline, delta_drop, T_hat,
                     save_path="label_check.png"):
    sin_feat = np.sin(2 * np.pi * t / T_hat)
    cos_feat = np.cos(2 * np.pi * t / T_hat)

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

    axes[0].plot(t, A_meas,     label='A_meas',                    alpha=0.7, lw=0.8)
    axes[0].plot(t, A_baseline, label='A_baseline (rolling mean)',  color='red', lw=2)
    axes[0].set_ylabel("Amplitude")
    axes[0].legend()
    axes[0].set_title("A_meas vs Baseline")

    axes[1].plot(t, delta_drop, label='delta_drop [label]', color='orange', lw=0.8)
    axes[1].axhline(0, color='gray', linestyle='--', lw=0.8)
    axes[1].set_ylabel("Δ_drop")
    axes[1].legend()
    axes[1].set_title("delta_drop — ควรแกว่งรอบ 0 เป็นคาบ ไม่มี trend")

    axes[2].plot(t, sin_feat, label=f'sin(2πt/{T_hat}s)', alpha=0.8, lw=0.8)
    axes[2].plot(t, cos_feat, label=f'cos(2πt/{T_hat}s)', alpha=0.8, lw=0.8)
    axes[2].set_ylabel("Phase features")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend()
    axes[2].set_title("Phase features — ควร align กับ drop ใน panel 2")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot]  saved → {save_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    # 1A: โหลด
    t_raw, disp_raw = load_csv(CSV_PATH)

    # 1B: Bandpass
    disp_bp = bandpass_filter(disp_raw, FS_RAW, BP_LOW, BP_HIGH, BP_ORDER)
    print(f"[Filter] bandpass {BP_LOW/1000:.0f}–{BP_HIGH/1000:.0f} kHz done")

    # 1C: Rolling RMS
    disp_rms = rolling_rms(disp_bp, FS_RAW, RMS_WINDOW_SEC)
    print(f"[RMS]   window = {RMS_WINDOW_SEC*1000:.0f} ms done")

    # 1D: Downsample
    A_meas, t = downsample(disp_rms, t_raw, DOWNSAMPLE)
    t = t - t[0]   # เริ่มต้นที่ 0
    print(f"[Downsample] ×{DOWNSAMPLE} → {len(A_meas):,} samples @ {FS_PROC} Hz")

    # 1E: สร้าง label
    delta_drop, A_baseline = create_delta_drop_label(
        A_meas, FS_PROC, BASELINE_WINDOW_SEC
    )

    # Plot เช็ค
    plot_label_check(t, A_meas, A_baseline, delta_drop, T_HAT,
                     save_path=OUTPUT_DIR + r"\label_check.png")

    # บันทึก (uncomment เมื่อ plot ผ่านแล้ว)
    np.save(OUTPUT_DIR + r"\A_meas.npy", A_meas)
    np.save(OUTPUT_DIR + r"\t.npy", t)
    np.save(OUTPUT_DIR + r"\delta_drop.npy", delta_drop)
    np.save(OUTPUT_DIR + r"\A_baseline.npy", A_baseline)

    print("\n[Step 1 Done] ตรวจ label_check.png ก่อนไป Step 2")

    import os
print(os.getcwd())