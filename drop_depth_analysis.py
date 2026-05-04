"""
Drop Depth Analysis
====================
วิเคราะห์ขนาดของ drop ในแต่ละ session
เพื่อเปรียบเทียบกับ MAE=0.0483 ว่าดีพอไหม
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────────
# CONFIG — ใส่ไฟล์เดียวกับ Step 2
# ─────────────────────────────────────────────

ALL_FILES = {
    "0.5V": r"E:\raw_data\exp5(2026.3.27)\0.5_fix18.5_exp5.csv",
    "1V"  : r"E:\raw_data\exp5(2026.3.27)\1_fix18.2_exp5.csv",
    "1.5V": r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_exp5.csv",
    "2V"  : r"E:\raw_data\exp5(2026.3.27)\2_fix17.7_exp5.csv",
    "2.5V": r"E:\raw_data\exp5(2026.3.27)\2.5_fix17.3_exp5.csv",
    "3V"  : r"E:\raw_data\exp5(2026.3.27)\3_fix17.0_exp5.csv",
    "3.5V": r"E:\raw_data\exp5(2026.3.27)\3.5_fix16.7_exp5.csv",
}

OUTPUT_DIR = r"C:\Users\ploy\Desktop\ML\GRU_2\processed_periodic_drop\3rd_version\drop_depth_analysis"

MAE_REPORTED = 0.0483   # ← ค่าจาก Step 3 ใส่ตรงนี้

FS_RAW       = 100_000
DOWNSAMPLE_1 = 100
DOWNSAMPLE_2 = 10
FS_GRU       = FS_RAW // DOWNSAMPLE_1 // DOWNSAMPLE_2   # 100 Hz

BP_LOW, BP_HIGH, BP_ORDER = 15_000, 25_000, 4
RMS_WINDOW_SEC      = 0.05
BASELINE_WINDOW_SEC = 30.0


# ─────────────────────────────────────────────
# FUNCTIONS
# ─────────────────────────────────────────────

def load_disp(path):
    df = pd.read_csv(path)
    return df["Time"].values.astype(np.float64), df["Displacement"].values.astype(np.float64)

def bandpass_filter(signal, fs, low, high, order=4):
    nyq  = fs / 2.0
    b, a = butter(order, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, signal)

def rolling_rms(signal, fs, window_sec):
    w = int(window_sec * fs)
    return np.sqrt(pd.Series(signal**2)
                   .rolling(w, min_periods=1, center=True).mean().values)

def get_A_meas(path):
    t_raw, disp_raw = load_disp(path)
    disp_bp  = bandpass_filter(disp_raw, FS_RAW, BP_LOW, BP_HIGH, BP_ORDER)
    disp_rms = rolling_rms(disp_bp, FS_RAW, RMS_WINDOW_SEC)
    A_meas   = disp_rms[::DOWNSAMPLE_1][::DOWNSAMPLE_2]
    t        = t_raw[::DOWNSAMPLE_1][::DOWNSAMPLE_2]
    t        = t - t[0]
    return t, A_meas

def get_delta_drop(A_meas):
    w = int(BASELINE_WINDOW_SEC * FS_GRU)
    baseline = pd.Series(A_meas).rolling(w, center=True, min_periods=1).mean().values
    return A_meas - baseline, baseline

def get_drop_depths(delta_drop, fs, min_period=3.0):
    """หา valley ของ drop และคำนวณ depth แต่ละ cycle"""
    smooth_w  = int(1.0 * fs)
    dd_smooth = pd.Series(delta_drop).rolling(smooth_w, center=True, min_periods=1).mean().values
    valleys, props = find_peaks(-dd_smooth,
                                 distance=int(min_period * fs),
                                 prominence=0.005)
    depths = -dd_smooth[valleys]   # positive = drop ลึก
    return valleys, depths


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results = {}

    print(f"\n{'Session':>8} {'A_mean':>10} {'drop_mean':>12} {'drop_std':>10} "
          f"{'drop_min':>10} {'drop_max':>10} {'MAE/drop%':>12}")
    print("─" * 76)

    for name, path in ALL_FILES.items():
        t, A_meas       = get_A_meas(path)
        delta_drop, _   = get_delta_drop(A_meas)
        valleys, depths = get_drop_depths(delta_drop, FS_GRU)

        A_mean    = float(np.mean(A_meas))
        drop_mean = float(np.mean(depths))
        drop_std  = float(np.std(depths))
        drop_min  = float(np.min(depths))
        drop_max  = float(np.max(depths))
        mae_pct   = MAE_REPORTED / drop_mean * 100 if drop_mean > 0 else float('nan')

        results[name] = dict(t=t, A_meas=A_meas, delta_drop=delta_drop,
                             valleys=valleys, depths=depths,
                             A_mean=A_mean, drop_mean=drop_mean,
                             drop_std=drop_std, drop_min=drop_min,
                             drop_max=drop_max)

        print(f"{name:>8}  {A_mean:>10.4f}  {drop_mean:>12.4f}  {drop_std:>10.4f}  "
              f"{drop_min:>10.4f}  {drop_max:>10.4f}  {mae_pct:>10.1f}%")

    # ── Plot 1: Drop depth per session ───────────────────────────────────────
    fig, axes = plt.subplots(len(ALL_FILES), 1,
                              figsize=(14, 2.5 * len(ALL_FILES)), sharex=False)

    for ax, (name, res) in zip(axes, results.items()):
        t           = res["t"]
        delta_drop  = res["delta_drop"]
        valleys     = res["valleys"]
        depths      = res["depths"]
        drop_mean   = res["drop_mean"]

        ax.plot(t, delta_drop, color='orange', lw=0.8, alpha=0.8)
        ax.scatter(t[valleys], delta_drop[valleys],
                   color='red', s=30, zorder=5, label=f'drops (n={len(depths)})')
        ax.axhline(0,          color='gray',  linestyle='--', lw=0.5)
        ax.axhline(-drop_mean, color='blue',  linestyle='--', lw=1,
                   label=f'mean depth={drop_mean:.4f}')
        ax.axhline(-MAE_REPORTED, color='green', linestyle=':', lw=1.5,
                   label=f'MAE={MAE_REPORTED:.4f}')
        ax.set_ylabel("Δ_drop")
        ax.set_title(f"{name}  |  drop mean={drop_mean:.4f}  "
                     f"MAE/drop={MAE_REPORTED/drop_mean*100:.1f}%")
        ax.legend(loc='upper right', fontsize=7)

    axes[-1].set_xlabel("Time (s)")
    plt.suptitle("Drop Depth Analysis — MAE relative to drop size per session",
                 fontsize=12, y=1.01)
    plt.tight_layout()
    save1 = os.path.join(OUTPUT_DIR, "drop_depth_analysis.png")
    plt.savefig(save1, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"\n[Plot] saved → {save1}")

    # ── Plot 2: Summary bar chart ─────────────────────────────────────────────
    names      = list(results.keys())
    drop_means = [results[n]["drop_mean"] for n in names]
    drop_stds  = [results[n]["drop_std"]  for n in names]
    mae_pcts   = [MAE_REPORTED / d * 100 for d in drop_means]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Bar: drop depth
    bars = axes[0].bar(names, drop_means, yerr=drop_stds,
                       color='steelblue', alpha=0.7, capsize=4)
    axes[0].axhline(MAE_REPORTED, color='red', linestyle='--',
                    label=f'MAE={MAE_REPORTED:.4f}')
    axes[0].set_ylabel("Drop depth (µm)")
    axes[0].set_title("Mean Drop Depth per Session")
    axes[0].legend()

    # Bar: MAE as % of drop
    colors = ['green' if p < 20 else 'orange' if p < 40 else 'red'
              for p in mae_pcts]
    axes[1].bar(names, mae_pcts, color=colors, alpha=0.7)
    axes[1].axhline(20, color='green',  linestyle='--', alpha=0.5, label='20% threshold')
    axes[1].axhline(40, color='orange', linestyle='--', alpha=0.5, label='40% threshold')
    axes[1].set_ylabel("MAE / drop depth (%)")
    axes[1].set_title("MAE relative to Drop Size\n(green<20% = good, orange=ok, red=poor)")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    save2 = os.path.join(OUTPUT_DIR, "drop_depth_summary.png")
    plt.savefig(save2, dpi=150)
    plt.close()
    print(f"[Plot] saved → {save2}")

    print(f"\n[Done] ดู drop_depth_analysis.png และ drop_depth_summary.png")