# ============================================================
# upper_envelope_cleaning.py
#
# ปัญหา: A_clean จาก sliding window ยังมี periodic drop
# เพราะ moving average โดนดึงลงทุกครั้งที่เกิด drop
#
# วิธีแก้: Upper envelope interpolation
#   1. หา local peaks ของ A_clean (จุดก่อน drop)
#   2. interpolate ระหว่าง peaks → A_envelope
#   3. smooth เบาๆ → A_clean_upper
#
# A_clean_upper คือ "amplitude ถ้าไม่มี drop" = slow trend จริง
#
# Output:
#   p1_envelope_comparison.png
#   p2_zoom_comparison.png     — zoom 4 ช่วง ดู peak detection
#   p3_final_result.png
#   merged_1k.csv updated with A_clean_upper column
# ============================================================

import os
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════

CSV_PATH = r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_processed_Qm\phase1\data\merged_1k.csv"
OUT_DIR  = r"E:\raw_data\exp5(2026.3.27)\upper_envelope"

FS = 1000

# Drop period ของ 1.5V ≈ 6s
MIN_PEAK_DIST_S = 4.0    # ต่ำกว่า period เผื่อ variation
PEAK_PROMINENCE = 0.01   # µm — relative peak ก็พอ

# Final smooth ของ envelope (เบามาก)
SMOOTH_WIN_S = 3.0

EPS = 1e-9

# ══════════════════════════════════════════════════════════════
#  METHODS
# ══════════════════════════════════════════════════════════════

def upper_envelope_peaks(A_clean, fs, min_dist_s, prominence):
    """Peak interpolation: หา peaks แล้ว cubic spline"""
    N        = len(A_clean)
    min_dist = int(min_dist_s * fs)

    peaks, _ = find_peaks(A_clean, distance=min_dist, prominence=prominence)
    if len(peaks) < 3:
        peaks, _ = find_peaks(A_clean, distance=min_dist, prominence=prominence*0.3)

    print(f"  Peaks: {len(peaks)}  avg interval = "
          f"{np.mean(np.diff(peaks))/fs:.2f}s")

    # เพิ่ม boundary
    idx = np.concatenate([[0], peaks, [N-1]])
    val = A_clean[idx]

    f_interp = interp1d(idx, val, kind="cubic",
                        bounds_error=False,
                        fill_value=(val[0], val[-1]))
    env = f_interp(np.arange(N))
    env = np.maximum(env, A_clean * 0.95)   # ไม่ให้ต่ำกว่า A_clean มากเกิน
    return env, peaks


def upper_envelope_rolling_max(A_clean, fs, window_s):
    """Rolling maximum (simpler baseline)"""
    win = int(window_s * fs)
    return pd.Series(A_clean).rolling(win, center=True, min_periods=1).max().to_numpy()


def smooth_savgol(x, fs, win_s, polyorder=3):
    win = int(win_s * fs)
    if win % 2 == 0: win += 1
    win = max(win, 5)
    return savgol_filter(x, window_length=win, polyorder=polyorder)


def residual_quality(A_clean, A_env, fs):
    res    = A_clean - A_env
    ma     = pd.Series(res).rolling(int(10*fs), center=True, min_periods=1).mean().to_numpy()
    sc     = float(ma.std() / (res.std() + EPS))
    return res, ma, sc

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Upper Envelope Cleaning")
    print(f"{'='*60}")

    # Load
    df      = pd.read_csv(CSV_PATH)
    N       = len(df)
    t       = df["t"].values.astype(np.float64)
    A_clean = df["A_clean"].values.astype(np.float64)
    A_meas  = df["A_meas"].values.astype(np.float64) if "A_meas" in df.columns else A_clean
    I_rms   = df["I_rms"].values.astype(np.float64)
    print(f"\n[Load]  N={N:,}  duration={t[-1]:.1f}s")

    # Physics ref
    n_base     = int(5.0 * FS)
    C_hat      = float(np.mean(A_clean[:n_base]) / (np.mean(I_rms[:n_base]) + EPS))
    A_phys_ref = C_hat * I_rms

    # ── Method 1: Peak interpolation ──────────────────────────
    print(f"\n[M1: Peak interpolation]")
    env1_raw, peaks1 = upper_envelope_peaks(
        A_clean, FS, MIN_PEAK_DIST_S, PEAK_PROMINENCE)
    env1 = smooth_savgol(env1_raw, FS, SMOOTH_WIN_S)
    res1, ma1, sc1 = residual_quality(A_clean, env1, FS)
    print(f"  slow_content={sc1:.3f}  res_std={res1.std():.5f}")

    # ── Method 2: Rolling max ──────────────────────────────────
    print(f"\n[M2: Rolling max (window=6s)]")
    env2_raw = upper_envelope_rolling_max(A_clean, FS, 6.0)
    env2     = smooth_savgol(env2_raw, FS, SMOOTH_WIN_S)
    res2, ma2, sc2 = residual_quality(A_clean, env2, FS)
    print(f"  slow_content={sc2:.3f}  res_std={res2.std():.5f}")

    # ── เลือก best ────────────────────────────────────────────
    if sc1 <= sc2:
        best_env, best_res, best_ma, best_sc = env1, res1, ma1, sc1
        best_name = "Peak interp"
    else:
        best_env, best_res, best_ma, best_sc = env2, res2, ma2, sc2
        best_name = "Rolling max"
    print(f"\n[Best]  {best_name}  slow_content={best_sc:.3f}")

    # เปรียบกับ baseline (A_clean เดิม)
    y_raw_std  = np.log(A_clean / (A_phys_ref + EPS)).std()
    y_env_std  = np.log(best_env / (A_phys_ref + EPS)).std()
    noise_pct  = (y_raw_std - y_env_std) / (y_raw_std + EPS) * 100
    print(f"  noise reduced: {noise_pct:.1f}%")

    # ── Save ──────────────────────────────────────────────────
    np.save(os.path.join(OUT_DIR, "A_clean_upper.npy"), best_env.astype(np.float32))
    df["A_clean_upper"]    = best_env.astype(np.float32)
    df["A_clean_upper_m1"] = env1.astype(np.float32)
    df["A_clean_upper_m2"] = env2.astype(np.float32)
    df.to_csv(CSV_PATH, index=False)
    print(f"  ✅ Updated merged_1k.csv")

    # ══════════════════════════════════════════════════════════
    #  PLOTS
    # ══════════════════════════════════════════════════════════

    # Plot 1: Overview comparison
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)

    axes[0].plot(t, A_clean, lw=0.5, color="#3498DB", alpha=0.5, label="A_clean")
    axes[0].plot(t, env1, lw=1.5, color="#E74C3C",
                 label=f"M1 peak interp (sc={sc1:.3f})")
    axes[0].plot(t, env2, lw=1.5, color="#2ECC71", ls="--",
                 label=f"M2 rolling max (sc={sc2:.3f})")
    axes[0].scatter(t[peaks1], A_clean[peaks1], s=12, color="#E74C3C",
                    zorder=5, label=f"Peaks ({len(peaks1)})")
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title("Upper Envelope Methods")
    axes[0].legend(fontsize=8, ncol=2); axes[0].grid(True, alpha=0.25)

    axes[1].plot(t, res1,  lw=0.4, color="#E74C3C", alpha=0.4)
    axes[1].plot(t, ma1,   lw=1.5, color="#E74C3C",
                 label=f"M1 MA  sc={sc1:.3f}")
    axes[1].plot(t, res2,  lw=0.4, color="#2ECC71", alpha=0.4)
    axes[1].plot(t, ma2,   lw=1.5, color="#2ECC71", ls="--",
                 label=f"M2 MA  sc={sc2:.3f}")
    axes[1].axhline(0, color="k", lw=0.8, ls="--")
    axes[1].set_ylabel("Residual (µm)")
    axes[1].set_title("Residual = A_clean - Envelope | MA ≈ 0 = ดี")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

    axes[2].plot(t, A_meas,   lw=0.3, color="#95A5A6", alpha=0.3, label="A_meas")
    axes[2].plot(t, A_clean,  lw=0.5, color="#3498DB", alpha=0.6, label="A_clean")
    axes[2].plot(t, best_env, lw=1.8, color="#E74C3C",
                 label=f"A_clean_upper ({best_name})")
    axes[2].set_ylabel("Amplitude (µm)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title("Final: A_clean_upper = slow trend ไม่มี drop")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p1_envelope_comparison.png"), dpi=150)
    plt.close()

    # Plot 2: Zoom 4 ช่วง
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=False)
    zoom_s  = 20   # วินาที
    starts  = np.linspace(0, max(0, t[-1] - zoom_s), 4)
    for i, ts in enumerate(starts):
        s = int(ts * FS)
        e = min(s + int(zoom_s * FS), N)
        axes[i].plot(t[s:e], A_clean[s:e], lw=0.6, color="#3498DB",
                     alpha=0.6, label="A_clean")
        axes[i].plot(t[s:e], env1[s:e],    lw=1.5, color="#E74C3C",
                     label="M1 peak interp")
        axes[i].plot(t[s:e], env2[s:e],    lw=1.5, color="#2ECC71",
                     ls="--", label="M2 rolling max")
        pk = peaks1[(peaks1 >= s) & (peaks1 < e)]
        axes[i].scatter(t[pk], A_clean[pk], s=20, color="#E74C3C", zorder=5)
        axes[i].set_ylabel("Amplitude (µm)")
        axes[i].set_title(f"Zoom t={t[s]:.0f}–{t[e-1]:.0f}s")
        axes[i].legend(fontsize=7, ncol=3)
        axes[i].grid(True, alpha=0.25)
    plt.suptitle("Zoom: peaks ควรอยู่ที่ยอดก่อน drop", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_zoom_comparison.png"), dpi=150)
    plt.close()

    # Plot 3: Final result
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    axes[0].plot(t, A_clean,  lw=0.6, color="#3498DB", alpha=0.6,
                 label="A_clean (มี drop wave)")
    axes[0].plot(t, best_env, lw=1.8, color="#E74C3C",
                 label=f"A_clean_upper ({best_name})")
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title(f"A_clean_upper  sc={best_sc:.3f}  "
                      f"noise_reduced={noise_pct:.1f}%  "
                      f"{'✅' if best_sc < 0.25 else '⚠️ ยังมี slow wave'}")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.25)

    axes[1].plot(t, best_res, lw=0.4, color="#9B59B6", alpha=0.5,
                 label=f"residual  std={best_res.std():.5f}")
    axes[1].plot(t, best_ma,  lw=1.8, color="k", alpha=0.8,
                 label=f"10s MA  sc={best_sc:.3f}")
    axes[1].axhline(0, color="gray", lw=0.5, ls="--")
    axes[1].set_ylabel("Residual (µm)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_title("Residual หลัง envelope | MA ≈ 0 = พร้อมเทรน slow model")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p3_final_result.png"), dpi=150)
    plt.close()

    # Summary
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  M1 peak interp:  slow_content={sc1:.3f}  "
          f"{'✅' if sc1 < 0.25 else '⚠️'}")
    print(f"  M2 rolling max:  slow_content={sc2:.3f}  "
          f"{'✅' if sc2 < 0.25 else '⚠️'}")
    print(f"  Best: {best_name}  sc={best_sc:.3f}  noise_reduced={noise_pct:.1f}%")
    print()
    if best_sc < 0.25:
        print(f"  ✅ สำเร็จ — ใช้ A_clean_upper เป็น slow target")
        print(f"     ใน slow model เปลี่ยน:")
        print(f"       A_clean_slow = df['A_clean_upper'].values")
    else:
        print(f"  ⚠️  slow_content ยังสูง — ดู p2_zoom_comparison.png")
        print(f"     ถ้า peaks ไม่ตรงยอด: ปรับ MIN_PEAK_DIST_S หรือ PEAK_PROMINENCE")
        print(f"     ถ้ายังไม่ได้: drop อาจมาจากสัญญาณระดับ phase0")
        print(f"     → พิจารณาเทรน fast model เลย เพราะ slow branch พอใช้ได้แล้ว")
    print(f"\n  Outputs: {OUT_DIR}")
    print(f"    p1_envelope_comparison.png")
    print(f"    p2_zoom_comparison.png")
    print(f"    p3_final_result.png")
    print(f"    A_clean_upper.npy")
    print(f"{'='*60}\n")