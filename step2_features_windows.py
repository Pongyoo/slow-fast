"""
Step 2 (session-based split): โหลดหลาย CSV + แยก train/val ตาม session
=======================================================================
Train sessions : 0.5V, 1V, 1.5V, 2V, 2.5V, 3.5V  (ครอบคลุม drop ทุก range)
Val session    : 3V                                 (interpolate ระหว่างช่วง)
Test           : ข้อมูลปีก่อน (ทำแยกตอน evaluate)

Output : X_train.npy, y_train.npy
         X_val.npy,   y_val.npy
         session_info.npy
         feature_check_{session}.png
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────────
# CONFIG — ใส่ path ไฟล์จริง
# ─────────────────────────────────────────────

TRAIN_FILES = [
    r"E:\raw_data\exp5(2026.3.27)\0.5_fix18.5_exp5.csv",
    r"E:\raw_data\exp5(2026.3.27)\1_fix18.2_exp5.csv",
    r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_exp5.csv",
    r"E:\raw_data\exp5(2026.3.27)\2_fix17.7_exp5.csv",
    r"E:\raw_data\exp5(2026.3.27)\2.5_fix17.3_exp5.csv",
    r"E:\raw_data\exp5(2026.3.27)\3.5_fix16.7_exp5.csv",   # ← รวม drop ใหญ่สุดใน train
]

VAL_FILES = [
    r"E:\raw_data\exp5(2026.3.27)\3_fix17.0_exp5.csv",     # ← val: interpolate range
]

OUTPUT_DIR = r"C:\Users\ploy\Desktop\ML\GRU_2\processed_periodic_drop\3rd_version\step2_features_windows"

FS_RAW          = 100_000
DOWNSAMPLE_1    = 100
DOWNSAMPLE_2    = 10
FS_PROC         = FS_RAW  // DOWNSAMPLE_1   # 1000 Hz
FS_GRU          = FS_PROC // DOWNSAMPLE_2   # 100 Hz

BP_LOW          = 15_000
BP_HIGH         = 25_000
BP_ORDER        = 4

RMS_WINDOW_SEC      = 0.05
BASELINE_WINDOW_SEC = 30.0
SIGMA_WINDOW_SEC    = 1.0
CALIB_SEC           = 20.0

WINDOW_SEC  = 5.0
W           = int(WINDOW_SEC * FS_GRU)   # 500 samples


# ─────────────────────────────────────────────
# FUNCTIONS (เหมือนเดิม)
# ─────────────────────────────────────────────

def load_csv(path):
    df = pd.read_csv(path)
    for col in ["Time", "Displacement", "Current"]:
        if col not in df.columns:
            raise ValueError(f"ไม่พบ column '{col}' ใน {os.path.basename(path)}\n"
                             f"columns ที่มี: {list(df.columns)}")
    return (df["Time"].values.astype(np.float64),
            df["Displacement"].values.astype(np.float64),
            df["Current"].values.astype(np.float64))

def bandpass_filter(signal, fs, low, high, order=4):
    nyq  = fs / 2.0
    b, a = butter(order, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, signal)

def rolling_rms(signal, fs, window_sec):
    w = int(window_sec * fs)
    s = pd.Series(signal**2)
    return np.sqrt(s.rolling(w, min_periods=1, center=True).mean().values)

def create_delta_drop_label(A_meas, fs, baseline_window_sec):
    w = int(baseline_window_sec * fs)
    A_baseline = (pd.Series(A_meas)
                  .rolling(w, center=True, min_periods=1)
                  .mean().values)
    return A_meas - A_baseline, A_baseline

def normalize(arr):
    mu  = arr.mean()
    std = arr.std()
    std = std if std > 1e-8 else 1.0
    return (arr - mu) / std, mu, std

def make_sliding_windows(X, y, window_size):
    N = len(y)
    M = N - window_size
    X_win = np.zeros((M, window_size, X.shape[1]), dtype=np.float32)
    y_win = np.zeros(M, dtype=np.float32)
    for i in range(M):
        X_win[i] = X[i : i + window_size]
        y_win[i] = y[i + window_size]
    return X_win, y_win

def estimate_T_hat(A_meas, fs, calib_sec):
    n_calib  = int(calib_sec * fs)
    A_calib  = A_meas[:n_calib]
    smooth_w = int(1.0 * fs)
    A_smooth = (pd.Series(A_calib)
                .rolling(smooth_w, min_periods=1, center=True)
                .mean().values)
    distance_samples = int(3.0 * fs)
    valleys, _ = find_peaks(-A_smooth, distance=distance_samples,
                             prominence=0.01)
    if len(valleys) < 2:
        print(f"  [WARNING] พบ valley น้อยเกินไป → ใช้ T̂ default = 6.0s")
        return 6.0
    intervals = np.diff(valleys) / fs
    T_hat = float(np.mean(intervals))
    cv    = float(np.std(intervals) / T_hat * 100)
    print(f"  [Calibrate] T̂={T_hat:.2f}s  CV={cv:.1f}%  ({len(valleys)} valleys)")
    return T_hat


def estimate_phase_offset(A_meas, T_hat, fs):
    """
    หา phase offset ณ t=0 ของ session
    เพื่อให้ sin/cos align กับ drop cycle จริง ไม่ว่า session จะเริ่มตรงไหน

    Logic: valley ของ drop ควรตรงกับ cos = -1 (phase = π)
           หา valley ที่ prominent ที่สุดใน 2T แรก แล้วคำนวณ phi กลับ
    """
    search_len = int(2 * T_hat * fs)
    A_search   = A_meas[:search_len]
    smooth_w   = int(1.0 * fs)
    A_smooth   = (pd.Series(A_search)
                  .rolling(smooth_w, min_periods=1, center=True)
                  .mean().values)

    distance_samples = int(T_hat * fs * 0.5)
    valleys, props   = find_peaks(-A_smooth,
                                   distance=distance_samples,
                                   prominence=0.005)
    if len(valleys) == 0:
        print(f"  [WARNING] phase offset: ไม่พบ valley → phi=0.0")
        return 0.0

    # เลือก valley ที่ prominent ที่สุด
    best_idx       = np.argmax(props["prominences"])
    t_first_valley = valleys[best_idx] / fs

    # valley อยู่ที่ cos(2π*t/T + phi) = -1  →  phi = π - 2π*t/T
    phi = np.pi - (2 * np.pi * t_first_valley / T_hat)
    phi = (phi + np.pi) % (2 * np.pi) - np.pi   # normalize ให้อยู่ใน [-π, π]

    print(f"  [Phase]    first valley @ t={t_first_valley:.2f}s  "
          f"phi={np.degrees(phi):.1f}°")
    return phi


# ─────────────────────────────────────────────
# PROCESS ONE SESSION
# ─────────────────────────────────────────────

def process_session(csv_path, session_name, output_dir):
    print(f"\n  Session: {session_name}")

    t_raw, disp_raw, curr_raw = load_csv(csv_path)

    # Displacement
    disp_bp  = bandpass_filter(disp_raw, FS_RAW, BP_LOW, BP_HIGH, BP_ORDER)
    disp_rms = rolling_rms(disp_bp, FS_RAW, RMS_WINDOW_SEC)
    A_meas   = disp_rms[::DOWNSAMPLE_1][::DOWNSAMPLE_2]
    t_raw_ds = t_raw[::DOWNSAMPLE_1][::DOWNSAMPLE_2]
    t        = t_raw_ds - t_raw_ds[0]

    T_hat = estimate_T_hat(A_meas, FS_GRU, CALIB_SEC)
    phi   = estimate_phase_offset(A_meas, T_hat, FS_GRU)

    delta_drop, A_baseline = create_delta_drop_label(A_meas, FS_GRU,
                                                      BASELINE_WINDOW_SEC)
    dd_std = float(delta_drop.std())
    dd_std = dd_std if dd_std > 1e-8 else 1.0

    # Current
    curr_bp  = bandpass_filter(curr_raw, FS_RAW, BP_LOW, BP_HIGH, BP_ORDER)
    I_rms    = rolling_rms(curr_bp, FS_RAW, RMS_WINDOW_SEC)[::DOWNSAMPLE_1][::DOWNSAMPLE_2]

    N = min(len(A_meas), len(I_rms))
    A_meas, t, delta_drop, I_rms = (A_meas[:N], t[:N],
                                     delta_drop[:N], I_rms[:N])

    dI_dt         = np.gradient(I_rms) * FS_GRU
    sigma_w       = int(SIGMA_WINDOW_SEC * FS_GRU)
    rolling_sigma = (pd.Series(I_rms)
                     .rolling(sigma_w, min_periods=1, center=True)
                     .std(ddof=0).values)

    I_rms_n,  mu_I,   std_I   = normalize(I_rms)
    dI_n,     mu_dI,  std_dI  = normalize(dI_dt)
    sigma_n,  mu_sig, std_sig = normalize(rolling_sigma)

    sin_feat = np.sin(2 * np.pi * t / T_hat + phi)
    cos_feat = np.cos(2 * np.pi * t / T_hat + phi)

    X = np.stack([I_rms_n, dI_n, sigma_n, sin_feat, cos_feat], axis=1)

    X_win, y_win = make_sliding_windows(X, delta_drop, W)
    print(f"  [Windows] {X_win.shape[0]:,}  |  "
          f"drop range [{delta_drop.min():.3f}, {delta_drop.max():.3f}]")

    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(14, 7), sharex=True)
    axes[0].plot(t, A_meas,     lw=0.8, alpha=0.7, label='A_meas')
    axes[0].plot(t, A_baseline, lw=2,   color='red', label='baseline')
    axes[0].set_title(f"{session_name}  |  T̂={T_hat:.2f}s")
    axes[0].legend()
    axes[1].plot(t, delta_drop, color='orange', lw=0.8, label='delta_drop')
    axes[1].axhline(0, color='gray', linestyle='--', lw=0.5)
    axes[1].legend()
    axes[2].plot(t, sin_feat, lw=0.8, label='sin')
    axes[2].plot(t, cos_feat, lw=0.8, label='cos')
    axes[2].set_xlabel("Time (s)")
    axes[2].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir,
                f"feature_check_{session_name}.png"), dpi=120)
    plt.close()

    norm_params = {
        "I_rms":  (mu_I,   std_I),
        "dI_dt":  (mu_dI,  std_dI),
        "sigma":  (mu_sig, std_sig),
        "T_hat":  T_hat,
        "phi":    phi,
        "dd_std": dd_std,   # ← ใช้ scale delta_drop กลับตอน inference
    }
    return X_win, y_win, norm_params


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Train sessions ────────────────────────────────────────────────────────
    print("=" * 55)
    print("TRAIN SESSIONS")
    print("=" * 55)
    train_X, train_y, all_info = [], [], {}

    for csv_path in TRAIN_FILES:
        name = os.path.splitext(os.path.basename(csv_path))[0]
        X_win, y_win, norm_params = process_session(csv_path, name, OUTPUT_DIR)
        train_X.append(X_win)
        train_y.append(y_win)
        all_info[name] = norm_params

    X_train = np.concatenate(train_X, axis=0)
    y_train = np.concatenate(train_y, axis=0)

    # ── Val sessions ──────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("VAL SESSIONS")
    print("=" * 55)
    val_X, val_y = [], []

    for csv_path in VAL_FILES:
        name = os.path.splitext(os.path.basename(csv_path))[0]
        X_win, y_win, norm_params = process_session(csv_path, name, OUTPUT_DIR)
        val_X.append(X_win)
        val_y.append(y_win)
        all_info[name] = norm_params

    X_val = np.concatenate(val_X, axis=0)
    y_val = np.concatenate(val_y, axis=0)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'=' * 55}")
    print(f"[Summary]")
    print(f"  Train : {X_train.shape}  "
          f"drop range [{y_train.min():.3f}, {y_train.max():.3f}]")
    print(f"  Val   : {X_val.shape}  "
          f"drop range [{y_val.min():.3f}, {y_val.max():.3f}]")
    print(f"{'=' * 55}")

    # ── บันทึก ────────────────────────────────────────────────────────────────
    np.save(os.path.join(OUTPUT_DIR, "X_train.npy"),      X_train)
    np.save(os.path.join(OUTPUT_DIR, "y_train.npy"),      y_train)
    np.save(os.path.join(OUTPUT_DIR, "X_val.npy"),        X_val)
    np.save(os.path.join(OUTPUT_DIR, "y_val.npy"),        y_val)
    np.save(os.path.join(OUTPUT_DIR, "session_info.npy"), all_info)

    print(f"\n[Step 2 Done] Output → {OUTPUT_DIR}")
    print(f"  X_train.npy  {X_train.shape}")
    print(f"  X_val.npy    {X_val.shape}")
    print(f"\nไป Step 3 ได้เลย")