"""
Step 4: Test on Last Year's Data (2025.10.28)
=============================================
โหลดข้อมูลปีก่อน → calibrate T̂ และ phi แยกต่อ session
→ สร้าง features → รัน GRU → วิเคราะห์ผล

Test files: 1.5nl, 2.5nl, 3nl, 3.5nl (T̂ ต่างจากปีนี้ ~11s)
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

TEST_FILES = {
    "0.5": r"E:\raw_data\exp4(2026.3.26)\0.5_fix18.6.csv",
    "1": r"E:\raw_data\exp4(2026.3.26)\1_fix18.3.csv",
    "1.5": r"E:\raw_data\exp4(2026.3.26)\1.5_fix17.9.csv",
    "2": r"E:\raw_data\exp4(2026.3.26)\2_fix17.63.csv",
    "2.5": r"E:\raw_data\exp4(2026.3.26)\2.5_fix17.3.csv",
    "3": r"E:\raw_data\exp4(2026.3.26)\3_fix17.1.csv",
    "3.5": r"E:\raw_data\exp4(2026.3.26)\3.5_fix16.8.csv",
}

MODEL_PATH = r"C:\Users\ploy\Desktop\ML\GRU_2\processed_periodic_drop\3rd_version\step3_gru_training\gru_model_best.pt"
OUTPUT_DIR = r"C:\Users\ploy\Desktop\ML\GRU_2\processed_periodic_drop\3rd_version\step4_test_thisyear"

FS_RAW          = 100_000
DOWNSAMPLE_1    = 100
DOWNSAMPLE_2    = 10
FS_GRU          = FS_RAW // DOWNSAMPLE_1 // DOWNSAMPLE_2   # 100 Hz

BP_LOW, BP_HIGH, BP_ORDER = 15_000, 25_000, 4
RMS_WINDOW_SEC      = 0.05
BASELINE_WINDOW_SEC = 30.0
SIGMA_WINDOW_SEC    = 1.0
CALIB_SEC           = 20.0   # ความยาวที่ใช้ประมาณ T̂
CALIB_SKIP_SEC      = 0.0    # ข้าม N วิแรก (หลีก transient/double drop)
PHASE_SEARCH_SEC    = 40.0   # หา valley ใน window นี้สำหรับ phi

WINDOW_SEC  = 5.0
W           = int(WINDOW_SEC * FS_GRU)   # 500 samples

INPUT_SIZE  = 5
HIDDEN_SIZE = 32
NUM_LAYERS  = 2
DROPOUT     = 0.3


# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────

class GRUDropCorrector(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.fc  = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


# ─────────────────────────────────────────────
# FUNCTIONS
# ─────────────────────────────────────────────

def load_csv(path):
    df = pd.read_csv(path)
    for col in ["Time", "Displacement", "Current"]:
        if col not in df.columns:
            raise ValueError(f"ไม่พบ column '{col}' ใน {os.path.basename(path)}")

    # รองรับทั้ง numeric time และ datetime string
    try:
        t_raw = df["Time"].values.astype(np.float64)
    except (ValueError, TypeError):
        t_dt  = pd.to_datetime(df["Time"])
        t_raw = (t_dt - t_dt.iloc[0]).dt.total_seconds().values.astype(np.float64)

    return (t_raw,
            df["Displacement"].values.astype(np.float64),
            df["Current"].values.astype(np.float64))

def bandpass_filter(signal, fs, low, high, order=4):
    nyq  = fs / 2.0
    b, a = butter(order, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, signal)

def rolling_rms(signal, fs, window_sec):
    w = int(window_sec * fs)
    return np.sqrt(pd.Series(signal**2)
                   .rolling(w, min_periods=1, center=True).mean().values)

def create_delta_drop_label(A_meas, fs, baseline_window_sec):
    w = int(baseline_window_sec * fs)
    baseline = (pd.Series(A_meas)
                .rolling(w, center=True, min_periods=1)
                .mean().values)
    return A_meas - baseline, baseline

def normalize(arr):
    mu  = arr.mean()
    std = arr.std()
    std = std if std > 1e-8 else 1.0
    return (arr - mu) / std, mu, std

def estimate_T_hat(A_meas, fs, calib_sec, skip_sec=0.0):
    n_skip   = int(skip_sec * fs)
    n_calib  = int(calib_sec * fs)
    A_calib  = A_meas[n_skip : n_skip + n_calib]
    smooth_w = int(1.0 * fs)
    A_smooth = (pd.Series(A_calib)
                .rolling(smooth_w, min_periods=1, center=True)
                .mean().values)
    valleys, _ = find_peaks(-A_smooth,
                             distance=int(3.0 * fs),
                             prominence=0.005)
    if len(valleys) < 2:
        print(f"  [WARNING] valley น้อยเกินไป → T̂ default = 6.0s")
        return 6.0
    intervals = np.diff(valleys) / fs
    T_hat = float(np.mean(intervals))
    cv    = float(np.std(intervals) / T_hat * 100)
    print(f"  [Calibrate] T̂={T_hat:.2f}s  CV={cv:.1f}%  ({len(valleys)} valleys, skip={skip_sec}s)")
    return T_hat

def estimate_phase_offset(A_meas, T_hat, fs, skip_sec=0.0, search_sec=40.0):
    """
    หา phase offset โดย:
    - ข้าม skip_sec แรก (หลีก transient และ double drop)
    - หา valley ที่ prominent ที่สุดใน search_sec ถัดไป
    - คำนวณ phi จาก valley นั้น โดย account สำหรับ t_offset ด้วย
    """
    n_skip      = int(skip_sec * fs)
    n_search    = int(search_sec * fs)
    A_search    = A_meas[n_skip : n_skip + n_search]
    t_offset    = n_skip / fs

    smooth_w    = int(1.0 * fs)
    A_smooth    = (pd.Series(A_search)
                   .rolling(smooth_w, min_periods=1, center=True)
                   .mean().values)

    distance_samples = int(T_hat * fs * 0.5)
    valleys, props   = find_peaks(-A_smooth,
                                   distance=distance_samples,
                                   prominence=0.005)
    if len(valleys) == 0:
        print(f"  [WARNING] phase offset: ไม่พบ valley → phi=0.0")
        return 0.0

    best_idx      = np.argmax(props["prominences"])
    t_valley_true = t_offset + valleys[best_idx] / fs

    phi = np.pi - (2 * np.pi * t_valley_true / T_hat)
    phi = (phi + np.pi) % (2 * np.pi) - np.pi

    print(f"  [Phase]    best valley @ t={t_valley_true:.2f}s  "
          f"phi={np.degrees(phi):.1f}°  (skip={skip_sec}s)")
    return phi

def make_sliding_windows(X, window_size):
    """inference — ไม่มี label"""
    N = len(X)
    M = N - window_size
    X_win = np.zeros((M, window_size, X.shape[1]), dtype=np.float32)
    for i in range(M):
        X_win[i] = X[i : i + window_size]
    return X_win

def get_drop_stats(delta_drop, fs):
    smooth_w  = int(1.0 * fs)
    dd_smooth = pd.Series(delta_drop).rolling(smooth_w, center=True, min_periods=1).mean().values
    valleys, props = find_peaks(-dd_smooth,
                                 distance=int(3.0 * fs),
                                 prominence=0.005)
    if len(valleys) == 0:
        return 0.0, 0.0
    depths = -dd_smooth[valleys]
    return float(np.mean(depths)), float(np.std(depths))


# ─────────────────────────────────────────────
# PROCESS ONE TEST SESSION
# ─────────────────────────────────────────────

def process_and_predict(name, csv_path, model, device):
    print(f"\n{'='*55}\n  Test Session: {name}\n{'='*55}")

    t_raw, disp_raw, curr_raw = load_csv(csv_path)

    # Displacement pipeline
    disp_bp  = bandpass_filter(disp_raw, FS_RAW, BP_LOW, BP_HIGH, BP_ORDER)
    disp_rms = rolling_rms(disp_bp, FS_RAW, RMS_WINDOW_SEC)
    A_meas   = disp_rms[::DOWNSAMPLE_1][::DOWNSAMPLE_2]
    t        = t_raw[::DOWNSAMPLE_1][::DOWNSAMPLE_2]
    t        = t - t[0]

    # Calibrate T̂ และ phi จาก 20s แรก
    T_hat = estimate_T_hat(A_meas, FS_GRU, CALIB_SEC, skip_sec=CALIB_SKIP_SEC)
    phi   = estimate_phase_offset(A_meas, T_hat, FS_GRU, skip_sec=CALIB_SKIP_SEC, search_sec=PHASE_SEARCH_SEC)

    # Label (สำหรับ evaluate เท่านั้น — ไม่ใช้ตอน inference จริง)
    delta_drop_true, A_baseline = create_delta_drop_label(A_meas, FS_GRU,
                                                           BASELINE_WINDOW_SEC)

    # Current pipeline
    curr_bp  = bandpass_filter(curr_raw, FS_RAW, BP_LOW, BP_HIGH, BP_ORDER)
    I_rms    = rolling_rms(curr_bp, FS_RAW, RMS_WINDOW_SEC)[::DOWNSAMPLE_1][::DOWNSAMPLE_2]

    N = min(len(A_meas), len(I_rms))
    A_meas, t, delta_drop_true, I_rms = (A_meas[:N], t[:N],
                                          delta_drop_true[:N], I_rms[:N])

    # Features
    dI_dt         = np.gradient(I_rms) * FS_GRU
    sigma_w       = int(SIGMA_WINDOW_SEC * FS_GRU)
    rolling_sigma = (pd.Series(I_rms)
                     .rolling(sigma_w, min_periods=1, center=True)
                     .std(ddof=0).values)

    I_rms_n,  _, _ = normalize(I_rms)
    dI_n,     _, _ = normalize(dI_dt)
    sigma_n,  _, _ = normalize(rolling_sigma)

    sin_feat = np.sin(2 * np.pi * t / T_hat + phi)
    cos_feat = np.cos(2 * np.pi * t / T_hat + phi)

    X = np.stack([I_rms_n, dI_n, sigma_n, sin_feat, cos_feat], axis=1)

    # Sliding windows → predict
    X_win  = make_sliding_windows(X, W)
    X_tensor = torch.tensor(X_win, dtype=torch.float32).to(device)

    model.eval()
    with torch.no_grad():
        preds = model(X_tensor).cpu().numpy()

    # align: prediction เริ่มที่ index W
    t_pred          = t[W:]
    delta_drop_pred = preds
    delta_drop_ref  = delta_drop_true[W:]

    # Metrics
    residual = delta_drop_ref - delta_drop_pred
    mae  = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(residual**2)))
    drop_mean, drop_std = get_drop_stats(delta_drop_ref, FS_GRU)
    mae_pct = mae / drop_mean * 100 if drop_mean > 0 else float('nan')

    print(f"  [Result] MAE={mae:.4f}  RMSE={rmse:.4f}  "
          f"drop_mean={drop_mean:.4f}  MAE/drop={mae_pct:.1f}%")

    return dict(
        name=name, t=t, t_pred=t_pred,
        A_meas=A_meas, A_baseline=A_baseline,
        delta_drop_true=delta_drop_ref,
        delta_drop_pred=delta_drop_pred,
        residual=residual,
        T_hat=T_hat, phi=phi,
        mae=mae, rmse=rmse,
        drop_mean=drop_mean, drop_std=drop_std, mae_pct=mae_pct,
    )


# ─────────────────────────────────────────────
# PLOT PER SESSION
# ─────────────────────────────────────────────

def plot_session_result(res, save_path):
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # Panel 1: A_meas + baseline
    axes[0].plot(res["t"], res["A_meas"],     lw=0.8, alpha=0.7, label='A_meas')
    axes[0].plot(res["t"], res["A_baseline"], lw=2,   color='red', label='baseline')
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title(f"{res['name']}  |  T̂={res['T_hat']:.2f}s  "
                      f"phi={np.degrees(res['phi']):.1f}°")
    axes[0].legend()

    # Panel 2: delta_drop true vs pred
    axes[1].plot(res["t_pred"], res["delta_drop_true"],
                 color='orange',    lw=0.8, alpha=0.8, label='true')
    axes[1].plot(res["t_pred"], res["delta_drop_pred"],
                 color='steelblue', lw=0.8, alpha=0.8, label='pred')
    axes[1].axhline(0, color='gray', linestyle='--', lw=0.5)
    axes[1].set_ylabel("Δ_drop")
    axes[1].set_title(f"Prediction vs True  |  "
                      f"MAE={res['mae']:.4f}  RMSE={res['rmse']:.4f}  "
                      f"MAE/drop={res['mae_pct']:.1f}%")
    axes[1].legend()

    # Panel 3: residual
    axes[2].plot(res["t_pred"], res["residual"], color='red', lw=0.6, alpha=0.7)
    axes[2].axhline(0, color='gray', linestyle='--', lw=0.8)
    axes[2].set_ylabel("Residual")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title("Residual (true − pred)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"[Device] GPU — {torch.cuda.get_device_name(0)}")
    else:
        print("[Device] CPU")

    # โหลด model
    model = GRUDropCorrector(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print(f"[Model] loaded → {MODEL_PATH}")

    # Test ทุก session
    all_results = {}
    for name, path in TEST_FILES.items():
        res = process_and_predict(name, path, model, device)
        all_results[name] = res
        plot_session_result(
            res,
            save_path=os.path.join(OUTPUT_DIR, f"test_{name}.png")
        )

    # Summary
    print(f"\n{'='*60}")
    print(f"{'Session':>8} {'T̂(s)':>8} {'MAE':>8} {'RMSE':>8} "
          f"{'drop':>8} {'MAE/drop':>10}")
    print("─" * 60)
    for name, res in all_results.items():
        print(f"{name:>8}  {res['T_hat']:>6.2f}  {res['mae']:>8.4f}  "
              f"{res['rmse']:>8.4f}  {res['drop_mean']:>8.4f}  "
              f"{res['mae_pct']:>8.1f}%")

    # Summary bar chart
    names    = list(all_results.keys())
    maes     = [all_results[n]["mae"]     for n in names]
    drops    = [all_results[n]["drop_mean"] for n in names]
    mae_pcts = [all_results[n]["mae_pct"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].bar(names, drops, color='steelblue', alpha=0.7, label='drop depth')
    axes[0].bar(names, maes,  color='red',       alpha=0.7, label='MAE')
    axes[0].set_ylabel("µm")
    axes[0].set_title("Drop Depth vs MAE (Test — Last Year)")
    axes[0].legend()

    colors = ['green' if p < 20 else 'orange' if p < 40 else 'red'
              for p in mae_pcts]
    axes[1].bar(names, mae_pcts, color=colors, alpha=0.8)
    axes[1].axhline(20, color='green',  linestyle='--', alpha=0.5, label='20%')
    axes[1].axhline(40, color='orange', linestyle='--', alpha=0.5, label='40%')
    axes[1].set_ylabel("MAE / drop depth (%)")
    axes[1].set_title("MAE relative to Drop Size (Test)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "test_summary.png"), dpi=150)
    plt.close()

    print(f"\n[Step 4 Done] Output → {OUTPUT_DIR}")
    print(f"  test_{{session}}.png  ×{len(TEST_FILES)}")
    print(f"  test_summary.png")