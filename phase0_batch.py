# ══════════════════════════════════════════════════════════════════
# phase0_batch.py  —  Batch Phase 0 preprocessing
#
# รัน phase0 (Raw CSV → A_meas → A_clean) บนทุก session พร้อมกัน
# Output เก็บใน folder ของแต่ละ session ใน E:\
#
# Split plan:
#   Train : exp5 → 0.5, 1.5, 2.0, 2.5, 3.0, 3.5V
#   Val   : exp5 → 1.0V
#   Test  : exp1 → 0.5, 1.5, 2.5, 3.0
# ══════════════════════════════════════════════════════════════════

import os, json, traceback
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════════
#  SESSION REGISTRY
#  แก้ path ตรงนี้ถ้า folder อยู่ที่อื่น
# ══════════════════════════════════════════════════════════════════

EXP8_ROOT = r"E:\raw_data\exp8(2026.4.29)"
EXP9_ROOT = r"E:\raw_data\exp9(2026.4.30)"

# (csv_filename, processed_folder_name, split_role, voltage_label)
SESSIONS = [
    # ── exp8 TRAIN ────────────────────────────────────────────
    #("2_fix17.69_exp8.1.csv",    "2_fix17.69_exp8.1_p0",    "train", "exp8.1_2V",    EXP8_ROOT),
    #("1.5_fix17.97_exp8.2.csv",  "1.5_fix17.97_exp8.2_p0",  "train", "exp8.2_1.5V",  EXP8_ROOT),
    #("2_fix17.49_exp8.2.csv",    "2_fix17.49_exp8.2_p0",    "train", "exp8.2_2V",    EXP8_ROOT),
    #("2.5_fix17.30_exp8.2.csv",  "2.5_fix17.30_exp8.2_p0",  "train", "exp8.2_2.5V",  EXP8_ROOT),
    #("1.5_fix17.8_exp8.3.csv",   "1.5_fix17.8_exp8.3_p0",   "train", "exp8.3_1.5V",  EXP8_ROOT),
    #("3_fix17.29_exp8.3.csv",    "3_fix17.29_exp8.3_p0",    "train", "exp8.3_3V",    EXP8_ROOT),

    # ── exp8 TEST ─────────────────────────────────────────────
    ("1.5_fix17.70_exp8.3.csv",  "1.5_fix17.70_exp8.3_p0",  "test",  "exp8.3_1.5V_te", EXP8_ROOT),
    #("2_fix17.64_exp8.2.csv",    "2_fix17.64_exp8.2_p0",    "test",  "exp8.2_2V_te",    EXP8_ROOT),
    ("2.5_fix17.15_exp8.2.csv",  "2.5_fix17.15_exp8.2_p0",  "test",  "exp8.2_2.5V_te",  EXP8_ROOT),
    ("3_fix16.95_exp8.2.csv",    "3_fix16.95_exp8.2_p0",    "test",  "exp8.2_3V_te",    EXP8_ROOT),

    # ── exp9 TRAIN ────────────────────────────────────────────
    #("1.5_fix18.04_exp9.1.csv",  "1.5_fix18.04_exp9.1_p0",  "train", "exp9.1_1.5V",  EXP9_ROOT),
    #("2.5_fix17.48_exp9.1.csv",  "2.5_fix17.48_exp9.1_p0",  "train", "exp9.1_2.5V",  EXP9_ROOT),
    #("2.5_fix17.45_exp9.2.csv",  "2.5_fix17.45_exp9.2_p0",  "train", "exp9.2_2.5V",  EXP9_ROOT),
    #("1.5_fix17.88_exp9.3.csv",  "1.5_fix17.88_exp9.3_p0",  "train", "exp9.3_1.5V",  EXP9_ROOT),
    #("3_fix17.1_exp9.4.csv",     "3_fix17.1_exp9.4_p0",     "train", "exp9.4_3V",    EXP9_ROOT),
    #("2_fix17.83_exp9.5.csv",    "2_fix17.83_exp9.5_p0",    "train", "exp9.5_2V",    EXP9_ROOT),

    # ── exp9 TEST ─────────────────────────────────────────────
    #("2_fix17.72_exp9.1.csv",    "2_fix17.72_exp9.1_p0",    "test",  "exp9.1_2V_te",    EXP9_ROOT),
    #("2_fix17.51_exp9.3.csv",    "2_fix17.51_exp9.3_p0",    "test",  "exp9.3_2V_te",    EXP9_ROOT),
    #("3_fix16.97_exp9.3.csv",    "3_fix16.97_exp9.3_p0",    "test",  "exp9.3_3V_te",    EXP9_ROOT),
    #("3_fix16.89_exp9.4.csv",    "3_fix16.89_exp9.4_p0",    "test",  "exp9.4_3V_te",    EXP9_ROOT),
]

# ══════════════════════════════════════════════════════════════════
#  SIGNAL PROCESSING PARAMS  (เหมือน phase0_preprocessing.py เดิม)
# ══════════════════════════════════════════════════════════════════

FS_RAW     = 100_000
BPF_LO     = 15_000
BPF_HI     = 25_000
FILTER_ORD = 4
RMS_WIN_MS = 50
DS_FACTOR  = 100        # → 1 kHz

CALIB_SEC  = 30.0
SMOOTH_SEC = 1.0
PEAK_PROM  = 0.005
CV_WARN    = 0.15

COL_TIME = "Time"
COL_DISP = "Displacement"
COL_CURR = "Current"
COL_VOLT = "Voltage"
USE_COLS = ["Time", "Current", "Displacement", "PZT", "Tool_temp", "Voltage", "Room_temp"]


# ══════════════════════════════════════════════════════════════════
#  HELPERS  (copy จาก phase0_preprocessing.py เดิม)
# ══════════════════════════════════════════════════════════════════

def parse_time_to_seconds(series):
    sample = str(series.iloc[0]).strip()
    def _is_float(s):
        try: float(s); return True
        except: return False
    if _is_float(sample):
        t = series.astype(float).values
    elif ":" in sample and "/" not in sample and len(sample) < 12:
        def mmssf(s):
            p = str(s).strip().split(":")
            return float(p[0]) * 60.0 + float(p[1])
        t = series.apply(mmssf).values.astype(float)
    else:
        t_dt = pd.to_datetime(series, infer_datetime_format=True)
        t = (t_dt - t_dt.iloc[0]).dt.total_seconds().values
    return t - t[0]


def butter_bandpass(x, fs, lo, hi, order=4):
    nyq = 0.5 * fs
    lo_n, hi_n = lo / nyq, hi / nyq
    b, a = butter(order, [lo_n, hi_n], btype="bandpass")
    return filtfilt(b, a, x)


def rolling_rms(x, win):
    x = np.asarray(x, dtype=np.float64)
    cs = np.cumsum(np.insert(x**2, 0, 0.0))
    return np.sqrt((cs[win:] - cs[:-win]) / win)


def calibrate_T_hat_autocorr(A_meas, fs, calib_sec, T_min=2.0, T_max=15.0):
    n_calib = int(calib_sec * fs)
    A_seg   = A_meas[:n_calib].copy()
    x = np.arange(len(A_seg), dtype=np.float64)
    p = np.polyfit(x, A_seg, 1)
    A_seg -= np.polyval(p, x)
    A_seg -= A_seg.mean()
    corr = np.correlate(A_seg, A_seg, mode="full")
    corr = corr[len(corr) // 2:]
    corr /= corr[0]
    lag_min = int(T_min * fs)
    lag_max = min(int(T_max * fs), len(corr) - 1)
    corr_seg = corr[lag_min:lag_max]
    peaks, props = find_peaks(corr_seg, prominence=0.05)
    if len(peaks) == 0:
        peaks, props = find_peaks(corr_seg, prominence=0.01)
    if len(peaks) == 0:
        return 6.25, None
    best  = peaks[np.argmax(props["prominences"])]
    T_hat = (best + lag_min) / fs
    return T_hat, None


# ══════════════════════════════════════════════════════════════════
#  SINGLE SESSION PIPELINE
# ══════════════════════════════════════════════════════════════════

def run_session(csv_name, proc_folder, split_role, label, root):
    in_csv   = os.path.join(root, csv_name)
    out_root = os.path.join(root, proc_folder, "phase0")
    plot_dir = os.path.join(out_root, "plots")
    data_dir = os.path.join(out_root, "data")
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {label}  [{split_role.upper()}]")
    print(f"  CSV  : {in_csv}")
    print(f"  OUT  : {out_root}")
    print(f"{'='*60}")

    # ── STEP 0: Load ──────────────────────────────────────────────
    df = pd.read_csv(in_csv)
    missing = [c for c in USE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    out = df[USE_COLS].copy()
    for c in USE_COLS:
        if c != COL_TIME:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    t_raw_col = parse_time_to_seconds(out[COL_TIME])
    out[COL_TIME] = t_raw_col
    out = out.dropna(subset=[COL_DISP, COL_CURR, "PZT", "Tool_temp"]).reset_index(drop=True)
    print(f"  Rows: {len(out):,}")

    t_raw   = out[COL_TIME].values.astype(np.float64)
    disp    = out[COL_DISP].values.astype(np.float64)
    current = out[COL_CURR].values.astype(np.float64)
    pzt     = out["PZT"].values.astype(np.float64)
    tool    = out["Tool_temp"].values.astype(np.float64)
    voltage = out["Voltage"].values.astype(np.float64) if "Voltage" in out.columns else np.zeros(len(out))
    room    = out["Room_temp"].values.astype(np.float64) if "Room_temp" in out.columns else np.full(len(out), np.nan)

    disp    -= np.nanmean(disp)
    current -= np.nanmean(current)

    # ── STEP 1: BPF → RMS → Downsample ──────────────────────────
    disp_f    = butter_bandpass(disp,    FS_RAW, BPF_LO, BPF_HI, FILTER_ORD)
    current_f = butter_bandpass(current, FS_RAW, BPF_LO, BPF_HI, FILTER_ORD)

    RMS_WIN = int(FS_RAW * RMS_WIN_MS / 1000)
    A_env   = rolling_rms(disp_f,    RMS_WIN)
    I_env   = rolling_rms(current_f, RMS_WIN)
    t_env   = t_raw[RMS_WIN - 1:]

    A_meas = A_env[::DS_FACTOR]
    I_rms  = I_env[::DS_FACTOR]
    t_meas = t_env[::DS_FACTOR]
    fs_ds  = float(FS_RAW / DS_FACTOR)

    # downsample temperature & voltage columns (align to A_meas)
    n_skip   = RMS_WIN - 1
    pzt_ds   = pzt[n_skip:][::DS_FACTOR][:len(A_meas)]
    tool_ds  = tool[n_skip:][::DS_FACTOR][:len(A_meas)]
    volt_ds  = voltage[n_skip:][::DS_FACTOR][:len(A_meas)]
    room_ds  = room[n_skip:][::DS_FACTOR][:len(A_meas)]
    # V_rms: BPF + rolling RMS on voltage (same as current)
    voltage_centered = voltage - np.nanmean(voltage)
    volt_f   = butter_bandpass(voltage_centered, FS_RAW, BPF_LO, BPF_HI, FILTER_ORD)
    V_env    = rolling_rms(volt_f, RMS_WIN)
    V_rms    = V_env[::DS_FACTOR]
    # trim to same length
    n = min(len(A_meas), len(I_rms), len(V_rms), len(t_meas),
            len(pzt_ds), len(tool_ds), len(room_ds))
    A_meas, I_rms, V_rms = A_meas[:n], I_rms[:n], V_rms[:n]
    t_meas   = t_meas[:n]
    pzt_ds, tool_ds, room_ds = pzt_ds[:n], tool_ds[:n], room_ds[:n]

    print(f"  A_meas: mean={A_meas.mean():.4f}  max={A_meas.max():.4f} µm  n={n:,}")

    # ── PHASE 0: T̂ + MA → A_clean ────────────────────────────────
    T_hat, _ = calibrate_T_hat_autocorr(A_meas, fs_ds, CALIB_SEC)

    # CV cross-check
    sw = max(int(SMOOTH_SEC * fs_ds), 1)
    A_sm = pd.Series(A_meas[:int(CALIB_SEC * fs_ds)]).rolling(
        sw, center=True, min_periods=1).mean().values
    min_dist = int(T_hat * fs_ds * 0.5)
    valleys, _ = find_peaks(-A_sm, distance=min_dist, prominence=PEAK_PROM)
    if len(valleys) < 2:
        valleys, _ = find_peaks(-A_sm, distance=min_dist, prominence=PEAK_PROM * 0.3)
    cv = None
    if len(valleys) >= 2:
        intervals = np.diff(valleys) / fs_ds
        cv = float(np.std(intervals) / np.mean(intervals))
        cv_flag = "⚠️" if cv > CV_WARN else "✅"
        print(f"  T̂={T_hat:.3f}s  CV={cv*100:.1f}% {cv_flag}")
    else:
        print(f"  T̂={T_hat:.3f}s  CV=N/A")

    window  = max(int(round(T_hat * fs_ds)), 1)
    A_clean = pd.Series(A_meas).rolling(window, center=True, min_periods=1).mean().values

    # ── PLOTS ────────────────────────────────────────────────────
    # Plot 1: A_meas vs A_clean full session
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(t_meas, A_meas, lw=0.5, color="#E06C75", alpha=0.9, label="A_meas")
    cv_str = f"  CV={cv*100:.1f}%" if cv else ""
    axes[0].set_title(f"{label} [{split_role}]  |  T̂={T_hat:.3f}s{cv_str}")
    axes[0].set_ylabel("Amplitude (µm)"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(t_meas, A_meas,  lw=0.4, color="#E06C75", alpha=0.35, label="A_meas")
    axes[1].plot(t_meas, A_clean, lw=1.2, color="#61AFEF", label="A_clean (MA)")
    axes[1].set_ylabel("Amplitude (µm)"); axes[1].set_xlabel("Time (s)")
    axes[1].set_title("A_clean — drop removed")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "diag_A_clean.png"), dpi=150); plt.close()

    # Plot 2: Temperature
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t_meas, pzt_ds,  lw=1.0, color="#E06C75", label="PZT (°C)")
    ax.plot(t_meas, tool_ds, lw=1.0, color="#98C379", label="Tool_temp (°C)")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"{label}  |  Temperature")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "diag_temperature.png"), dpi=150); plt.close()

    # ── SAVE ─────────────────────────────────────────────────────
    np.save(os.path.join(data_dir, "t.npy"),        t_meas.astype(np.float32))
    np.save(os.path.join(data_dir, "A_meas.npy"),   A_meas.astype(np.float32))
    np.save(os.path.join(data_dir, "A_clean.npy"),  A_clean.astype(np.float32))
    np.save(os.path.join(data_dir, "I_rms.npy"),    I_rms.astype(np.float32))
    np.save(os.path.join(data_dir, "V_rms.npy"),    V_rms.astype(np.float32))
    np.save(os.path.join(data_dir, "PZT.npy"),      pzt_ds.astype(np.float32))
    np.save(os.path.join(data_dir, "Tool_temp.npy"), tool_ds.astype(np.float32))
    np.save(os.path.join(data_dir, "Room_temp.npy"), room_ds.astype(np.float32))

    meta = {
        "label": label, "split": split_role,
        "csv": csv_name, "root": root,
        "fs_hz": fs_ds, "n_samples": int(n),
        "duration_s": round(float(t_meas[-1]), 3),
        "T_hat_s": round(T_hat, 5),
        "CV": round(cv, 5) if cv is not None else None,
        "A_meas_mean": round(float(A_meas.mean()), 6),
        "A_clean_mean": round(float(A_clean.mean()), 6),
        "V_rms_mean": round(float(V_rms.mean()), 6),
        "Room_temp_mean": round(float(np.nanmean(room_ds)), 4),
        "has_voltage": bool(np.any(V_rms > 0)),
        "has_room_temp": bool(~np.all(np.isnan(room_ds))),
    }
    with open(os.path.join(data_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  ✅ Saved → {data_dir}")
    return meta


# ══════════════════════════════════════════════════════════════════
#  MAIN — รันทุก session แล้วสรุป
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    results = []
    failed  = []

    for csv_name, proc_folder, split_role, label, root in SESSIONS:
        try:
            meta = run_session(csv_name, proc_folder, split_role, label, root)
            results.append(meta)
        except Exception as e:
            print(f"\n❌ FAILED: {label}")
            traceback.print_exc()
            failed.append({"label": label, "error": str(e)})

    # ── Summary ──────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  BATCH SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Label':<18} {'Split':<7} {'Duration':>10} {'T̂ (s)':>8} {'CV%':>6} {'A_clean_mean':>14}")
    print(f"  {'-'*65}")
    for m in results:
        cv_str = f"{m['CV']*100:.1f}" if m['CV'] else "N/A"
        print(f"  {m['label']:<18} {m['split']:<7} {m['duration_s']:>9.1f}s "
              f"{m['T_hat_s']:>8.3f} {cv_str:>6} {m['A_clean_mean']:>14.5f}")
    if failed:
        print(f"\n  ❌ Failed ({len(failed)}):")
        for f in failed:
            print(f"     {f['label']}: {f['error']}")
    print(f"\n  ✅ Done: {len(results)}/{len(SESSIONS)} sessions")