# ============================================================
# phase0_add_phase.py
#
# เพิ่ม phase V-I feature เข้า phase0 data ที่มีอยู่แล้ว
# ไม่ต้อง re-run phase0 ใหม่ทั้งหมด — แค่ load raw CSV
# แล้ว compute phase series แล้ว save เป็น .npy เพิ่ม
#
# Physics rationale:
#   ที่ resonance:  phase(V, I) ≈ 0°
#   f_drive < fn:  phase > 0  (V นำ I)
#   f_drive > fn:  phase < 0  (V ตาม I)
#   thermal drift → fn shift → phase drift ตามเวลา
#   → phase เป็น direct proxy ของ resonance detuning
#
# Method: Short-window cross-spectrum at f_drive
#   S_VI = FFT(V_window) × conj(FFT(I_window))
#   phi  = angle(S_VI[idx_f_drive])
#
# Output per session (เพิ่มใน phase0/data/):
#   phase_VI.npy       — instantaneous phase (rad), 1kHz
#   phase_sin.npy      — sin(phase), 1kHz
#   phase_cos.npy      — cos(phase), 1kHz
#   phase_mu30.npy     — 30s rolling mean of phase, 1kHz
#   phase_diag.png     — diagnostic plot
#
# FS_RAW = 100000 Hz (V และ I เก็บพร้อมกัน, ไม่มี delay)
# ============================================================

import os, json, traceback
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════
#  CONFIG — แก้ตรงนี้
# ══════════════════════════════════════════════════════════════

EXP8_ROOT = r"E:\raw_data\exp8(2026.4.29)"
EXP9_ROOT = r"E:\raw_data\exp9(2026.4.30)"

# (csv_filename, processed_folder, f_drive_hz, label, root)
# f_drive = ความถี่ที่ตั้งใน fix file (Hz)
SESSIONS = [
    # exp8 TRAIN
    ("2_fix17.69_exp8.1.csv",   "2_fix17.69_exp8.1_p0",   17690, "exp8.1_2V",   EXP8_ROOT),
    ("1.5_fix17.97_exp8.2.csv", "1.5_fix17.97_exp8.2_p0", 17970, "exp8.2_1.5V", EXP8_ROOT),
    ("2_fix17.49_exp8.2.csv",   "2_fix17.49_exp8.2_p0",   17490, "exp8.2_2V",   EXP8_ROOT),
    ("2.5_fix17.30_exp8.2.csv", "2.5_fix17.30_exp8.2_p0", 17300, "exp8.2_2.5V", EXP8_ROOT),
    ("1.5_fix17.8_exp8.3.csv",  "1.5_fix17.8_exp8.3_p0",  17800, "exp8.3_1.5V", EXP8_ROOT),
    ("3_fix17.29_exp8.3.csv",   "3_fix17.29_exp8.3_p0",   17290, "exp8.3_3V",   EXP8_ROOT),
    # exp8 TEST
    ("1.5_fix17.70_exp8.3.csv", "1.5_fix17.70_exp8.3_p0", 17700, "exp8.3_1.5V_te", EXP8_ROOT),
    ("2_fix17.64_exp8.2.csv",   "2_fix17.64_exp8.2_p0",   17640, "exp8.2_2V_te",   EXP8_ROOT),
    ("2.5_fix17.15_exp8.2.csv", "2.5_fix17.15_exp8.2_p0", 17150, "exp8.2_2.5V_te", EXP8_ROOT),
    ("3_fix16.95_exp8.2.csv",   "3_fix16.95_exp8.2_p0",   16950, "exp8.2_3V_te",   EXP8_ROOT),
    # exp9 TRAIN
    ("1.5_fix18.04_exp9.1.csv", "1.5_fix18.04_exp9.1_p0", 18040, "exp9.1_1.5V", EXP9_ROOT),
    ("2.5_fix17.48_exp9.1.csv", "2.5_fix17.48_exp9.1_p0", 17480, "exp9.1_2.5V", EXP9_ROOT),
    ("2.5_fix17.45_exp9.2.csv", "2.5_fix17.45_exp9.2_p0", 17450, "exp9.2_2.5V", EXP9_ROOT),
    ("1.5_fix17.88_exp9.3.csv", "1.5_fix17.88_exp9.3_p0", 17880, "exp9.3_1.5V", EXP9_ROOT),
    ("3_fix17.1_exp9.4.csv",    "3_fix17.1_exp9.4_p0",    17100, "exp9.4_3V",   EXP9_ROOT),
    ("2_fix17.83_exp9.5.csv",   "2_fix17.83_exp9.5_p0",   17830, "exp9.5_2V",   EXP9_ROOT),
    # exp9 TEST
    ("2_fix17.72_exp9.1.csv",   "2_fix17.72_exp9.1_p0",   17720, "exp9.1_2V_te",  EXP9_ROOT),
    ("2_fix17.51_exp9.3.csv",   "2_fix17.51_exp9.3_p0",   17510, "exp9.3_2V_te",  EXP9_ROOT),
    #("3_fix16.97_exp9.3.csv",   "3_fix16.97_exp9.3_p0",   16970, "exp9.3_3V_te",  EXP9_ROOT),
    ("3_fix16.89_exp9.4.csv",   "3_fix16.89_exp9.4_p0",   16890, "exp9.4_3V_te",  EXP9_ROOT),
]

FS_RAW    = 100_000   # Hz — raw sampling rate (V, I, Displacement)
FS_DS     = 1_000     # Hz — downsampled rate (เหมือน A_clean)
DS_FACTOR = FS_RAW // FS_DS   # = 100

# Phase computation window (samples ที่ raw rate)
# ใหญ่พอให้เห็น หลายรอบ ที่ f_drive
# 20ms @ 100kHz = 2000 samples → เห็น ~360 cycles ที่ 18kHz
WIN_PHASE_MS  = 20    # ms
WIN_PHASE_RAW = int(WIN_PHASE_MS * FS_RAW / 1000)   # = 2000 samples

# Compute phase ทุกกี่ samples (raw) → จะได้ 1kHz หลัง downsample
PHASE_STEP = DS_FACTOR   # = 100 samples → 1ms → 1kHz

# Rolling mean window สำหรับ slow trend ของ phase
PHASE_MU_WIN_S = 30   # วินาที (ที่ 1kHz = 30000 samples)

COL_VOLT = "Voltage"
COL_CURR = "Current"
COL_TIME = "Time"

# ══════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════

def parse_time(series):
    """แปลง time column เป็น seconds from start"""
    sample = str(series.iloc[0]).strip()
    try:
        float(sample)
        t = series.astype(float).values
    except ValueError:
        if ":" in sample:
            def mmssf(s):
                p = str(s).strip().split(":")
                return float(p[0]) * 60.0 + float(p[1])
            t = series.apply(mmssf).values.astype(float)
        else:
            t_dt = pd.to_datetime(series, infer_datetime_format=True)
            t = (t_dt - t_dt.iloc[0]).dt.total_seconds().values
    return t - t[0]


def compute_phase_crossspectrum(V_win, I_win, fs, f_drive):
    """
    Phase difference V leads I via cross-spectrum at f_drive.

    S_VI = FFT(V) × conj(FFT(I))
    phi  = angle(S_VI) at bin closest to f_drive

    Returns: phi in radians, range (-π, π)
    Positive phi → V leads I → f_drive < fn (below resonance)
    Negative phi → V lags I  → f_drive > fn (above resonance)
    At resonance: phi ≈ 0
    """
    N    = len(V_win)
    freq = np.fft.rfftfreq(N, 1.0 / fs)
    idx  = int(np.argmin(np.abs(freq - f_drive)))

    Vf = np.fft.rfft(V_win - V_win.mean())[idx]
    If = np.fft.rfft(I_win - I_win.mean())[idx]

    # Cross-spectrum: S_VI = V × conj(I)
    # angle(S_VI) = angle(V) - angle(I) = phase lead of V over I
    S_VI = Vf * np.conj(If)
    phi  = float(np.angle(S_VI))
    return phi


def compute_phase_series(V_raw, I_raw, fs_raw, f_drive,
                         win_samples, step_samples, fs_ds):
    """
    Compute rolling phase at 1kHz from raw signals.

    Returns: phase_series (N_ds,) in radians
    """
    N_raw = min(len(V_raw), len(I_raw))
    phases = []

    for start in range(0, N_raw - win_samples, step_samples):
        V_win = V_raw[start: start + win_samples]
        I_win = I_raw[start: start + win_samples]
        phi   = compute_phase_crossspectrum(V_win, I_win, fs_raw, f_drive)
        phases.append(phi)

    phase_arr = np.array(phases, dtype=np.float32)

    # align length กับ A_clean ที่ downsample แล้ว
    # (อาจต่างกัน 1-2 samples เพราะ RMS window ใน phase0)
    return phase_arr


def rolling_mean(x, win):
    return pd.Series(x).rolling(win, min_periods=1).mean().to_numpy()


# ══════════════════════════════════════════════════════════════
#  SINGLE SESSION
# ══════════════════════════════════════════════════════════════

def run_session(csv_name, proc_folder, f_drive_hz, label, root):
    in_csv   = os.path.join(root, csv_name)
    data_dir = os.path.join(root, proc_folder, "phase0", "data")
    plot_dir = os.path.join(root, proc_folder, "phase0", "plots")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    print(f"\n{'='*58}")
    print(f"  {label}  |  f_drive={f_drive_hz} Hz")
    print(f"{'='*58}")

    # ── Load raw CSV ──────────────────────────────────────────
    df = pd.read_csv(in_csv)
    missing = [c for c in [COL_VOLT, COL_CURR, COL_TIME] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    t_raw = parse_time(df[COL_TIME])
    V_raw = pd.to_numeric(df[COL_VOLT], errors="coerce").fillna(0).values
    I_raw = pd.to_numeric(df[COL_CURR], errors="coerce").fillna(0).values

    # Remove DC offset
    V_raw = V_raw - np.mean(V_raw)
    I_raw = I_raw - np.mean(I_raw)

    N_raw = min(len(V_raw), len(I_raw))
    V_raw = V_raw[:N_raw]
    I_raw = I_raw[:N_raw]
    print(f"  Raw samples: {N_raw:,}  ({t_raw[-1]:.1f}s)")

    # ── Compute phase series ──────────────────────────────────
    print(f"  Computing phase (win={WIN_PHASE_MS}ms, step={PHASE_STEP/FS_RAW*1000:.1f}ms)...")

    phase_series = compute_phase_series(
        V_raw, I_raw,
        fs_raw      = FS_RAW,
        f_drive     = f_drive_hz,
        win_samples = WIN_PHASE_RAW,
        step_samples= PHASE_STEP,
        fs_ds       = FS_DS,
    )
    N_ds = len(phase_series)
    print(f"  Phase samples: {N_ds:,}")

    # ── Load existing t.npy to align length ──────────────────
    t_npy_path = os.path.join(data_dir, "t.npy")
    if os.path.isfile(t_npy_path):
        t_ds   = np.load(t_npy_path)
        N_ref  = len(t_ds)
        # trim or pad to match reference length
        if N_ds > N_ref:
            phase_series = phase_series[:N_ref]
        elif N_ds < N_ref:
            # pad tail with last value
            pad = np.full(N_ref - N_ds, phase_series[-1])
            phase_series = np.concatenate([phase_series, pad])
        N_ds = len(phase_series)
        print(f"  Aligned to t.npy: N={N_ds:,}")
    else:
        print(f"  WARNING: t.npy not found in {data_dir}")
        print(f"           Run phase0_batch.py first, then re-run this script")

    # ── Derived features ──────────────────────────────────────
    sin_phase  = np.sin(phase_series)
    cos_phase  = np.cos(phase_series)
    phase_mu30 = rolling_mean(phase_series, int(30 * FS_DS)).astype(np.float32)

    # Phase stats
    print(f"  Phase:  mean={np.degrees(np.mean(phase_series)):.2f}°  "
          f"std={np.degrees(np.std(phase_series)):.2f}°  "
          f"range=[{np.degrees(phase_series.min()):.1f}°, "
          f"{np.degrees(phase_series.max()):.1f}°]")

    # ── Save ──────────────────────────────────────────────────
    np.save(os.path.join(data_dir, "phase_VI.npy"),   phase_series)
    np.save(os.path.join(data_dir, "phase_sin.npy"),  sin_phase.astype(np.float32))
    np.save(os.path.join(data_dir, "phase_cos.npy"),  cos_phase.astype(np.float32))
    np.save(os.path.join(data_dir, "phase_mu30.npy"), phase_mu30)
    print(f"  ✅ Saved: phase_VI, phase_sin, phase_cos, phase_mu30")

    # ── Diagnostic plot ───────────────────────────────────────
    t_ds_arr = np.load(t_npy_path) if os.path.isfile(t_npy_path) else \
               np.arange(N_ds) / FS_DS

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)

    # Row 1: Phase in degrees
    axes[0].plot(t_ds_arr, np.degrees(phase_series),
                 lw=0.5, color="#E06C75", alpha=0.6, label="phase_VI (°)")
    axes[0].plot(t_ds_arr, np.degrees(phase_mu30),
                 lw=1.5, color="#C678DD", label="phase_mu30 (30s mean)")
    axes[0].axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    axes[0].set_ylabel("Phase V–I (degrees)")
    axes[0].set_title(f"{label}  |  f_drive={f_drive_hz} Hz  |  "
                      f"Phase range: [{np.degrees(phase_series.min()):.1f}°, "
                      f"{np.degrees(phase_series.max()):.1f}°]")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.25)

    # Row 2: sin/cos (circular encoding)
    axes[1].plot(t_ds_arr, sin_phase, lw=0.8, color="#61AFEF",
                 alpha=0.8, label="sin(phase)")
    axes[1].plot(t_ds_arr, cos_phase, lw=0.8, color="#E5C07B",
                 alpha=0.8, label="cos(phase)")
    axes[1].axhline(0, color="k", lw=0.5, ls="--", alpha=0.5)
    axes[1].set_ylabel("sin/cos encoding")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

    # Row 3: A_clean overlay (to check correlation with drift)
    a_path = os.path.join(data_dir, "A_clean.npy")
    if os.path.isfile(a_path):
        A_clean = np.load(a_path)[:N_ds]
        ax3b = axes[2].twinx()
        axes[2].plot(t_ds_arr, np.degrees(phase_mu30),
                     lw=1.5, color="#C678DD", label="phase_mu30 (°)")
        ax3b.plot(t_ds_arr[:len(A_clean)], A_clean,
                  lw=1.0, color="#61AFEF", alpha=0.7, label="A_clean")
        axes[2].set_ylabel("Phase (°)", color="#C678DD")
        ax3b.set_ylabel("A_clean (µm)", color="#61AFEF")
        axes[2].set_title("phase_mu30 vs A_clean — ถ้า corr สูง: phase เป็น feature ที่ดี")
        # compute correlation
        min_n = min(len(A_clean), N_ds)
        corr  = float(np.corrcoef(
            np.degrees(phase_mu30[:min_n]), A_clean[:min_n])[0, 1])
        axes[2].text(0.02, 0.92, f"corr(phase_mu30, A_clean) = {corr:.3f}",
                     transform=axes[2].transAxes, fontsize=9,
                     bbox=dict(boxstyle="round", fc="white", alpha=0.8))
        lines1, labels1 = axes[2].get_legend_handles_labels()
        lines2, labels2 = ax3b.get_legend_handles_labels()
        axes[2].legend(lines1 + lines2, labels1 + labels2, fontsize=8)
    else:
        axes[2].plot(t_ds_arr, np.degrees(phase_mu30),
                     lw=1.5, color="#C678DD")
        axes[2].set_title("A_clean not found (run phase0_batch first)")
    axes[2].set_xlabel("Time (s)")
    axes[2].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "phase_diagnostic.png"), dpi=140)
    plt.close()
    print(f"  Plot: phase_diagnostic.png")

    return {
        "label":      label,
        "N_ds":       N_ds,
        "phase_mean_deg": float(np.degrees(np.mean(phase_series))),
        "phase_std_deg":  float(np.degrees(np.std(phase_series))),
        "phase_range_deg": [float(np.degrees(phase_series.min())),
                            float(np.degrees(phase_series.max()))],
    }


# ══════════════════════════════════════════════════════════════
#  ALSO: add phase to merged_1k.csv (phase1 data)
# ══════════════════════════════════════════════════════════════

def add_phase_to_merged(proc_folder, root, label):
    """
    เพิ่ม phase columns เข้า merged_1k.csv ที่มีอยู่แล้ว
    เพื่อให้ slow model ใช้ได้ทันที
    """
    data_dir   = os.path.join(root, proc_folder, "phase0", "data")
    merged_dir = os.path.join(root, proc_folder, "phase1", "data")
    merged_csv = os.path.join(merged_dir, "merged_1k.csv")

    if not os.path.isfile(merged_csv):
        print(f"  SKIP merged: {merged_csv} not found")
        return

    phase_path   = os.path.join(data_dir, "phase_VI.npy")
    sin_path     = os.path.join(data_dir, "phase_sin.npy")
    cos_path     = os.path.join(data_dir, "phase_cos.npy")
    mu30_path    = os.path.join(data_dir, "phase_mu30.npy")

    if not all(os.path.isfile(p) for p in [phase_path, sin_path, cos_path, mu30_path]):
        print(f"  SKIP merged: phase npy not found — run main first")
        return

    df = pd.read_csv(merged_csv)
    N  = len(df)

    def load_align(path, N):
        arr = np.load(path).astype(np.float32)
        if len(arr) >= N:
            return arr[:N]
        pad = np.full(N - len(arr), arr[-1], dtype=np.float32)
        return np.concatenate([arr, pad])

    df["phase_VI"]   = load_align(phase_path, N)
    df["phase_sin"]  = load_align(sin_path,   N)
    df["phase_cos"]  = load_align(cos_path,   N)
    df["phase_mu30"] = load_align(mu30_path,  N)

    # save back
    df.to_csv(merged_csv, index=False)
    print(f"  ✅ merged_1k.csv updated with phase columns ({label})")


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "="*58)
    print("  phase0_add_phase.py")
    print("  Adding V-I phase features to phase0 data")
    print("="*58)

    results = []
    failed  = []

    for csv_name, proc_folder, f_drive_hz, label, root in SESSIONS:
        try:
            meta = run_session(csv_name, proc_folder, f_drive_hz, label, root)
            add_phase_to_merged(proc_folder, root, label)
            results.append(meta)
        except Exception as e:
            print(f"\n❌ FAILED: {label}  —  {e}")
            traceback.print_exc()
            failed.append({"label": label, "error": str(e)})

    # ── Summary ──────────────────────────────────────────────
    print(f"\n{'='*58}")
    print(f"  SUMMARY")
    print(f"{'='*58}")
    print(f"  {'Label':<16} {'mean°':>8} {'std°':>7} {'range':>20}")
    print(f"  {'-'*55}")
    for r in results:
        rng = f"[{r['phase_range_deg'][0]:.1f}, {r['phase_range_deg'][1]:.1f}]"
        print(f"  {r['label']:<16} {r['phase_mean_deg']:>8.2f} "
              f"{r['phase_std_deg']:>7.2f} {rng:>20}")
    if failed:
        print(f"\n  ❌ Failed: {[f['label'] for f in failed]}")

    print(f"\n  Done: {len(results)}/{len(SESSIONS)} sessions")
    print(f"\n  Output per session (in phase0/data/):")
    print(f"    phase_VI.npy    — instantaneous phase (rad)")
    print(f"    phase_sin.npy   — sin(phase)")
    print(f"    phase_cos.npy   — cos(phase)")
    print(f"    phase_mu30.npy  — 30s rolling mean")
    print(f"    phase_diagnostic.png — plot + corr with A_clean")
    print(f"\n  merged_1k.csv updated with phase columns")
    print(f"\n  Next: add to FEAT_COLS in slow model:")
    print(f"    'sin_phase', 'cos_phase', 'phase_mu30'")
    print(f"    (use sin/cos not raw phase — circular encoding)")
    print("="*58)