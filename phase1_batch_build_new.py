"""
phase1_batch_build_new.py
─────────────────────────────────────────────────────────────────
Phase 1 สำหรับ exp8 + exp9 (baseline slow+fast model)
- ไม่ต้องการ Qm sweep หรือ Qm_ref
- แค่ load phase0/data/*.npy แล้ว build features + A_phys_ref
- output: merged_1k.csv ต่อ session + combined_train.csv, combined_test.csv

A_phys_ref (physics baseline):
  A_phys_ref = C_hat × I_rms
  C_hat = median(A_clean / I_rms) ใน 5s แรก (session-level constant)
  เหมือนเดิมแต่ไม่ต้องการ Qm เลย

Split strategy: chrono
  train = ไฟล์ที่ label เป็น "train" รวมกัน sort ตาม timestamp
  test  = ไฟล์ที่ label เป็น "test"
  (ไม่ทำ interleaved อีกต่อไป)
"""

import os, json, traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════

FS        = 1000
EPS       = 1e-9
BASELINE_S = 5.0   # ใช้ 5s แรกหา C_hat

EXP8_ROOT = r"E:\raw_data\exp8(2026.4.29)"
EXP9_ROOT = r"E:\raw_data\exp9(2026.4.30)"
OUT_DIR   = r"E:\processed_baseline\phase1"   # combined output

# (proc_folder, f_drive_hz, split, label, root)
SESSIONS = [
    # ── exp8 TRAIN ─────────────────────────────────────────
    ("2_fix17.69_exp8.1_p0",   17690, "train", "exp8.1_2V",   EXP8_ROOT),
    ("2_fix17.49_exp8.2_p0",   17490, "train", "exp8.2_2V",   EXP8_ROOT),
    ("2.5_fix17.30_exp8.2_p0", 17300, "train", "exp8.2_2.5V", EXP8_ROOT),
    ("1.5_fix17.97_exp8.2_p0", 17970, "train", "exp8.2_1.5V", EXP8_ROOT),
    ("3_fix17.29_exp8.3_p0",   17290, "train", "exp8.3_3V",   EXP8_ROOT),
    # ── exp8 TEST ──────────────────────────────────────────
    ("1.5_fix17.8_exp8.3_p0",  17800, "test",  "exp8.3_1.5V_te", EXP8_ROOT),  # ← ย้ายจาก train
    ("2_fix17.64_exp8.2_p0",   17640, "test",  "exp8.2_2V_te",   EXP8_ROOT),
    ("2.5_fix17.15_exp8.2_p0", 17150, "test",  "exp8.2_2.5V_te", EXP8_ROOT),
    ("3_fix16.95_exp8.2_p0",   16950, "test",  "exp8.2_3V_te",   EXP8_ROOT),
    # ── exp9 TRAIN ─────────────────────────────────────────
    ("1.5_fix18.04_exp9.1_p0", 18040, "train", "exp9.1_1.5V",  EXP9_ROOT),
    ("2.5_fix17.48_exp9.1_p0", 17480, "train", "exp9.1_2.5V",  EXP9_ROOT),
    ("2.5_fix17.45_exp9.2_p0", 17450, "train", "exp9.2_2.5V",  EXP9_ROOT),
    ("1.5_fix17.88_exp9.3_p0", 17880, "train", "exp9.3_1.5V",  EXP9_ROOT),
    ("3_fix17.1_exp9.4_p0",    17100, "train", "exp9.4_3V",    EXP9_ROOT),
    ("2_fix17.83_exp9.5_p0",   17830, "train", "exp9.5_2V",    EXP9_ROOT),
    # ── exp9 TEST ──────────────────────────────────────────
    ("2_fix17.72_exp9.1_p0",   17720, "test",  "exp9.1_2V_te",  EXP9_ROOT),
    ("2_fix17.51_exp9.3_p0",   17510, "test",  "exp9.3_2V_te",  EXP9_ROOT),
    #("3_fix16.97_exp9.3_p0",   16970, "test",  "exp9.3_3V_te",  EXP9_ROOT),
    ("3_fix16.89_exp9.4_p0",   16890, "test",  "exp9.4_3V_te",  EXP9_ROOT),
]

# ══════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════

def load_npy(data_dir, name, fallback=None, N=None):
    path = os.path.join(data_dir, name)
    if os.path.isfile(path):
        arr = np.load(path).astype(np.float64)
        if N is not None:
            if len(arr) > N: arr = arr[:N]
            elif len(arr) < N:
                arr = np.concatenate([arr, np.full(N - len(arr), arr[-1])])
        return arr
    if fallback is not None:
        return np.full(N or 0, fallback)
    raise FileNotFoundError(f"ไม่พบ {path}")

# ══════════════════════════════════════════════════════════════════
#  BUILD PER SESSION
# ══════════════════════════════════════════════════════════════════

def build_session(proc_folder, f_drive_hz, split, label, root):
    data_dir = os.path.join(root, proc_folder, "phase0", "data")
    out_dir  = os.path.join(root, proc_folder, "phase1", "data")
    plt_dir  = os.path.join(root, proc_folder, "phase1", "plots")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(plt_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {label}  [{split.upper()}]  f_drive={f_drive_hz}Hz")
    print(f"{'='*60}")

    # ── Load phase0 outputs ───────────────────────────────────
    t       = load_npy(data_dir, "t.npy")
    N       = len(t)
    A_meas  = load_npy(data_dir, "A_meas.npy",   N=N)
    A_clean = load_npy(data_dir, "A_clean.npy",   N=N)
    I_rms   = load_npy(data_dir, "I_rms.npy",     N=N)
    V_rms   = load_npy(data_dir, "V_rms.npy",     fallback=0.0, N=N)
    PZT     = load_npy(data_dir, "PZT.npy",       N=N)
    Tool    = load_npy(data_dir, "Tool_temp.npy",  N=N)
    Room    = load_npy(data_dir, "Room_temp.npy",  fallback=np.nan, N=N)

    # phase features (จาก phase0_add_phase)
    sin_ph  = load_npy(data_dir, "phase_sin.npy",  fallback=0.0, N=N)
    cos_ph  = load_npy(data_dir, "phase_cos.npy",  fallback=1.0, N=N)
    ph_mu30 = load_npy(data_dir, "phase_mu30.npy", fallback=0.0, N=N)

    has_V    = bool(np.any(V_rms > 0))
    has_room = bool(~np.all(np.isnan(Room)))
    print(f"  N={N:,} ({t[-1]:.1f}s)  V={'✅' if has_V else '❌'}  "
          f"Room={'✅' if has_room else '❌'}")

    # ── Physics baseline (ไม่ต้องการ Qm) ─────────────────────
    n_base  = int(BASELINE_S * FS)
    I_base  = float(np.median(I_rms[:n_base]))
    A_base  = float(np.median(A_clean[:n_base]))
    C_hat   = A_base / (I_base + EPS)          # µm/A — session constant
    A_phys_ref = C_hat * I_rms                 # simple physics baseline
    print(f"  C_hat={C_hat:.4f}  I_base={I_base:.5f}A  A_base={A_base:.4f}µm")

    # ── Electrical features ───────────────────────────────────
    dI         = np.gradient(I_rms, 1.0/FS)
    I_mu5      = pd.Series(I_rms).rolling(int(5*FS),  min_periods=1).mean().to_numpy()
    I_mu30     = pd.Series(I_rms).rolling(int(30*FS), min_periods=1).mean().to_numpy()
    I_std5     = pd.Series(I_rms).rolling(int(5*FS),  min_periods=1).std(ddof=0).fillna(0).to_numpy()
    I_std30    = pd.Series(I_rms).rolling(int(30*FS), min_periods=1).std(ddof=0).fillna(0).to_numpy()
    I_dev      = I_rms - float(I_rms[0])
    dI_over_I  = dI / (I_rms + EPS)
    cum_I2     = np.cumsum(I_rms**2) / FS
    cum_I2_norm= cum_I2 / (cum_I2[-1] + EPS)
    cum_I_norm = np.cumsum(I_rms) / FS
    cum_I_norm /= (cum_I_norm[-1] + EPS)

    # ── Voltage/Impedance ─────────────────────────────────────
    if has_V:
        Z_raw  = V_rms / (I_rms + EPS)
        Z_app  = pd.Series(Z_raw).rolling(int(2*FS),  min_periods=1).mean().to_numpy()
        Z_mu30 = pd.Series(Z_raw).rolling(int(30*FS), min_periods=1).mean().to_numpy()
        Z_dev  = Z_app - Z_mu30
        dZ_dt  = np.gradient(Z_app, 1.0/FS)
        P_app  = V_rms * I_rms
        V_mu30 = pd.Series(V_rms).rolling(int(30*FS), min_periods=1).mean().to_numpy()
    else:
        Z_app = Z_dev = dZ_dt = P_app = V_mu30 = np.zeros(N)

    # ── Thermal features ──────────────────────────────────────
    pzt_delta  = PZT  - float(PZT[0])
    tool_delta = Tool - float(Tool[0])
    pzt_rate   = pd.Series(np.gradient(PZT, 1.0/FS)) \
                   .rolling(int(30*FS), min_periods=1).mean().to_numpy()
    dT_pzt_tool = PZT - Tool
    room_ref    = float(np.nanmean(Room[:int(5*FS)])) if has_room \
                  else float(np.nanmean(PZT[:int(5*FS)]))
    pzt_vs_room = PZT - room_ref
    t_norm      = t / (t[-1] + EPS)

    # ── Slow target (log-ratio) ───────────────────────────────
    # target สำหรับ slow branch = log(A_clean / A_phys_ref)
    delta_slow  = np.log((A_clean + EPS) / (A_phys_ref + EPS))

    # ── Save per-session CSV ──────────────────────────────────
    df = pd.DataFrame({
        "t":            t.astype(np.float32),
        "label":        label,
        "split":        split,
        "A_meas":       A_meas.astype(np.float32),
        "A_clean":      A_clean.astype(np.float32),
        "A_phys_ref":   A_phys_ref.astype(np.float32),
        "delta_slow":   delta_slow.astype(np.float32),
        # electrical
        "I_rms":        I_rms.astype(np.float32),
        "dI_dt":        dI.astype(np.float32),
        "I_mu5":        I_mu5.astype(np.float32),
        "I_mu30":       I_mu30.astype(np.float32),
        "I_std5":       I_std5.astype(np.float32),
        "I_std30":      I_std30.astype(np.float32),
        "I_dev":        I_dev.astype(np.float32),
        "dI_over_I":    dI_over_I.astype(np.float32),
        "cum_I2_norm":  cum_I2_norm.astype(np.float32),
        "cum_I_norm":   cum_I_norm.astype(np.float32),
        # voltage/impedance
        "V_rms":        V_rms.astype(np.float32),
        "V_mu30":       V_mu30.astype(np.float32),
        "Z_app":        Z_app.astype(np.float32),
        "Z_dev":        Z_dev.astype(np.float32),
        "dZ_dt":        dZ_dt.astype(np.float32),
        "P_app":        P_app.astype(np.float32),
        # thermal
        "PZT":          PZT.astype(np.float32),
        "Tool_temp":    Tool.astype(np.float32),
        "Room_temp":    Room.astype(np.float32),
        "pzt_delta":    pzt_delta.astype(np.float32),
        "tool_delta":   tool_delta.astype(np.float32),
        "pzt_rate":     pzt_rate.astype(np.float32),
        "dT_pzt_tool":  dT_pzt_tool.astype(np.float32),
        "pzt_vs_room":  pzt_vs_room.astype(np.float32),
        "t_norm":       t_norm.astype(np.float32),
        # phase
        "sin_phase":    sin_ph.astype(np.float32),
        "cos_phase":    cos_ph.astype(np.float32),
        "phase_mu30":   ph_mu30.astype(np.float32),
    })

    csv_path = os.path.join(out_dir, "merged_1k.csv")
    df.to_csv(csv_path, index=False)

    # meta
    r2_phys = float(1.0 - np.sum((A_clean - A_phys_ref)**2) /
                    (np.sum((A_clean - A_clean.mean())**2) + EPS))
    meta = dict(label=label, split=split, f_drive_hz=f_drive_hz,
                C_hat=round(C_hat, 5), N=N, duration_s=round(float(t[-1]), 1),
                R2_phys_ref=round(r2_phys, 4))
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"  R²_phys_ref = {r2_phys:.4f}  (baseline ก่อนโมเดล)")
    print(f"  ✅ {csv_path}")

    # ── Quick plot ────────────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    axes[0].plot(t, A_meas,     lw=0.4, color="#3498DB", alpha=0.4, label="A_meas")
    axes[0].plot(t, A_clean,    lw=1.2, color="#2ECC71",            label="A_clean")
    axes[0].plot(t, A_phys_ref, lw=1.0, color="#E74C3C", ls="--",   label=f"A_phys_ref (C={C_hat:.3f})")
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title(f"{label} [{split}]  |  f_drive={f_drive_hz}Hz  R²_phys={r2_phys:.3f}")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.25)

    axes[1].plot(t, delta_slow, lw=0.6, color="#9B59B6", alpha=0.7, label="delta_slow = log(A_clean/A_phys)")
    axes[1].axhline(0, color="k", lw=0.5, ls="--")
    axes[1].set_ylabel("log-ratio")
    axes[1].set_title(f"Slow target (GRU จะเรียนนี้)  std={delta_slow.std():.4f}")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

    axes[2].plot(t, I_rms,  lw=0.6, color="#F39C12", alpha=0.8, label="I_rms")
    axes[2].plot(t, I_mu30, lw=1.5, color="#E74C3C",            label="I_mu30")
    axes[2].plot(t, PZT/100, lw=1.0, color="#95A5A6", alpha=0.7, label="PZT/100 (scaled)")
    axes[2].set_ylabel("Features")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(plt_dir, "p1_overview.png"), dpi=130)
    plt.close()

    return {**meta, "csv_path": csv_path}

# ══════════════════════════════════════════════════════════════════
#  COMBINE TRAIN / TEST
# ══════════════════════════════════════════════════════════════════

def combine_sessions(results):
    train_dfs, test_dfs = [], []
    train_sid, test_sid = 0, 0
    for r in results:
        df = pd.read_csv(r["csv_path"])
        if r["split"] == "train":
            df["session_id"] = train_sid   # ← เพิ่ม
            train_sid += 1
            train_dfs.append(df)
        else:
            df["session_id"] = test_sid    # ← เพิ่ม
            test_sid += 1
            test_dfs.append(df)

    for name, dfs in [("combined_train.csv", train_dfs),
                      ("combined_test.csv",  test_dfs)]:
        if not dfs:
            continue
        combined = pd.concat(dfs, ignore_index=True)
        out_path = os.path.join(OUT_DIR, name)
        combined.to_csv(out_path, index=False)
        labels = combined["label"].unique().tolist()
        print(f"\n  ✅ {name}: {len(combined):,} rows  "
              f"({len(dfs)} sessions: {labels})")

# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    results, failed = [], []

    for proc_folder, f_drive_hz, split, label, root in SESSIONS:
        try:
            r = build_session(proc_folder, f_drive_hz, split, label, root)
            results.append(r)
        except Exception as e:
            print(f"\n❌ FAILED: {label}  —  {e}")
            traceback.print_exc()
            failed.append({"label": label, "error": str(e)})

    # รวม train/test
    print(f"\n{'='*60}")
    print(f"  Combining sessions...")
    combine_sessions(results)

    # Summary
    print(f"\n{'='*60}")
    print(f"  SUMMARY  ({len(results)}/{len(SESSIONS)} sessions)")
    print(f"{'='*60}")
    print(f"  {'':2} {'Label':<20} {'Split':<6} {'N':>8} {'dur(s)':>7} {'R²_phys':>8}")
    print(f"  {'-'*58}")
    for r in results:
        print(f"  {'✅'} {r['label']:<20} {r['split']:<6} "
              f"{r['N']:>8,} {r['duration_s']:>7.1f} {r['R2_phys_ref']:>8.4f}")
    if failed:
        print(f"\n  ❌ Failed: {[f['label'] for f in failed]}")

    print(f"\n  Combined output: {OUT_DIR}")
    print(f"    combined_train.csv — ใช้เทรน phase2+3")
    print(f"    combined_test.csv  — ใช้ evaluate")
    print(f"\n  Next: รัน phase2_slow แล้วชี้ไปที่ combined_train.csv")