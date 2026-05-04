# ============================================================
# phase1_batch_build.py  (v2 - normalized Qm target)
#
# Changes from v1:
#   1. f_drive = fn_fix (driving freq), fn_res = fn_sweep (resonance)
#   2. MLP target = Qm_slow_norm = (Qm_slow - Qm_base) / Qm_base
#      -> scale-free, C_scale has no effect
#   3. inference: Qm_pred = Qm_ref * (1 + Qm_pred_norm)
#                 A_phys  = C * I_rms * G_res(f_drive, fn_res, Qm_pred)
# ============================================================

import os, json, traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS           = 1000
EPS          = 1e-9
TAU_S        = 10.0
I_SMOOTH_WIN = 500
BASELINE_S   = 5.0

QM_REF = {"exp5": 40.974, "exp1": 34.634}

EXP5_ROOT = r"E:\\raw_data\\exp5(2026.3.27)"
EXP1_ROOT = r"E:\\raw_data\\exp1(2025.10.28)"

SESSIONS = [
    ("1_fix18.2_processed_Qm",     "1_swp_30s_exp5",   18200, "exp5", "val",   "exp5_1.0V", EXP5_ROOT),
    ("1.5_fix18.0_processed_Qm",   "1.5_swp30s_exp5",  18000, "exp5", "train", "exp5_1.5V", EXP5_ROOT),
    ("2_fix17.7_processed_Qm",     "2_swp30s_exp5",    17700, "exp5", "train", "exp5_2.0V", EXP5_ROOT),
    ("2.5_fix17.3_processed_Qm",   "2.5_swp30s_exp5",  17300, "exp5", "train", "exp5_2.5V", EXP5_ROOT),
    ("3_fix17.0_processed_Qm",     "3_swp30s_exp5",    17000, "exp5", "train", "exp5_3.0V", EXP5_ROOT),
    ("3.5_fix16.7_processed_Qm",   "3.5_swp30s_exp5",  16700, "exp5", "train", "exp5_3.5V", EXP5_ROOT),
    ("1.5nl-fix18_processed_Qm",   "1.5nl-swp",        18000, "exp1", "test",  "exp1_1.5V", EXP1_ROOT),
    ("2.5nl-fix17.37_processed_Qm","2.5nl-swp",        17370, "exp1", "test",  "exp1_2.5V", EXP1_ROOT),
    ("3nl-fix17.37_processed_Qm",  "3nl-swp",          17370, "exp1", "test",  "exp1_3.0V", EXP1_ROOT),
]


def resonance_gain(f_drive, fn_res, Qm):
    r   = np.asarray(f_drive, dtype=np.float64) / fn_res
    den = np.sqrt((r - 1.0 / r) ** 2 * Qm ** 2 + 1.0)
    return 1.0 / (den + EPS)


def apply_ema(x, alpha):
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i - 1]
    return out


def run_build(proc_folder, swp_tag, fn_fix_hz, exp_key, split, label, root):
    phase0_dir = os.path.join(root, proc_folder, "phase0", "data")
    swp_json   = os.path.join(root, proc_folder, "stepQm1_para_sweep",
                              swp_tag, "stepQm1_params_sweep",
                              "params_" + swp_tag + ".json")
    plot_dir = os.path.join(root, proc_folder, "phase1", "plots")
    data_dir = os.path.join(root, proc_folder, "phase1", "data")
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    sep = "=" * 62
    print(f"\n{sep}\n  {label}  [{split.upper()}]\n{sep}")

    t         = np.load(os.path.join(phase0_dir, "t.npy")).astype(np.float64)
    A_meas    = np.load(os.path.join(phase0_dir, "A_meas.npy")).astype(np.float64)
    A_clean   = np.load(os.path.join(phase0_dir, "A_clean.npy")).astype(np.float64)
    I_rms     = np.load(os.path.join(phase0_dir, "I_rms.npy")).astype(np.float64)
    PZT       = np.load(os.path.join(phase0_dir, "PZT.npy")).astype(np.float64)
    Tool_temp = np.load(os.path.join(phase0_dir, "Tool_temp.npy")).astype(np.float64)
    # load new signals (V_rms, Room_temp) — fallback if not yet re-run phase0
    _vpath = os.path.join(phase0_dir, "V_rms.npy")
    _rpath = os.path.join(phase0_dir, "Room_temp.npy")
    V_rms     = np.load(_vpath).astype(np.float64) if os.path.isfile(_vpath) else np.zeros(len(t))
    Room_temp = np.load(_rpath).astype(np.float64) if os.path.isfile(_rpath) else np.full(len(t), np.nan)
    N = len(t)
    has_voltage   = bool(np.any(V_rms > 0))
    has_room_temp = bool(~np.all(np.isnan(Room_temp)))
    print(f"  Loaded: N={N:,} ({t[-1]:.1f}s)  V_rms={'yes' if has_voltage else 'NO'  }  Room={'yes' if has_room_temp else 'NO'}")

    Qm_ref  = QM_REF[exp_key]
    f_drive = float(fn_fix_hz)
    fn_res  = f_drive
    if os.path.isfile(swp_json):
        with open(swp_json) as fh:
            fn_res = float(json.load(fh)["fn_hz"])
    print(f"  f_drive={f_drive:.0f}Hz  fn_res={fn_res:.0f}Hz  Qm_ref={Qm_ref}")

    # STEP A: resonance gain shape (scale doesn't matter)
    f_inst = np.full(N, f_drive)
    G_res  = resonance_gain(f_inst, fn_res, Qm_ref)
    print(f"  G_res mean = {G_res.mean():.6f}")

    # STEP B: Qm_required -> Qm_slow -> normalize
    I_smooth = (pd.Series(I_rms)
                  .rolling(I_SMOOTH_WIN, center=True, min_periods=1)
                  .mean().to_numpy())
    I_safe = np.maximum(I_smooth, EPS)

    G_res_ref   = float(np.median(A_clean / I_safe))
    Qm_required = Qm_ref * (A_clean / I_safe) / (G_res_ref + EPS)

    alpha   = 1.0 - np.exp(-1.0 / (TAU_S * FS))
    Qm_slow = apply_ema(Qm_required, alpha)

    # Normalize -> MLP target (scale-free)
    n_base       = int(BASELINE_S * FS)
    Qm_base      = float(Qm_slow[:n_base].mean())
    Qm_slow_norm = (Qm_slow - Qm_base) / (Qm_base + EPS)

    fast_ratio = float(
        np.std(Qm_required - Qm_slow) / (np.std(Qm_required) + EPS))

    print(f"  Qm_base    = {Qm_base:.4f}")
    print(f"  Qm_norm    : std={Qm_slow_norm.std():.5f}  "
          f"range=[{Qm_slow_norm.min():.4f}, {Qm_slow_norm.max():.4f}]")
    print(f"  fast_ratio = {fast_ratio:.3f}  "
          f"({'slow drift OK' if fast_ratio < 0.3 else 'noisy'})")

    # STEP C: full feature set (electrical + thermal + impedance)
    EPS_F = 1e-9
    dI       = np.gradient(I_rms, 1.0 / FS)
    I_mu30   = (pd.Series(I_rms).rolling(int(30*FS), min_periods=1).mean().to_numpy())
    I_std30  = (pd.Series(I_rms).rolling(int(30*FS), min_periods=1)
                .std(ddof=0).fillna(0).to_numpy())
    I_dev    = I_rms - float(I_rms[0])
    dI_over_I = dI / (I_rms + EPS_F)

    # cumulative I^2 (thermal loading proxy, no sensor needed)
    cum_I2      = np.cumsum(I_rms**2) / FS
    cum_I2_norm = cum_I2 / (cum_I2[-1] + EPS_F)   # 0->1

    # time normalized
    t_norm = t / (t[-1] + EPS_F)

    # thermal features
    pzt_delta   = PZT - float(PZT[0])
    tool_delta  = Tool_temp - float(Tool_temp[0])
    pzt_rate    = (pd.Series(np.gradient(PZT, 1.0/FS))
                   .rolling(int(30*FS), min_periods=1).mean().to_numpy())
    dT_pzt_tool = PZT - Tool_temp

    room_ref    = float(np.nanmean(Room_temp[:int(5*FS)])) if has_room_temp else float(np.nanmean(PZT[:int(5*FS)]))
    pzt_vs_room = PZT - room_ref

    # impedance proxy — smoothed to reduce noise
    if has_voltage:
        Z_raw   = V_rms / (I_rms + EPS_F)
        # smooth Z_app before use (raw dZ_dt is too noisy)
        Z_app   = (pd.Series(Z_raw).rolling(int(2*FS), min_periods=1).mean().to_numpy())
        Z_mu30  = (pd.Series(Z_raw).rolling(int(30*FS), min_periods=1).mean().to_numpy())
        Z_dev   = Z_app - Z_mu30          # relative impedance vs slow baseline
        dZ_dt   = np.gradient(Z_app, 1.0/FS)  # gradient of smoothed Z
        P_app   = V_rms * I_rms
        V_mu30  = (pd.Series(V_rms).rolling(int(30*FS), min_periods=1).mean().to_numpy())
    else:
        Z_app  = np.zeros(N)
        Z_dev  = np.zeros(N)
        dZ_dt  = np.zeros(N)
        P_app  = np.zeros(N)
        V_mu30 = np.zeros(N)

    # cumulative heat proxy from current only (no sensor needed, starts t=0)
    cum_I_norm  = np.cumsum(I_rms) / FS
    cum_I_norm /= (cum_I_norm[-1] + EPS_F)  # 0->1, proxy of ∫I dt

    df_out = pd.DataFrame({
        "t":            t.astype(np.float32),
        "A_meas":       A_meas.astype(np.float32),
        "A_clean":      A_clean.astype(np.float32),
        # electrical
        "I_rms":        I_rms.astype(np.float32),
        "dI_dt":        dI.astype(np.float32),
        "I_mu30":       I_mu30.astype(np.float32),
        "I_std30":      I_std30.astype(np.float32),
        "I_dev":        I_dev.astype(np.float32),
        "dI_over_I":    dI_over_I.astype(np.float32),
        "cum_I2_norm":  cum_I2_norm.astype(np.float32),
        # voltage/impedance
        "V_rms":        V_rms.astype(np.float32),
        "V_mu30":       V_mu30.astype(np.float32),
        "Z_app":        Z_app.astype(np.float32),
        "Z_dev":        Z_dev.astype(np.float32),
        "dZ_dt":        dZ_dt.astype(np.float32),
        "P_app":        P_app.astype(np.float32),
        "cum_I_norm":   cum_I_norm.astype(np.float32),
        # thermal
        "PZT":          PZT.astype(np.float32),
        "Tool_temp":    Tool_temp.astype(np.float32),
        "Room_temp":    Room_temp.astype(np.float32),
        "pzt_delta":    pzt_delta.astype(np.float32),
        "tool_delta":   tool_delta.astype(np.float32),
        "pzt_rate":     pzt_rate.astype(np.float32),
        "dT_pzt_tool":  dT_pzt_tool.astype(np.float32),
        "pzt_vs_room":  pzt_vs_room.astype(np.float32),
        "t_norm":       t_norm.astype(np.float32),
        # Qm
        "Qm_required":  Qm_required.astype(np.float32),
        "Qm_slow":      Qm_slow.astype(np.float32),
        "Qm_slow_norm": Qm_slow_norm.astype(np.float32),
        # physics ref
        "f_drive":      f_inst.astype(np.float32),
        "G_res":        G_res.astype(np.float32),
    })
    csv_path = os.path.join(data_dir, "merged_1k.csv")
    df_out.to_csv(csv_path, index=False)

    meta = {
        "label": label, "split": split, "exp": exp_key,
        "f_drive_hz": f_drive, "fn_res_hz": fn_res,
        "Qm_ref": Qm_ref, "Qm_base": Qm_base,
        "tau_s": TAU_S, "fs_hz": FS, "n_samples": N,
        "fast_ratio": round(fast_ratio, 4),
        "Qm_norm_std": round(float(Qm_slow_norm.std()), 6),
        "Qm_norm_range": [round(float(Qm_slow_norm.min()), 5),
                          round(float(Qm_slow_norm.max()), 5)],
    }
    with open(os.path.join(data_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"  Done: {csv_path}")

    # Plot 1: Qm_slow_norm
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    axes[0].plot(t, A_meas,  lw=0.4, color="#E06C75", alpha=0.35, label="A_meas")
    axes[0].plot(t, A_clean, lw=1.2, color="#61AFEF", label="A_clean")
    axes[0].set_ylabel("Amplitude (um)")
    axes[0].set_title(f"{label} [{split}]  f_drive={f_drive:.0f}  "
                      f"fn_res={fn_res:.0f}  Qm_ref={Qm_ref}  fast_r={fast_ratio:.3f}")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(t, Qm_required, lw=0.5, color="#E06C75", alpha=0.5, label="Qm_required")
    axes[1].plot(t, Qm_slow, lw=1.5, color="#C678DD",
                 label=f"Qm_slow (tau={TAU_S}s)")
    axes[1].axhline(Qm_ref,  color="gray",    ls="--", lw=0.8, label="Qm_ref")
    axes[1].axhline(Qm_base, color="#56B6C2", ls=":",  lw=1.0, label="Qm_base")
    axes[1].set_ylabel("Qm")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(t, Qm_slow_norm, lw=1.5, color="#E5C07B",
                 label="Qm_slow_norm  <- MLP target")
    axes[2].axhline(0, color="k", lw=0.5, ls="--")
    axes[2].set_ylabel("Relative Qm drift")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title(f"norm std={Qm_slow_norm.std():.5f}  "
                      f"range=[{Qm_slow_norm.min():.4f}, {Qm_slow_norm.max():.4f}]")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "p1_qm_norm.png"), dpi=140)
    plt.close()

    # Plot 2: features
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    axes[0].plot(t, I_rms,  lw=0.7, color="#61AFEF", alpha=0.7, label="I_rms")
    axes[0].plot(t, I_mu30, lw=1.5, color="#E5C07B", label="I_mu30 (30s)")
    axes[0].set_ylabel("Current (A)")
    axes[0].set_title(f"{label}  |  MLP features")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(t, pzt_delta, lw=1.0, color="#E06C75", label="dPZT from start")
    axes[1].set_ylabel("dPZT (degC)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25)
    axes[2].plot(t, pzt_rate, lw=0.8, color="#98C379", label="dPZT/dt (30s)")
    axes[2].set_ylabel("dPZT/dt (degC/s)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "p2_features.png"), dpi=140)
    plt.close()

    return {**meta, "csv_path": csv_path}


if __name__ == "__main__":
    results, failed = [], []
    for row in SESSIONS:
        proc_folder, swp_tag, fn_fix_hz, exp_key, split, label, root = row
        try:
            results.append(run_build(proc_folder, swp_tag, fn_fix_hz,
                                     exp_key, split, label, root))
        except Exception as e:
            print(f"\nFAILED: {label}")
            traceback.print_exc()
            failed.append({"label": label, "error": str(e)})

    sep = "=" * 80
    print(f"\n{sep}\n  SUMMARY\n{sep}")
    hdr = f"  {'Label':<16} {'Split':<6} {'f_drive':>8} {'fn_res':>8} {'Qm_base':>8} {'norm_std':>9} {'fast_r':>7}"
    print(hdr)
    print(f"  {'-'*78}")
    for r in results:
        print(f"  {r['label']:<16} {r['split']:<6} "
              f"{r['f_drive_hz']:>8.0f} {r['fn_res_hz']:>8.0f} "
              f"{r['Qm_base']:>8.4f} {r['Qm_norm_std']:>9.6f} "
              f"{r['fast_ratio']:>7.3f}")
    if failed:
        print(f"\n  Failed: {[f['label'] for f in failed]}")
    print(f"\n  Done: {len(results)}/{len(SESSIONS)} sessions")
    print("\n  [Inference]")
    print("  Qm_pred = Qm_ref * (1 + Qm_pred_norm)")
    print("  A_phys  = C * I_rms * G_res(f_drive, fn_res, Qm_pred)")