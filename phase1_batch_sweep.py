# ============================================================
# phase1_batch_sweep.py
# Batch Phase 1 Step 1: Sweep CSV → params.json (fn, Qm, BW)
# รันบนทุก session ของ exp5 และ exp1 พร้อมกัน
#
# Output structure (ต่อ session):
#   {ROOT}/{proc_folder}/stepQm1_para_sweep/{swp_tag}/
#       stepQm1_params_sweep/params_{swp_tag}.json
#       stepQm1_params_sweep/plot_frfcoh_{swp_tag}.png
# ============================================================

import os, json, traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch, csd

# ══════════════════════════════════════════════════════════════════
#  SESSION REGISTRY
#  (swp_csv_name, proc_folder, swp_tag, root)
#  swp_tag  = ชื่อที่ใช้ตั้งชื่อ json และ plot
#  proc_folder = โฟลเดอร์ processed ของ fix session ที่ตรงคู่กัน
# ══════════════════════════════════════════════════════════════════

EXP5_ROOT = r"E:\raw_data\exp5(2026.3.27)"
EXP1_ROOT = r"E:\raw_data\exp1(2025.10.28)"

SESSIONS = [
    # ── exp5 ───────────────────────────────────────────────────
    ("0.5_swp30s_exp5.csv",  "0.5_fix18.5_processed_Qm",  "0.5_swp30s_exp5",  EXP5_ROOT),
    ("1_swp15s_exp5.csv",   "1_fix18.2_processed_Qm",    "1_swp15s_exp5",   EXP5_ROOT),
    ("1.5_swp30s_exp5.csv",  "1.5_fix18.0_processed_Qm",  "1.5_swp30s_exp5",  EXP5_ROOT),
    ("2_swp30s_exp5.csv",    "2_fix17.7_processed_Qm",    "2_swp30s_exp5",    EXP5_ROOT),
    ("2.5_swp30s_exp5.csv",  "2.5_fix17.3_processed_Qm",  "2.5_swp30s_exp5",  EXP5_ROOT),
    ("3_swp15s_exp5.csv",    "3_fix17.0_processed_Qm",    "3_swp15s_exp5",    EXP5_ROOT),
    ("3.5_swp15s_exp5.csv",  "3.5_fix16.7_processed_Qm",  "3.5_swp15s_exp5",  EXP5_ROOT),

    # ── exp1 (test set) ────────────────────────────────────────
    ("0.5nl-swp.csv",        "0.5nl-fix17_processed_Qm",  "0.5nl-swp",        EXP1_ROOT),
    ("1.5nl-swp.csv",        "1.5nl-fix18_processed_Qm",  "1.5nl-swp",        EXP1_ROOT),
    ("2.5nl-swp.csv",        "2.5nl-fix17.37_processed_Qm","2.5nl-swp",       EXP1_ROOT),
    ("3nl-swp.csv",          "3nl-fix17.37_processed_Qm", "3nl-swp",          EXP1_ROOT),
]

# ══════════════════════════════════════════════════════════════════
#  WELCH PARAMS  (เหมือน stepQm1p เดิม)
# ══════════════════════════════════════════════════════════════════

FS       = 100_000
F_MIN    = 15_000
F_MAX    = 25_000
NFFT     = 16_384
NSEG     = 8_192
COH_TH   = 0.80
EPS      = 1e-12


# ══════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════

def find_3db_bandwidth_coh(f_s, m_s, coh_s, i_pk, coh_th=0.80):
    """
    หา -3dB bandwidth เฉพาะในบริเวณที่ coherence ผ่าน threshold
    ป้องกัน BW พองเมื่อ coherence ตกหลัง peak
    """
    peak = float(m_s[i_pk])
    thr  = peak / np.sqrt(2.0)

    # walk left — ต้องผ่าน coherence ด้วย
    iL = i_pk
    while iL > 0 and m_s[iL] >= thr and coh_s[iL] >= coh_th:
        iL -= 1

    # walk right — ต้องผ่าน coherence ด้วย
    iR = i_pk
    while iR < len(m_s) - 1 and m_s[iR] >= thr and coh_s[iR] >= coh_th:
        iR += 1

    fL = float(f_s[iL])
    fR = float(f_s[iR])
    BW = float(max(EPS, fR - fL))
    return fL, fR, BW, thr, peak


def run_sweep(swp_csv_name, proc_folder, swp_tag, root):
    swp_csv = os.path.join(root, swp_csv_name)
    out_dir = os.path.join(root, proc_folder,
                           "stepQm1_para_sweep", swp_tag,
                           "stepQm1_params_sweep")
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {swp_tag}")
    print(f"  CSV : {swp_csv}")
    print(f"  OUT : {out_dir}")
    print(f"{'='*60}")

    if not os.path.isfile(swp_csv):
        raise FileNotFoundError(f"Sweep CSV not found: {swp_csv}")

    # ── Load ──────────────────────────────────────────────────
    df = pd.read_csv(swp_csv)
    for col in ["Current", "Displacement"]:
        if col not in df.columns:
            raise KeyError(f"Missing column '{col}' in {swp_csv}")

    cur  = pd.to_numeric(df["Current"],      errors="coerce").to_numpy(np.float64)
    disp = pd.to_numeric(df["Displacement"], errors="coerce").to_numpy(np.float64)
    mask = np.isfinite(cur) & np.isfinite(disp)
    cur, disp = cur[mask], disp[mask]

    print(f"  Samples : {len(cur):,}  ({len(cur)/FS:.1f} s)")
    if len(cur) < NSEG:
        raise RuntimeError(f"Not enough samples (need ≥{NSEG}, got {len(cur)})")

    # ── Welch H1 ──────────────────────────────────────────────
    f,  Sxx = welch(cur,  fs=FS, nperseg=NSEG, nfft=NFFT)
    _,  Syy = welch(disp, fs=FS, nperseg=NSEG, nfft=NFFT)
    _,  Sxy = csd(cur, disp, fs=FS, nperseg=NSEG, nfft=NFFT)

    H1  = Sxy / (Sxx + EPS)
    coh = np.abs(Sxy)**2 / ((Sxx + EPS) * (Syy + EPS))
    mag = np.abs(H1)

    # ── Band + coherence filter ────────────────────────────────
    band = (f >= F_MIN) & (f <= F_MAX)
    f_b, mag_b, coh_b = f[band], mag[band], coh[band]
    ok = coh_b >= COH_TH
    if ok.sum() < 10:
        raise RuntimeError(
            f"Only {ok.sum()} points pass coherence≥{COH_TH}. "
            f"Check sweep data quality.")

    idx  = np.argsort(f_b[ok])
    f_s  = f_b[ok][idx]
    m_s  = mag_b[ok][idx]

    # ── Peak + BW ─────────────────────────────────────────────
    i_pk       = int(np.argmax(m_s))
    fn         = float(f_s[i_pk])
    # แก้เป็น — ส่ง coh_s เข้าไปด้วย
# ต้องดึง coh ของ coherence-passed region ออกมาด้วย sort เดียวกัน
    coh_s = coh_b[ok][idx]   # เพิ่มบรรทัดนี้หลัง idx = np.argsort(...)
    fL, fR, BW, thr, peak = find_3db_bandwidth_coh(f_s, m_s, coh_s, i_pk, COH_TH)
    Qm         = float(fn / BW)

    print(f"  fn  = {fn:.3f} Hz")
    print(f"  BW  = {BW:.3f} Hz")
    print(f"  Qm  = {Qm:.4f}")

    # ── Save JSON ─────────────────────────────────────────────
    params = {
        "level_name":      swp_tag,
        "input_file":      swp_csv,
        "input_type":      "csv",
        "fs_hz":           FS,
        "method":          "Welch_H1",
        "f_range_hz":      [F_MIN, F_MAX],
        "nfft":            NFFT,
        "nperseg":         NSEG,
        "coh_threshold":   COH_TH,
        "fn_hz":           fn,
        "bw_hz":           BW,
        "Qm":              Qm,
        "fL_hz":           fL,
        "fR_hz":           fR,
        "peak_mag":        peak,
        "minus3db_level":  thr,
        "n_valid_samples": int(len(cur)),
    }
    json_path = os.path.join(out_dir, f"params_{swp_tag}.json")
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(params, fp, indent=2)

    # ── Plot ──────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), dpi=130, sharex=True)

    ax1.plot(f_s, m_s, lw=1.5, color="#4A90D9")
    ax1.axhline(thr, color="gray", ls="--", lw=1.2, label="-3 dB")
    ax1.axvline(fn,  color="#E8593C", ls="--", lw=1.6, label=f"fn={fn:.1f} Hz")
    ax1.axvline(fL,  color="#2ECC71", ls="--", lw=1.2, label="f1")
    ax1.axvline(fR,  color="#2ECC71", ls="--", lw=1.2, label="f2")
    ax1.text(0.02, 0.95,
             f"fn={fn:.2f} Hz\nBW={BW:.2f} Hz\nQm={Qm:.2f}",
             transform=ax1.transAxes, va="top",
             bbox=dict(facecolor="white", alpha=0.75))
    ax1.set_title(f"{swp_tag}  |  FRF Magnitude (coherence-passed)")
    ax1.set_ylabel("|H1|")
    ax1.legend(fontsize=8); ax1.grid(True, alpha=0.25)
    xpad = 1500
    ax1.set_xlim(max(F_MIN, fn - xpad), min(F_MAX, fn + xpad))

    ax2.plot(f_b, coh_b, lw=1.2, color="#4A90D9")
    ax2.axhline(COH_TH, color="#E8593C", ls="--", lw=1.4,
                label=f"coh≥{COH_TH}")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Coherence")
    ax2.set_ylim(0, 1.05)
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    plot_path = os.path.join(out_dir, f"plot_frfcoh_{swp_tag}.png")
    fig.savefig(plot_path)
    plt.close(fig)

    print(f"  ✅  json  → {json_path}")
    print(f"  ✅  plot  → {plot_path}")
    return params


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    results, failed = [], []

    for swp_csv_name, proc_folder, swp_tag, root in SESSIONS:
        try:
            p = run_sweep(swp_csv_name, proc_folder, swp_tag, root)
            results.append(p)
        except Exception as e:
            print(f"\n❌ FAILED: {swp_tag}")
            traceback.print_exc()
            failed.append({"tag": swp_tag, "error": str(e)})

    # ── Summary ──────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  SWEEP BATCH SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Session':<25} {'fn (Hz)':>12} {'BW (Hz)':>10} {'Qm':>8}")
    print(f"  {'-'*57}")
    for p in results:
        print(f"  {p['level_name']:<25} {p['fn_hz']:>12.2f} "
              f"{p['bw_hz']:>10.2f} {p['Qm']:>8.3f}")
    if failed:
        print(f"\n  ❌ Failed ({len(failed)}):")
        for f in failed:
            print(f"     {f['tag']}: {f['error']}")
    print(f"\n  ✅ Done: {len(results)}/{len(SESSIONS)} sessions")

    # params.json path lookup (ใช้ใน phase1_batch_build.py ถัดไป)
    print(f"\n{'='*60}")
    print("  params.json paths (copy ใช้ใน phase1_batch_build.py):")
    print(f"{'='*60}")
    for row, p in zip(SESSIONS, results):
        swp_csv_name, proc_folder, swp_tag, root = row
        json_path = os.path.join(
            root, proc_folder,
            "stepQm1_para_sweep", swp_tag,
            "stepQm1_params_sweep", f"params_{swp_tag}.json")
        print(f"  {swp_tag:<28} → {json_path}")