# ============================================================
# tau_sweep_diagnostic.py
#
# ไม่มีการ train — แค่ plot เปรียบเทียบ A_clean_slow
# สำหรับ tau หลายค่าเพื่อตัดสินใจว่าจะใช้ค่าไหน
#
# สิ่งที่ดูใน output:
#   p1_tau_comparison.png  — A_clean_slow ทุก tau overlay
#   p2_residual_per_tau.png — residual (A_clean - A_slow) ทุก tau
#   p3_noise_reduction.png  — % noise reduced ต่อ tau
#   p4_target_quality.png   — y_slow std ต่อ tau
#
# เกณฑ์เลือก tau:
#   noise_reduced > 30%        → smooth เพียงพอ
#   A_slow ยังจับ trend ได้    → ไม่ smooth จนแบน
#   residual ไม่มี slow wave   → slow branch ทำหน้าที่ครบ
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════

CSV_PATH  = r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_processed_Qm\phase1\data\merged_1k.csv"
OUT_DIR   = r"E:\raw_data\exp5(2026.3.27)\tau_sweep_diag"

FN_REF_HZ  = 18_000.0
BASELINE_S = 5.0
FS         = 1000

# tau ที่จะ sweep (วินาที)
TAU_LIST = [0.1, 2, 4, 6, 8, 10, 12, 15, 20]

EPS = 1e-9

# ══════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════

def ema_smooth(x, tau_s, fs):
    alpha = 1.0 - np.exp(-1.0 / (tau_s * fs))
    out   = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i-1]
    return out


def moving_average(x, win):
    """Symmetric moving average (box filter)"""
    return pd.Series(x).rolling(win, center=True, min_periods=1).mean().to_numpy()


def compute_stats(A_clean, A_slow, A_phys_ref):
    """คำนวณ metrics สำหรับเปรียบเทียบ tau"""
    y_raw  = np.log(A_clean / (A_phys_ref + EPS))
    y_slow = np.log(A_slow  / (A_phys_ref + EPS))
    res    = A_clean - A_slow

    noise_reduced_pct = (y_raw.std() - y_slow.std()) / (y_raw.std() + EPS) * 100
    target_std        = y_slow.std()
    residual_std      = res.std()

    # slow drift ที่เหลือใน residual (ถ้า MA ของ residual ≠ 0 คือมี slow เหลือ)
    res_ma  = moving_average(res, int(10 * FS))   # 10s MA
    residual_slow_content = res_ma.std() / (res.std() + EPS)   # ต่ำดี

    return {
        "noise_reduced_pct":      noise_reduced_pct,
        "target_std":             target_std,
        "residual_std":           residual_std,
        "residual_slow_content":  residual_slow_content,  # ควร < 0.2
        "y_raw_std":              y_raw.std(),
        "y_slow": y_slow,
        "residual": res,
        "res_ma": res_ma,
    }

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Tau Sweep Diagnostic")
    print(f"  tau values: {TAU_LIST}")
    print(f"{'='*60}")

    # ── Load ──────────────────────────────────────────────────
    df      = pd.read_csv(CSV_PATH)
    N       = len(df)
    t       = df["t"].values.astype(np.float64)
    A_clean = df["A_clean"].values.astype(np.float64)
    I_rms   = df["I_rms"].values.astype(np.float64)

    # A_phys_ref
    n_base     = int(BASELINE_S * FS)
    C_hat      = float(np.mean(A_clean[:n_base]) / (np.mean(I_rms[:n_base]) + EPS))
    A_phys_ref = C_hat * I_rms
    y_raw      = np.log(A_clean / (A_phys_ref + EPS))

    print(f"\n[Data]  N={N:,}  duration={t[-1]:.1f}s")
    print(f"[Physics]  C_hat={C_hat:.5f}")
    print(f"[Target raw]  y_raw std={y_raw.std():.5f}  "
          f"range=[{y_raw.min():.4f},{y_raw.max():.4f}]")

    # ── Sweep ──────────────────────────────────────────────────
    results = {}
    print(f"\n{'─'*60}")
    print(f"  {'tau':>5}  {'noise%':>8}  {'y_std':>8}  "
          f"{'res_std':>9}  {'slow_content':>13}  recommend")
    print(f"  {'-'*58}")

    for tau in TAU_LIST:
        A_slow = ema_smooth(A_clean, tau, FS)
        stats  = compute_stats(A_clean, A_slow, A_phys_ref)
        results[tau] = {"A_slow": A_slow, **stats}

        # เกณฑ์ตัดสิน
        ok_noise = stats["noise_reduced_pct"] > 25
        ok_slow  = stats["residual_slow_content"] < 0.25
        ok_trend = stats["target_std"] > 0.005   # ไม่ smooth จนแบน

        if ok_noise and ok_slow and ok_trend:
            rec = "✅ GOOD"
        elif ok_noise and ok_trend:
            rec = "⚠️  slow wave เหลือ"
        elif ok_trend:
            rec = "❌ noise ยังเยอะ"
        else:
            rec = "❌ smooth เกิน"

        print(f"  {tau:>5}s  {stats['noise_reduced_pct']:>7.1f}%  "
              f"{stats['target_std']:>8.5f}  "
              f"{stats['residual_std']:>9.5f}  "
              f"{stats['residual_slow_content']:>13.3f}  {rec}")

    # ── เลือก best tau ─────────────────────────────────────────
    # score = noise_reduced * (1 - residual_slow_content)
    # สูงดีทั้งคู่
    scores = {}
    for tau, r in results.items():
        if r["target_std"] > 0.005:   # ไม่ smooth จนแบน
            scores[tau] = r["noise_reduced_pct"] * (1 - r["residual_slow_content"])
    best_tau = max(scores, key=scores.get) if scores else TAU_LIST[len(TAU_LIST)//2]
    print(f"\n  Best tau (auto): {best_tau}s  (score={scores.get(best_tau,0):.2f})")

    # ══════════════════════════════════════════════════════════
    #  PLOTS
    # ══════════════════════════════════════════════════════════

    colors = plt.cm.RdYlGn(np.linspace(0.1, 0.9, len(TAU_LIST)))

    # Plot 1: A_slow overlay ทุก tau
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(t, A_clean, lw=0.5, color="#3498DB", alpha=0.4, label="A_clean (raw)")
    for i, tau in enumerate(TAU_LIST):
        lw = 2.0 if tau == best_tau else 0.8
        ls = "-" if tau == best_tau else "--"
        axes[0].plot(t, results[tau]["A_slow"], lw=lw, ls=ls, color=colors[i],
                     label=f"τ={tau}s" + (" ← best" if tau == best_tau else ""))
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title("A_clean_slow per tau — ดูว่า tau ไหนจับ trend ได้โดยไม่โดน drop")
    axes[0].legend(fontsize=7, ncol=5); axes[0].grid(True, alpha=0.25)

    # zoom: y_slow (log correction)
    axes[1].plot(t, y_raw, lw=0.4, color="#3498DB", alpha=0.4, label="y_raw")
    for i, tau in enumerate(TAU_LIST):
        lw = 2.0 if tau == best_tau else 0.8
        axes[1].plot(t, results[tau]["y_slow"], lw=lw, color=colors[i],
                     label=f"τ={tau}s")
    axes[1].axhline(0, color="k", lw=0.5, ls="--")
    axes[1].set_ylabel("log(A_slow/A_phys_ref)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_title("y_slow (target) per tau — ควรเป็น smooth trend, ไม่มีคลื่น drop")
    axes[1].legend(fontsize=7, ncol=5); axes[1].grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p1_tau_comparison.png"), dpi=150); plt.close()

    # Plot 2: Residual ต่อ tau (A_clean - A_slow)
    n_tau = len(TAU_LIST)
    ncols = 4
    nrows = (n_tau + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4*nrows), sharex=True)
    axes = axes.flatten()
    for i, tau in enumerate(TAU_LIST):
        res    = results[tau]["residual"]
        res_ma = results[tau]["res_ma"]
        sc     = results[tau]["residual_slow_content"]
        axes[i].plot(t, res,    lw=0.4, color="#9B59B6", alpha=0.5,
                     label=f"residual  std={res.std():.4f}")
        axes[i].plot(t, res_ma, lw=1.5, color="k", alpha=0.8,
                     label=f"10s MA  std={res_ma.std():.4f}")
        axes[i].axhline(0, color="gray", lw=0.5, ls="--")
        ok = "✅" if sc < 0.25 else "⚠️"
        axes[i].set_title(f"τ={tau}s  slow_content={sc:.3f} {ok}",
                          fontsize=9)
        axes[i].legend(fontsize=7); axes[i].grid(True, alpha=0.25)
        axes[i].set_ylabel("Residual (µm)" if i%ncols==0 else "")
        if i >= n_tau: axes[i].set_visible(False)
    plt.suptitle("Residual (A_clean - A_slow) per tau\n"
                 "MA ≈ 0 ตลอด = slow branch ทำหน้าที่ครบ", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_residual_per_tau.png"), dpi=150); plt.close()

    # Plot 3: Summary metrics bar charts
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    taus = list(results.keys())
    noise_pcts   = [results[t]["noise_reduced_pct"]     for t in taus]
    slow_content = [results[t]["residual_slow_content"]  for t in taus]
    target_stds  = [results[t]["target_std"]             for t in taus]

    col_bars = ["#2ECC71" if t==best_tau else "#3498DB" for t in taus]

    axes[0].bar([str(t) for t in taus], noise_pcts, color=col_bars, edgecolor="white")
    axes[0].axhline(25, color="k", lw=1, ls="--", label="threshold 25%")
    axes[0].set_xlabel("tau (s)"); axes[0].set_ylabel("Noise reduced (%)")
    axes[0].set_title("Noise Reduction\n(ต้องการ > 25%)")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.25, axis="y")

    col_slow = ["#2ECC71" if v<0.25 else "#E74C3C" for v in slow_content]
    axes[1].bar([str(t) for t in taus], slow_content, color=col_slow, edgecolor="white")
    axes[1].axhline(0.25, color="k", lw=1, ls="--", label="threshold 0.25")
    axes[1].set_xlabel("tau (s)"); axes[1].set_ylabel("Slow content in residual")
    axes[1].set_title("Residual Slow Content\n(ต้องการ < 0.25)")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25, axis="y")

    axes[2].bar([str(t) for t in taus], target_stds, color=col_bars, edgecolor="white")
    axes[2].axhline(0.005, color="k", lw=1, ls="--", label="min std 0.005")
    axes[2].set_xlabel("tau (s)"); axes[2].set_ylabel("Target std")
    axes[2].set_title("Target (y_slow) Std\n(ต้องการ > 0.005 = ไม่ smooth จนแบน)")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25, axis="y")

    # highlight best
    for ax in axes:
        ticks = [str(t) for t in taus]
        if str(best_tau) in ticks:
            idx = ticks.index(str(best_tau))
            ax.get_children()[idx].set_edgecolor("#E74C3C")
            ax.get_children()[idx].set_linewidth(2.5)

    plt.suptitle(f"Tau Sweep Summary  |  Best tau = {best_tau}s  (highlighted)", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p3_summary_metrics.png"), dpi=150); plt.close()

    # Plot 4: Best tau detail
    A_best = results[best_tau]["A_slow"]
    res_best = results[best_tau]["residual"]
    res_ma_best = results[best_tau]["res_ma"]
    y_best = results[best_tau]["y_slow"]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    axes[0].plot(t, A_clean, lw=0.5, color="#3498DB", alpha=0.4, label="A_clean (raw)")
    axes[0].plot(t, A_best,  lw=1.8, color="#E74C3C",            label=f"A_clean_slow (τ={best_tau}s)")
    axes[0].plot(t, A_phys_ref, lw=0.8, color="#95A5A6", ls="--",label="A_phys_ref", alpha=0.6)
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title(f"Best tau = {best_tau}s  |  "
                      f"noise reduced {results[best_tau]['noise_reduced_pct']:.1f}%")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.25)

    axes[1].plot(t, y_raw,   lw=0.5, color="#3498DB", alpha=0.5, label="y_raw (noisy target)")
    axes[1].plot(t, y_best,  lw=1.8, color="#E74C3C",            label=f"y_slow τ={best_tau}s (clean target)")
    axes[1].axhline(0, color="k", lw=0.5, ls="--")
    axes[1].set_ylabel("log(A/A_phys_ref)")
    axes[1].set_title(f"Target comparison  |  "
                      f"raw std={y_raw.std():.5f}  slow std={y_best.std():.5f}")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

    axes[2].plot(t, res_best,    lw=0.4, color="#9B59B6", alpha=0.5,
                 label=f"residual  std={res_best.std():.5f}")
    axes[2].plot(t, res_ma_best, lw=2.0, color="k", alpha=0.8,
                 label=f"10s MA  std={res_ma_best.std():.5f}")
    axes[2].axhline(0, color="gray", lw=0.5, ls="--")
    sc = results[best_tau]["residual_slow_content"]
    axes[2].set_ylabel("A_clean − A_slow (µm)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title(f"Residual  |  slow_content={sc:.3f}  "
                      f"({'✅ MA ≈ 0 ดี' if sc < 0.25 else '⚠️ MA ยังมี trend'})")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p4_best_tau_detail.png"), dpi=150); plt.close()

    # ── Summary ───────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  RECOMMENDATION")
    print(f"{'='*60}")
    print(f"  Best tau (auto score): {best_tau}s")
    print()
    print(f"  {'tau':>5}  {'noise%':>8}  {'y_std':>8}  {'res_std':>9}  "
          f"{'slow%':>7}  status")
    print(f"  {'-'*56}")
    for tau in TAU_LIST:
        r  = results[tau]
        sc = r["residual_slow_content"]
        ok_n = r["noise_reduced_pct"] > 25
        ok_s = sc < 0.25
        ok_t = r["target_std"] > 0.005
        status = "✅" if (ok_n and ok_s and ok_t) else \
                 "⚠️" if (ok_t and (ok_n or ok_s)) else "❌"
        mark = " ← BEST" if tau == best_tau else ""
        print(f"  {tau:>5}s  {r['noise_reduced_pct']:>7.1f}%  "
              f"{r['target_std']:>8.5f}  {r['residual_std']:>9.5f}  "
              f"{sc*100:>6.1f}%  {status}{mark}")
    print()
    print(f"  เกณฑ์เลือก:")
    print(f"    noise_reduced > 25%     → smooth เพียงพอ")
    print(f"    slow_content < 25%      → residual ไม่มี slow wave เหลือ")
    print(f"    target_std  > 0.005     → ไม่ smooth จนแบน")
    print()
    print(f"  Outputs: {OUT_DIR}")
    print(f"    p1_tau_comparison.png   — A_slow ทุก tau overlay")
    print(f"    p2_residual_per_tau.png — residual + MA ทุก tau")
    print(f"    p3_summary_metrics.png  — bar chart 3 metrics")
    print(f"    p4_best_tau_detail.png  — best tau detail")
    print()
    print(f"  ดู p4 แล้วตัดสินใจ: ถ้า MA ≈ 0 ตลอด → ใช้ tau={best_tau}s")
    print(f"  แล้วใส่ค่านี้ใน SMOOTH_TARGET_TAU ของ phase2_slow_v5.py")
    print(f"{'='*60}\n")