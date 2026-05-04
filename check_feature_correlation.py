# ============================================================
# check_feature_correlation.py
#
# วิเคราะห์ว่า features มี correlation กับ q_ratio target จริงไหม
# รันแล้วดูผลก่อนแก้โมเดล
#
# รัน:  python check_feature_correlation.py
# ============================================================

import numpy as np
import pandas as pd
import glob
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── CONFIG ────────────────────────────────────────────────────
EXP5_ROOT = r"E:\raw_data\exp5(2026.3.27)"
EXP1_ROOT = r"E:\raw_data\exp1(2025.10.28)"
OUT_DIR   = r"C:\Users\ploy\Desktop\ML\corr_analysis"

QM_REF = {"exp5": 40.974, "exp1": 34.634}

FEAT_COLS = [
    "I_rms",
    "I_mu30",
    "V_rms",
    "cum_I2_norm",
    "cum_I_norm",
    "pzt_delta",
    "pzt_vs_room",
    "tool_delta",
    "dT_pzt_tool",
    "pzt_rate",
]

os.makedirs(OUT_DIR, exist_ok=True)

# ── FIND FILES ─────────────────────────────────────────────────
files = (
    glob.glob(os.path.join(EXP5_ROOT, "*", "phase1", "data", "merged_1k.csv")) +
    glob.glob(os.path.join(EXP1_ROOT, "*", "phase1", "data", "merged_1k.csv"))
)
print(f"Found {len(files)} merged_1k.csv files")
if len(files) == 0:
    print("ไม่พบไฟล์ ตรวจสอบ path")
    raise SystemExit

# ── PER-SESSION ANALYSIS ────────────────────────────────────────
rows = []
all_corr = {c: [] for c in FEAT_COLS}

for fp in sorted(files):
    exp_key = "exp1" if "exp1" in fp else "exp5"
    Qm_ref  = QM_REF[exp_key]
    label   = os.path.basename(
                os.path.dirname(os.path.dirname(os.path.dirname(fp))))

    df = pd.read_csv(fp)

    # q_ratio target
    q = np.clip(df["Qm_slow"].values / Qm_ref, 0.7, 1.3)
    q_std   = float(q.std())
    q_range = float(q.max() - q.min())

    # correlation + lag-correlation (q may lag behind features)
    session_corr = {"label": label, "exp": exp_key,
                    "q_std": q_std, "q_range": q_range}

    for c in FEAT_COLS:
        if c not in df.columns:
            session_corr[f"r_{c}"] = np.nan
            session_corr[f"lag_{c}"] = np.nan
            continue

        feat  = df[c].values
        n_ds  = 10   # downsample factor
        q_ds  = q[::n_ds]
        f_ds  = feat[::n_ds]
        mask  = ~(np.isnan(q_ds) | np.isnan(f_ds))

        if mask.sum() < 20:
            session_corr[f"r_{c}"]   = np.nan
            session_corr[f"lag_{c}"] = np.nan
            continue

        # Pearson correlation
        r = np.corrcoef(q_ds[mask], f_ds[mask])[0, 1]
        session_corr[f"r_{c}"] = float(r)
        all_corr[c].append(abs(r))

        # lag correlation: feature at t-lag predicts q at t
        # check lags 0, 10, 30, 60, 120 seconds
        best_r, best_lag = abs(r), 0
        lag_secs = [10, 30, 60, 120]
        for lag in lag_secs:
            lag_idx = lag * 1000 // n_ds   # convert s to ds-steps
            if lag_idx >= len(q_ds):
                continue
            q_late = q_ds[lag_idx:]
            f_early = f_ds[:len(q_late)]
            m = ~(np.isnan(q_late) | np.isnan(f_early))
            if m.sum() < 20:
                continue
            r_lag = abs(np.corrcoef(q_late[m], f_early[m])[0, 1])
            if r_lag > best_r:
                best_r, best_lag = r_lag, lag
        session_corr[f"lag_{c}"] = best_lag

    rows.append(session_corr)

df_out = pd.DataFrame(rows)

# ── PRINT SUMMARY ───────────────────────────────────────────────
print("\n" + "="*80)
print("CORRELATION SUMMARY  (|r| between feature and q_ratio = Qm_slow/Qm_ref)")
print("="*80)
header = f"{'Label':<28} {'q_std':>7} {'q_range':>8}  " + \
         "  ".join(f"{c[:9]:>9}" for c in FEAT_COLS)
print(header)
print("-" * len(header))

for _, row in df_out.iterrows():
    corrs = []
    for c in FEAT_COLS:
        r = row.get(f"r_{c}", np.nan)
        lag = row.get(f"lag_{c}", 0)
        if np.isnan(r):
            corrs.append(f"{'N/A':>9}")
        elif lag > 0:
            corrs.append(f"{r:>7.3f}+{lag//60:1d}m")
        else:
            corrs.append(f"{r:>9.3f}")
    print(f"{row['label']:<28} {row['q_std']:>7.5f} {row['q_range']:>8.5f}  " +
          "  ".join(corrs))

print("\n--- Mean |r| across all sessions ---")
rank = []
for c in FEAT_COLS:
    vals = [v for v in all_corr[c] if not np.isnan(v)]
    mean_r = np.mean(vals) if vals else 0
    rank.append((c, mean_r, len(vals)))

rank.sort(key=lambda x: -x[1])
for c, mr, n in rank:
    bar = "█" * int(mr * 30)
    print(f"  {c:<20} {mr:.3f}  {bar}  (n={n})")

# ── PLOT: heatmap of |r| ────────────────────────────────────────
pivot = df_out.set_index("label")[[f"r_{c}" for c in FEAT_COLS]].abs()
pivot.columns = FEAT_COLS

fig, ax = plt.subplots(figsize=(14, max(4, len(rows) * 0.5 + 1)))
im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
ax.set_xticks(range(len(FEAT_COLS)))
ax.set_xticklabels(FEAT_COLS, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(len(pivot)))
ax.set_yticklabels(pivot.index, fontsize=8)
ax.set_title("|Pearson r| : Feature → q_ratio (Qm_slow/Qm_ref)\n"
             "Green=high correlation, Red=low")
plt.colorbar(im, ax=ax, label="|r|")
for i in range(len(pivot)):
    for j in range(len(FEAT_COLS)):
        v = pivot.iloc[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=7, color="black")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "corr_heatmap.png"), dpi=150)
plt.close()
print(f"\nPlot saved → {OUT_DIR}\\corr_heatmap.png")

# ── PLOT: per-session q_ratio vs top-2 features ─────────────────
# find top 2 features by mean |r|
top2 = [c for c, mr, _ in rank[:2]]
for fp in sorted(files)[:3]:   # แค่ 3 sessions แรก เพื่อไม่ให้นาน
    exp_key = "exp1" if "exp1" in fp else "exp5"
    Qm_ref  = QM_REF[exp_key]
    label   = os.path.basename(
                os.path.dirname(os.path.dirname(os.path.dirname(fp))))
    df      = pd.read_csv(fp)
    q       = np.clip(df["Qm_slow"].values / Qm_ref, 0.7, 1.3)
    t       = df["t"].values

    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    axes[0].plot(t, q, lw=1.0, color="#61AFEF", label="q_ratio (target)")
    axes[0].axhline(1.0, color="gray", lw=0.5, ls="--")
    axes[0].set_ylabel("q_ratio"); axes[0].legend(fontsize=8)
    axes[0].set_title(f"{label}  |  q_ratio vs top features  (q_std={q.std():.5f})")
    axes[0].grid(True, alpha=0.25)

    for ax, c in zip(axes[1:], top2):
        if c in df.columns:
            feat = df[c].values
            # normalize to compare shape
            f_n = (feat - feat.mean()) / (feat.std() + 1e-9)
            q_n = (q - q.mean()) / (q.std() + 1e-9)
            ax.plot(t, q_n, lw=0.8, color="#61AFEF", alpha=0.5, label="q_ratio (norm)")
            ax.plot(t, f_n, lw=1.0, color="#E06C75", label=f"{c} (norm)")
            ax.set_ylabel("Norm"); ax.legend(fontsize=8); ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    safe = label.replace(".", "_")
    plt.savefig(os.path.join(OUT_DIR, f"shape_{safe}.png"), dpi=130)
    plt.close()

print(f"Shape plots saved → {OUT_DIR}")
print("\nDone. ดูผลใน:", OUT_DIR)