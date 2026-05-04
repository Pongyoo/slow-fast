"""
plot_fast_results.py
────────────────────
Plot phase3 fast branch results จาก predictions CSV ของ phase3
ไม่ต้อง retrain — อ่านจาก CSV ที่มีอยู่แล้ว

Output (บันทึกใน OUT_DIR):
  fast_per_session_test.png    — A_clean vs A_hybrid รายไฟล์ test
  fast_residual_test.png       — residual หลัง fast (ควรเล็กกว่า slow residual)
  fast_per_session_train.png   — A_clean vs A_hybrid รายไฟล์ train
  fast_residual_train.png      — residual หลัง fast ของ train
  fast_vs_slow_test.png        — เปรียบเทียบ slow vs hybrid ต่อไฟล์ test
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════════
#  CONFIG — แก้ path ตรงนี้อย่างเดียว
# ══════════════════════════════════════════════════════════════════
#TRAIN_CSV = r"E:\processed_baseline\phase3_fast_chrono\predictions_fast_train.csv"
#TEST_CSV  = r"E:\processed_baseline\phase3_fast_chrono\predictions_fast_test.csv"
#OUT_DIR   = r"E:\processed_baseline\phase3_fast_chrono\plots"

# เปลี่ยนเป็น path ของ phase3_fast_2V
TRAIN_CSV = r"E:\processed_baseline\phase3_fast_2V\predictions_fast_train.csv"
TEST_CSV  = r"E:\processed_baseline\phase3_fast_2V\predictions_fast_test.csv"
OUT_DIR   = r"E:\processed_baseline\phase3_fast_2V\plots"

os.makedirs(OUT_DIR, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────
df_tr = pd.read_csv(TRAIN_CSV)
df_te = pd.read_csv(TEST_CSV)

EPS = 1e-9

def r2(yt, yp):
    mask = ~(np.isnan(yt) | np.isnan(yp))
    yt, yp = yt[mask], yp[mask]
    return float(1 - np.sum((yt - yp)**2) / (np.sum((yt - yt.mean())**2) + EPS))

# ══════════════════════════════════════════════════════════════════
#  1. TEST — A_clean vs A_hybrid รายไฟล์
# ══════════════════════════════════════════════════════════════════
test_labels = df_te["label"].unique()
n = len(test_labels)
ncols = 2
nrows = int(np.ceil(n / ncols))

fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.5))
axes = axes.flatten()

for i, lbl in enumerate(test_labels):
    m   = df_te["label"].values == lbl
    t   = df_te.loc[m, "t"].values
    ac  = df_te.loc[m, "A_clean"].values
    ash = df_te.loc[m, "A_slow_hat"].values
    ahy = df_te.loc[m, "A_hybrid"].values
    r2_slow   = r2(ac, ash)
    r2_hybrid = r2(ac, ahy)

    ax = axes[i]
    ax.plot(t, ac,  lw=0.5, color="#3498DB", alpha=0.5, label="A_clean (target)")
    ax.plot(t, ash, lw=1.0, color="#F39C12", alpha=0.7, ls="--", label=f"A_slow  R²={r2_slow:.3f}")
    ax.plot(t, ahy, lw=1.5, color="#E74C3C", label=f"A_hybrid R²={r2_hybrid:.3f}")
    ax.set_title(f"{lbl}", fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Amplitude (µm)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

r2_slow_all   = r2(df_te["A_clean"].values, df_te["A_slow_hat"].values)
r2_hybrid_all = r2(df_te["A_clean"].values, df_te["A_hybrid"].values)
fig.suptitle(f"Test — A_clean vs A_slow vs A_hybrid\n"
             f"overall R²_slow={r2_slow_all:.4f}  →  R²_hybrid={r2_hybrid_all:.4f}", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fast_per_session_test.png"), dpi=140)
plt.close()
print(f"✅ fast_per_session_test.png  (R²_hybrid={r2_hybrid_all:.4f})")

# ══════════════════════════════════════════════════════════════════
#  2. TEST — Residual หลัง fast branch รายไฟล์
#     ควรเล็กกว่า slow residual และสั่นรอบ 0
# ══════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.5))
axes = axes.flatten()

for i, lbl in enumerate(test_labels):
    m    = df_te["label"].values == lbl
    t    = df_te.loc[m, "t"].values
    # residual slow = A_clean - A_slow_hat
    res_slow = (df_te.loc[m, "A_clean"] - df_te.loc[m, "A_slow_hat"]).values
    # residual หลัง fast = A_clean - A_hybrid
    res_fast = df_te.loc[m, "residual_after_fast"].values

    ax = axes[i]
    ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)

    # slow residual (อ่อน)
    ax.plot(t, res_slow, lw=0.4, color="#F39C12", alpha=0.4, label="slow residual")
    roll_slow = pd.Series(res_slow).rolling(1000, center=True, min_periods=1).mean().values
    ax.plot(t, roll_slow, lw=1.0, color="#F39C12", alpha=0.7, ls="--")

    # fast residual (เข้ม)
    ax.plot(t, res_fast, lw=0.5, color="#9B59B6", alpha=0.6, label="after fast")
    roll_fast = pd.Series(res_fast).rolling(1000, center=True, min_periods=1).mean().values
    ax.plot(t, roll_fast, lw=1.5, color="#E74C3C", label="rolling mean (fast)")

    slow_std = float(np.nanstd(res_slow))
    fast_std = float(np.nanstd(res_fast))
    ax.set_title(f"{lbl}  std: slow={slow_std:.4f} → fast={fast_std:.4f} µm", fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Residual (µm)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

fig.suptitle("Test — Residual: slow vs after fast\n"
             "rolling mean ของ fast residual ควรแบนกว่า slow", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fast_residual_test.png"), dpi=140)
plt.close()
print(f"✅ fast_residual_test.png")

# ══════════════════════════════════════════════════════════════════
#  3. TRAIN — A_clean vs A_hybrid รายไฟล์
# ══════════════════════════════════════════════════════════════════
df_tr_only = df_tr[df_tr["split"] == "train"] if "split" in df_tr.columns else df_tr
train_labels = df_tr_only["label"].unique()
n = len(train_labels)
nrows = int(np.ceil(n / ncols))

fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.5))
axes = axes.flatten()

for i, lbl in enumerate(train_labels):
    m   = df_tr_only["label"].values == lbl
    t   = df_tr_only.loc[m, "t"].values
    ac  = df_tr_only.loc[m, "A_clean"].values
    ash = df_tr_only.loc[m, "A_slow_hat"].values
    ahy = df_tr_only.loc[m, "A_hybrid"].values
    r2h = r2(ac, ahy)

    ax = axes[i]
    ax.plot(t, ac,  lw=0.4, color="#3498DB", alpha=0.4, label="A_clean")
    ax.plot(t, ash, lw=0.8, color="#F39C12", alpha=0.5, ls="--", label="A_slow")
    ax.plot(t, ahy, lw=1.2, color="#2ECC71", label=f"A_hybrid R²={r2h:.3f}")
    ax.set_title(f"{lbl}", fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Amplitude (µm)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

r2_hybrid_tr = r2(df_tr_only["A_clean"].values, df_tr_only["A_hybrid"].values)
fig.suptitle(f"Train — A_clean vs A_hybrid  (overall R²={r2_hybrid_tr:.4f})", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fast_per_session_train.png"), dpi=140)
plt.close()
print(f"✅ fast_per_session_train.png  (R²={r2_hybrid_tr:.4f})")

# ══════════════════════════════════════════════════════════════════
#  4. TRAIN — Residual หลัง fast รายไฟล์
# ══════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.5))
axes = axes.flatten()

for i, lbl in enumerate(train_labels):
    m    = df_tr_only["label"].values == lbl
    t    = df_tr_only.loc[m, "t"].values
    res  = df_tr_only.loc[m, "residual_after_fast"].values

    ax = axes[i]
    ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax.plot(t, res, lw=0.4, color="#2ECC71", alpha=0.6)
    roll = pd.Series(res).rolling(1000, center=True, min_periods=1).mean().values
    ax.plot(t, roll, lw=1.5, color="#E74C3C", label="rolling mean")
    ax.set_title(f"{lbl}  mean={np.nanmean(res):.4f}  std={np.nanstd(res):.4f} µm", fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Residual (µm)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

fig.suptitle("Train — Residual หลัง fast branch", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fast_residual_train.png"), dpi=140)
plt.close()
print(f"✅ fast_residual_train.png")

# ══════════════════════════════════════════════════════════════════
#  5. Summary table — R² per session (slow vs hybrid)
# ══════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print(f"  {'Label':<25} {'Split':<8} {'R²_slow':>9} {'R²_hybrid':>10} {'Δ':>6}")
print("="*60)

for lbl in df_te["label"].unique():
    m   = df_te["label"].values == lbl
    r2s = r2(df_te.loc[m, "A_clean"].values, df_te.loc[m, "A_slow_hat"].values)
    r2h = r2(df_te.loc[m, "A_clean"].values, df_te.loc[m, "A_hybrid"].values)
    delta = r2h - r2s
    arrow = "↑" if delta > 0 else "↓"
    print(f"  {lbl:<25} {'test':<8} {r2s:>9.4f} {r2h:>10.4f} {arrow}{abs(delta):.4f}")

print("-"*60)
for lbl in train_labels:
    m   = df_tr_only["label"].values == lbl
    r2s = r2(df_tr_only.loc[m, "A_clean"].values, df_tr_only.loc[m, "A_slow_hat"].values)
    r2h = r2(df_tr_only.loc[m, "A_clean"].values, df_tr_only.loc[m, "A_hybrid"].values)
    delta = r2h - r2s
    arrow = "↑" if delta > 0 else "↓"
    print(f"  {lbl:<25} {'train':<8} {r2s:>9.4f} {r2h:>10.4f} {arrow}{abs(delta):.4f}")

print("="*60)
print(f"\n  overall test  R²_slow={r2_slow_all:.4f}  →  R²_hybrid={r2_hybrid_all:.4f}")
print(f"\n✅ Plots saved to: {OUT_DIR}")