"""
plot_slow_results.py
────────────────────
Plot phase2 slow branch results จาก predictions CSV ที่มีอยู่แล้ว
ไม่ต้องรัน training ใหม่

Output:
  slow_per_session_test.png   — A_clean vs A_slow_hat รายไฟล์ test
  slow_residual_test.png      — residual_fast ของ test (ควรสั่นรอบ 0)
  slow_per_session_train.png  — A_clean vs A_slow_hat รายไฟล์ train (sample)
  slow_residual_train.png     — residual_fast ของ train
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
#TRAIN_CSV = r"E:\processed_baseline\phase2_slow_chrono\predictions_slow_train.csv"
#TEST_CSV  = r"E:\processed_baseline\phase2_slow_chrono\predictions_slow_test.csv"
#OUT_DIR   = r"E:\processed_baseline\phase2_slow_chrono\plots"

# เปลี่ยนเป็น path ของ phase2_slow_2V
TRAIN_CSV = r"E:\processed_baseline\phase2_slow_2V\predictions_slow_train.csv"
TEST_CSV  = r"E:\processed_baseline\phase2_slow_2V\predictions_slow_test.csv"
OUT_DIR   = r"E:\processed_baseline\phase2_slow_2V\plots"

os.makedirs(OUT_DIR, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────
df_tr = pd.read_csv(TRAIN_CSV)
df_te = pd.read_csv(TEST_CSV)

# R² helper
EPS = 1e-9
def r2(yt, yp):
    mask = ~(np.isnan(yt) | np.isnan(yp))
    yt, yp = yt[mask], yp[mask]
    return float(1 - np.sum((yt - yp)**2) / (np.sum((yt - yt.mean())**2) + EPS))

# ══════════════════════════════════════════════════════════════════
#  1. TEST — A_clean vs A_slow_hat รายไฟล์ (subplot grid)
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
    r2v = r2(ac, ash)

    ax = axes[i]
    ax.plot(t, ac,  lw=0.6, color="#3498DB", alpha=0.6, label="A_clean (target)")
    ax.plot(t, ash, lw=1.4, color="#E74C3C", label="A_slow_hat (pred)")
    ax.set_title(f"{lbl}  R²={r2v:.4f}", fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Amplitude (µm)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)

# ซ่อน axes ที่เหลือ
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

r2_all_te = r2(df_te["A_clean"].values, df_te["A_slow_hat"].values)
fig.suptitle(f"Test — A_clean vs A_slow_hat  (overall R²={r2_all_te:.4f})", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "slow_per_session_test.png"), dpi=140)
plt.close()
print(f"✅ slow_per_session_test.png  (R²={r2_all_te:.4f})")

# ══════════════════════════════════════════════════════════════════
#  2. TEST — Residual (residual_fast) รายไฟล์
#     ควรสั่นรอบ 0 ถ้า slow branch เก็บ slow trend ได้หมด
# ══════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.5))
axes = axes.flatten()

for i, lbl in enumerate(test_labels):
    m   = df_te["label"].values == lbl
    t   = df_te.loc[m, "t"].values
    res = df_te.loc[m, "residual_fast"].values   # A_clean - A_slow_hat

    ax = axes[i]
    ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax.plot(t, res, lw=0.6, color="#9B59B6", alpha=0.8)

    # rolling mean เพื่อดู trend ที่เหลือ
    res_s = pd.Series(res)
    roll  = res_s.rolling(1000, center=True, min_periods=1).mean().values
    ax.plot(t, roll, lw=1.5, color="#E74C3C", label="rolling mean (1000pt)")

    residual_bias = float(np.nanmean(res))
    residual_std  = float(np.nanstd(res))
    ax.set_title(f"{lbl}  mean={residual_bias:.4f}  std={residual_std:.4f} µm", fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Residual (µm)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

fig.suptitle("Test — Residual (A_clean − A_slow_hat)\n"
             "ควรสั่นรอบ 0 และ rolling mean ควรแบน = slow branch เก็บ trend ได้หมด\n"
             "ถ้า rolling mean ยังมี slope = slow branch ยังพลาด trend บางส่วน", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "slow_residual_test.png"), dpi=140)
plt.close()
print(f"✅ slow_residual_test.png")

# ══════════════════════════════════════════════════════════════════
#  3. TRAIN — A_clean vs A_slow_hat รายไฟล์ (train split เท่านั้น)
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
    r2v = r2(ac, ash)

    ax = axes[i]
    ax.plot(t, ac,  lw=0.5, color="#3498DB", alpha=0.5, label="A_clean")
    ax.plot(t, ash, lw=1.2, color="#2ECC71", label="A_slow_hat")
    ax.set_title(f"{lbl}  R²={r2v:.4f}", fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Amplitude (µm)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

r2_all_tr = r2(df_tr_only["A_clean"].values, df_tr_only["A_slow_hat"].values)
fig.suptitle(f"Train — A_clean vs A_slow_hat  (overall R²={r2_all_tr:.4f})", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "slow_per_session_train.png"), dpi=140)
plt.close()
print(f"✅ slow_per_session_train.png  (R²={r2_all_tr:.4f})")

# ══════════════════════════════════════════════════════════════════
#  4. TRAIN — Residual รายไฟล์
# ══════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.5))
axes = axes.flatten()

for i, lbl in enumerate(train_labels):
    m   = df_tr_only["label"].values == lbl
    t   = df_tr_only.loc[m, "t"].values
    res = df_tr_only.loc[m, "residual_fast"].values

    ax = axes[i]
    ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax.plot(t, res, lw=0.5, color="#27AE60", alpha=0.7)

    res_s = pd.Series(res)
    roll  = res_s.rolling(1000, center=True, min_periods=1).mean().values
    ax.plot(t, roll, lw=1.5, color="#E74C3C", label="rolling mean")

    ax.set_title(f"{lbl}  mean={np.nanmean(res):.4f}  std={np.nanstd(res):.4f} µm", fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Residual (µm)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

fig.suptitle("Train — Residual (A_clean − A_slow_hat)", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "slow_residual_train.png"), dpi=140)
plt.close()
print(f"✅ slow_residual_train.png")

# ══════════════════════════════════════════════════════════════════
#  5. Summary table — R² per session
# ══════════════════════════════════════════════════════════════════
print("\n" + "="*55)
print(f"  {'Label':<25} {'Split':<8} {'R²_amp':>8}  {'res_std':>8}")
print("="*55)

for lbl in df_te["label"].unique():
    m   = df_te["label"].values == lbl
    r2v = r2(df_te.loc[m, "A_clean"].values, df_te.loc[m, "A_slow_hat"].values)
    rs  = float(np.nanstd(df_te.loc[m, "residual_fast"].values))
    print(f"  {lbl:<25} {'test':<8} {r2v:>8.4f}  {rs:>8.5f}")

print("-"*55)
for lbl in train_labels:
    m   = df_tr_only["label"].values == lbl
    r2v = r2(df_tr_only.loc[m, "A_clean"].values, df_tr_only.loc[m, "A_slow_hat"].values)
    rs  = float(np.nanstd(df_tr_only.loc[m, "residual_fast"].values))
    print(f"  {lbl:<25} {'train':<8} {r2v:>8.4f}  {rs:>8.5f}")

print("="*55)
print(f"\n✅ Plots saved to: {OUT_DIR}")