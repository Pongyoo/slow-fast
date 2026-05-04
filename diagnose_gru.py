# ============================================================
# diagnose_gru.py
#
# วินิจฉัย 3 อย่างก่อนแก้โมเดล:
#
# TEST 1: q_ratio target มี variance จริงไหม?
#   → ถ้า std น้อยมาก R²≈0 เป็น numerical artifact ไม่ใช่โมเดลพัง
#
# TEST 2: Linear regression ทำได้ดีแค่ไหน?
#   → ถ้า LR ก็ R²≈0 → ปัญหาอยู่ที่ target definition
#   → ถ้า LR ทำได้ดี แต่ GRU ทำไม่ได้ → ปัญหาอยู่ที่ training
#
# TEST 3: GRU ใช้ temporal info จริงไหม?
#   → สับลำดับ time ใน window แล้วดูว่า output เปลี่ยนไหม
#   → ถ้าไม่เปลี่ยน = GRU ไม่ได้อ่าน sequence จริง
# ============================================================

import numpy as np
import pandas as pd
import glob, os, json
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

EXP5_ROOT = r"E:\raw_data\exp5(2026.3.27)"
EXP1_ROOT = r"E:\raw_data\exp1(2025.10.28)"
MODEL_PT  = r"E:\raw_data\exp5(2026.3.27)\phase1e_gru_qm_v3\gru_qm_v3.pt"

QM_REF = {"exp5": 40.974, "exp1": 34.634}
Q_MIN, Q_MAX, Q_SCALE = 0.70, 1.30, 0.30

FEAT_COLS = [
    "I_rms", "I_mu30", "cum_I2_norm", "cum_I_norm",
    "pzt_delta", "pzt_vs_room", "tool_delta", "dT_pzt_tool",
]

SESSION_CSVS = {
    "exp5_1.5V": (os.path.join(EXP5_ROOT, "1.5_fix18.0_processed_Qm", "phase1", "data", "merged_1k.csv"), "train"),
    "exp5_2.5V": (os.path.join(EXP5_ROOT, "2.5_fix17.3_processed_Qm", "phase1", "data", "merged_1k.csv"), "train"),
    "exp5_3.0V": (os.path.join(EXP5_ROOT, "3_fix17.0_processed_Qm",   "phase1", "data", "merged_1k.csv"), "train"),
    "exp1_2.5V": (os.path.join(EXP1_ROOT, "2.5nl-fix17.37_processed_Qm", "phase1", "data", "merged_1k.csv"), "test"),
}

WIN_SIZE = 1000
EPS = 1e-9

# ── Load model ─────────────────────────────────────────────────
class QmGRU(nn.Module):
    def __init__(self, n_feat, hidden=64, n_layers=2, dropout=0.25):
        super().__init__()
        self.gru = nn.GRU(n_feat, hidden, n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        out, _ = self.gru(x)
        raw = self.head(out[:, -1, :]).squeeze(-1)
        return 1.0 + Q_SCALE * torch.tanh(raw)

ckpt = torch.load(MODEL_PT, map_location="cpu")
mu   = np.array(ckpt["feat_mu"],  dtype=np.float32)
std  = np.array(ckpt["feat_std"], dtype=np.float32)
model = QmGRU(len(FEAT_COLS))
model.load_state_dict(ckpt["model_state"])
model.eval()

print("=" * 65)
print("DIAGNOSTIC REPORT — GRU-Qm v3")
print("=" * 65)

for label, (csv_path, split) in SESSION_CSVS.items():
    exp_key = "exp1" if label.startswith("exp1") else "exp5"
    Qm_ref  = QM_REF[exp_key]
    df      = pd.read_csv(csv_path)

    # build X
    feat = {}
    I_rms = df["I_rms"].values.astype(np.float64)
    feat["I_rms"]       = I_rms
    feat["I_mu30"]      = df["I_mu30"].values if "I_mu30" in df.columns else \
                          pd.Series(I_rms).rolling(30000, min_periods=1).mean().to_numpy()
    feat["cum_I2_norm"] = df["cum_I2_norm"].values if "cum_I2_norm" in df.columns else \
                          (lambda c: c/(c[-1]+EPS))(np.cumsum(I_rms**2)/1000)
    feat["cum_I_norm"]  = df["cum_I_norm"].values if "cum_I_norm" in df.columns else \
                          (lambda c: c/(c[-1]+EPS))(np.cumsum(I_rms)/1000)
    PZT  = df["PZT"].values.astype(np.float64)
    Tool = df["Tool_temp"].values.astype(np.float64)
    feat["pzt_delta"]   = df["pzt_delta"].values if "pzt_delta" in df.columns else PZT - PZT[0]
    feat["pzt_vs_room"] = df["pzt_vs_room"].values if "pzt_vs_room" in df.columns else PZT - PZT[0]
    feat["tool_delta"]  = df["tool_delta"].values if "tool_delta" in df.columns else Tool - Tool[0]
    feat["dT_pzt_tool"] = df["dT_pzt_tool"].values if "dT_pzt_tool" in df.columns else PZT - Tool

    X_raw = np.column_stack([feat[c] for c in FEAT_COLS]).astype(np.float32)
    X_norm = (X_raw - mu) / std

    q = np.clip(df["Qm_slow"].values / Qm_ref, Q_MIN, Q_MAX).astype(np.float32)
    N = len(q)

    print(f"\n{'─'*65}")
    print(f"  {label}  [{split}]  N={N:,}")
    print(f"{'─'*65}")

    # ── TEST 1: q_ratio variance ─────────────────────────────────
    q_std   = q.std()
    q_range = q.max() - q.min()
    # baseline R² if always predict mean
    r2_mean = 1.0 - np.sum((q - q.mean())**2) / (np.sum((q - q.mean())**2) + EPS)
    print(f"\n  TEST 1: Target variance")
    print(f"    q_std   = {q_std:.6f}")
    print(f"    q_range = {q_range:.6f}  ({q.min():.4f} → {q.max():.4f})")
    print(f"    → {'⚠️ VERY SMALL — R²≈0 is trivial' if q_std < 0.005 else '✅ Has variance'}")

    # ── TEST 2: Linear regression (pointwise, no temporal) ───────
    # use last-step of each window as feature (mean of window)
    step = 50
    idx  = list(range(WIN_SIZE - 1, N, step))
    X_pt = np.array([X_norm[i] for i in idx])   # (M, n_feat)
    q_pt = np.array([q[i]      for i in idx])   # (M,)

    # split 70/30
    cut = int(len(idx) * 0.7)
    lr  = Ridge(alpha=1.0)
    lr.fit(X_pt[:cut], q_pt[:cut])
    q_lr_pred = lr.predict(X_pt[cut:])
    r2_lr = r2_score(q_pt[cut:], q_lr_pred)
    print(f"\n  TEST 2: Ridge regression (pointwise features → q)")
    print(f"    R² (30% holdout) = {r2_lr:.4f}")
    print(f"    → {'✅ Features have linear signal' if r2_lr > 0.3 else '⚠️ Low signal — check target'}")

    # ── TEST 3: GRU temporal sensitivity ─────────────────────────
    # pick 20 random windows, compare output for:
    # (a) original order  (b) time-reversed  (c) shuffled
    rng   = np.random.default_rng(42)
    n_win = 20
    win_starts = rng.choice(N - WIN_SIZE, size=n_win, replace=False)

    orig_preds, rev_preds, shuf_preds = [], [], []
    with torch.no_grad():
        for ws in win_starts:
            window = X_norm[ws: ws + WIN_SIZE]          # (W, F)
            w_rev  = window[::-1].copy()                # reversed
            w_shuf = window[rng.permutation(WIN_SIZE)]  # shuffled

            p_orig = model(torch.tensor(window[None]).float()).item()
            p_rev  = model(torch.tensor(w_rev[None]).float()).item()
            p_shuf = model(torch.tensor(w_shuf[None]).float()).item()

            orig_preds.append(p_orig)
            rev_preds.append(p_rev)
            shuf_preds.append(p_shuf)

    orig_preds  = np.array(orig_preds)
    rev_preds   = np.array(rev_preds)
    shuf_preds  = np.array(shuf_preds)

    diff_rev  = np.abs(orig_preds - rev_preds).mean()
    diff_shuf = np.abs(orig_preds - shuf_preds).mean()
    orig_std  = orig_preds.std()

    print(f"\n  TEST 3: GRU temporal sensitivity (20 random windows)")
    print(f"    orig output std        = {orig_std:.6f}")
    print(f"    |orig − reversed| mean = {diff_rev:.6f}")
    print(f"    |orig − shuffled| mean = {diff_shuf:.6f}")

    if orig_std < 0.001:
        print(f"    → 🔴 GRU outputs nearly constant — not using temporal info")
    elif diff_rev < orig_std * 0.1 and diff_shuf < orig_std * 0.1:
        print(f"    → 🟡 GRU insensitive to order — behaving like MLP on last step")
    elif diff_rev > orig_std * 0.3:
        print(f"    → ✅ GRU uses temporal direction (order matters)")
    else:
        print(f"    → 🟡 GRU uses some temporal info but weak")

    # ── Summary ──────────────────────────────────────────────────
    print(f"\n  SUMMARY for {label}:")
    issues = []
    if q_std < 0.005:
        issues.append("target variance too small")
    if r2_lr < 0.3:
        issues.append("features have low linear signal → check target")
    if orig_std < 0.001:
        issues.append("GRU outputs constant → training collapsed")
    if not issues:
        print(f"    ✅ No structural issues found")
    else:
        for iss in issues:
            print(f"    ❌ {iss}")

print(f"\n{'='*65}")
print("Done. แจ้งผลมาเพื่อ diagnose ต่อ")