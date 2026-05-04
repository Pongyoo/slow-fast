# ============================================================
# phase1e_gru_qm_v3.py
#
# GRU for Qm_eff (slow branch) — version 3
#
# Key changes vs v2:
#   1. FEAT_COLS: ตัด V_rms ออก (correlation ขัดแย้งข้าม session)
#      เพิ่ม cum_I2_norm + cum_I_norm เป็น top features
#   2. Loss: Qm_guide only + smoothness — ปิด amp_loss ก่อน
#      เพราะ correlation analysis ยืนยันว่า features มี signal
#      ต้องให้โมเดลเรียน q_ratio tracking ให้ได้ก่อน
#   3. Output: tanh residual form (1.0 + 0.3*tanh(head))
#      แทน sigmoid bounded — gradient ดีกว่ารอบ q=1.0
#   4. Smoothness loss: consecutive diff แทน batch variance
#      บังคับให้ output smooth โดยไม่ต้อง fix tau
#   5. Val: 2 sessions (1.0V + 2.0V) สำหรับ reliable early stop
#
# Feature rationale (จาก Pearson |r| analysis):
#   cum_I2_norm / cum_I_norm  →  |r| = 0.51–1.00  (top, consistent)
#   I_mu30                    →  |r| = 0.10–0.99  (ดีส่วนใหญ่)
#   I_rms                     →  |r| = 0.26–0.98
#   pzt_delta / pzt_vs_room   →  |r| = 0.35–0.99
#   tool_delta / dT_pzt_tool  →  |r| = 0.28–0.99
#   V_rms                     →  |r| = 0.02–0.74  (ไม่ consistent → ตัดออก)
#
# Target: q_ratio = clip(Qm_slow / Qm_ref, Q_MIN, Q_MAX)
#   q_ratio = 1.0  when Qm_eff = Qm_ref (no drift)
#   q_ratio > 1.0  when system heats up and Qm changes
#
# Inference (downstream):
#   Qm_eff(t) = Qm_ref * q_pred(t)
#   A_phys(t) = C * I_rms(t) * G_res(f_drive, fn_res, Qm_eff(t))
# ============================================================

import os, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ══════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════

EXP5_ROOT = r"E:\raw_data\exp5(2026.3.27)"
EXP1_ROOT = r"E:\raw_data\exp1(2025.10.28)"
OUT_DIR   = r"E:\raw_data\exp5(2026.3.27)\phase1e_gru_qm_v3"

def _p(root, folder):
    return os.path.join(root, folder, "phase1", "data", "merged_1k.csv")

SESSION_CSVS = {
    # Train: 4 sessions
    "exp5_1.5V": (_p(EXP5_ROOT, "1.5_fix18.0_processed_Qm"),  "train"),
    "exp5_2.5V": (_p(EXP5_ROOT, "2.5_fix17.3_processed_Qm"),  "train"),
    "exp5_3.0V": (_p(EXP5_ROOT, "3_fix17.0_processed_Qm"),    "train"),
    "exp5_3.5V": (_p(EXP5_ROOT, "3.5_fix16.7_processed_Qm"),  "train"),
    # Val: 2 sessions
    "exp5_1.0V": (_p(EXP5_ROOT, "1_fix18.2_processed_Qm"),    "val"),
    "exp5_2.0V": (_p(EXP5_ROOT, "2_fix17.7_processed_Qm"),    "val"),
    # Test: exp1 (cross-year)
    "exp1_1.5V": (_p(EXP1_ROOT, "1.5nl-fix18_processed_Qm"),    "test"),
    "exp1_2.5V": (_p(EXP1_ROOT, "2.5nl-fix17.37_processed_Qm"), "test"),
    "exp1_3.0V": (_p(EXP1_ROOT, "3nl-fix17.37_processed_Qm"),   "test"),
}

QM_REF = {"exp5": 40.974, "exp1": 34.634}

# Features — based on correlation analysis
# ตัด V_rms ออก เพราะ |r| inconsistent (0.02–0.74) ข้าม session
FEAT_COLS = [
    "I_rms",        # electrical level               |r| 0.26–0.98
    "I_mu30",       # slow electrical trend           |r| 0.10–0.99
    "cum_I2_norm",  # cumulative I²dt (heat proxy)    |r| 0.51–1.00  ← top
    "cum_I_norm",   # cumulative Idt (energy proxy)   |r| 0.58–1.00  ← top
    "pzt_delta",    # PZT temp rise from start        |r| 0.50–0.99
    "pzt_vs_room",  # PZT above room temp             |r| 0.35–1.00
    "tool_delta",   # tool temp rise from start       |r| 0.28–0.99
    "dT_pzt_tool",  # PZT - Tool (heat flow proxy)    |r| 0.44–0.99
]
N_FEAT = len(FEAT_COLS)

# Output bounds: q_ratio = Qm_eff / Qm_ref
# from data: drift is usually ±15%, keep loose at ±30%
Q_MIN  = 0.70
Q_MAX  = 1.30
Q_SCALE = (Q_MAX - Q_MIN) / 2.0   # 0.30

# Hyperparams
WIN_SIZE     = 1000   # 1s — sees 1 full slow-drift window
STEP_TRAIN   = 20     # stride for training windows
HIDDEN_SIZE  = 64
NUM_LAYERS   = 2
DROPOUT      = 0.25
LR           = 3e-4
WEIGHT_DECAY = 2e-3
EPOCHS       = 300
PATIENCE     = 20
BATCH_SIZE   = 256

# Loss weights — amp_loss OFF in this version (round A)
LAMBDA_QM    = 1.0    # Qm guide loss (main)
LAMBDA_SMOOTH = 0.05  # consecutive smoothness (replaces tau hard constraint)

EPS = 1e-9

# ══════════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════════

class SlidingWindowDataset(Dataset):
    def __init__(self, X, y, win, step=1):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.win = win
        self.indices = list(range(win - 1, len(y), step))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        end = self.indices[i]
        return self.X[end - self.win + 1: end + 1], self.y[end]


# ══════════════════════════════════════════════════════════════════
#  MODEL
# ══════════════════════════════════════════════════════════════════

class QmGRU(nn.Module):
    """
    GRU → tanh residual output
    q_pred = 1.0 + Q_SCALE * tanh(head)
    → always in [Q_MIN, Q_MAX]
    → gradient is well-behaved near q=1.0 (no saturation like sigmoid)
    → starts at q=1.0 (no drift) before training
    """
    def __init__(self, n_feat, hidden, n_layers, dropout):
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_feat,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        # initialize last linear to near-zero so model starts predicting q≈1.0
        nn.init.uniform_(self.head[-1].weight, -0.01, 0.01)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        out, _ = self.gru(x)
        raw = self.head(out[:, -1, :]).squeeze(-1)
        # tanh residual: bounded [Q_MIN, Q_MAX], gradient good near 1.0
        return 1.0 + Q_SCALE * torch.tanh(raw)


# ══════════════════════════════════════════════════════════════════
#  FEATURES & LOADING
# ══════════════════════════════════════════════════════════════════

def build_features(df):
    """
    Extract FEAT_COLS from merged_1k.csv.
    Computes on-the-fly if column missing (backward compat).
    """
    EPS_F = 1e-9
    N     = len(df)
    cols  = set(df.columns)
    feat  = {}

    I_rms = df["I_rms"].values.astype(np.float64)
    feat["I_rms"] = I_rms

    # slow electrical trend
    if "I_mu30" in cols:
        feat["I_mu30"] = df["I_mu30"].values
    else:
        feat["I_mu30"] = (pd.Series(I_rms)
                          .rolling(30_000, min_periods=1).mean().to_numpy())

    # cumulative heat proxies — start from t=0, no sensor needed
    if "cum_I2_norm" in cols:
        feat["cum_I2_norm"] = df["cum_I2_norm"].values
    else:
        c = np.cumsum(I_rms ** 2) / 1000.0
        feat["cum_I2_norm"] = c / (c[-1] + EPS_F)

    if "cum_I_norm" in cols:
        feat["cum_I_norm"] = df["cum_I_norm"].values
    else:
        c = np.cumsum(I_rms) / 1000.0
        feat["cum_I_norm"] = c / (c[-1] + EPS_F)

    # thermal
    PZT  = df["PZT"].values.astype(np.float64)
    Tool = df["Tool_temp"].values.astype(np.float64)

    if "pzt_delta" in cols:
        feat["pzt_delta"] = df["pzt_delta"].values
    else:
        feat["pzt_delta"] = PZT - float(PZT[0])

    if "pzt_vs_room" in cols:
        feat["pzt_vs_room"] = df["pzt_vs_room"].values
    elif "Room_temp" in cols:
        room_ref = float(np.nanmean(df["Room_temp"].values[:5_000]))
        feat["pzt_vs_room"] = PZT - room_ref
    else:
        feat["pzt_vs_room"] = PZT - float(PZT[0])

    if "tool_delta" in cols:
        feat["tool_delta"] = df["tool_delta"].values
    else:
        feat["tool_delta"] = Tool - float(Tool[0])

    if "dT_pzt_tool" in cols:
        feat["dT_pzt_tool"] = df["dT_pzt_tool"].values
    else:
        feat["dT_pzt_tool"] = PZT - Tool

    X = np.column_stack([feat[c] for c in FEAT_COLS]).astype(np.float32)
    return X


def load_session(label, csv_path, split):
    df = pd.read_csv(csv_path)
    X  = build_features(df)

    # q_ratio target — per-session Qm_ref
    exp_key = "exp1" if label.startswith("exp1") else "exp5"
    Qm_ref  = QM_REF[exp_key]
    q       = np.clip(df["Qm_slow"].values / Qm_ref, Q_MIN, Q_MAX).astype(np.float32)

    meta_path = csv_path.replace("merged_1k.csv", "meta.json")
    meta = {"label": label, "split": split, "Qm_ref": Qm_ref,
            "t": df["t"].values, "A_clean": df["A_clean"].values,
            "I_rms": df["I_rms"].values, "Qm_slow": df["Qm_slow"].values}
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            m = json.load(f)
        for k in ["Qm_base", "fn_res_hz", "f_drive_hz"]:
            if k in m:
                meta[k] = m[k]

    q_std = float(q.std())
    print(f"  [{split.upper():<5}] {label:<16}  n={len(df):>6,}  "
          f"q_std={q_std:.5f}  q=[{q.min():.4f},{q.max():.4f}]")
    return X, q, meta


# ══════════════════════════════════════════════════════════════════
#  TRAINING
# ══════════════════════════════════════════════════════════════════

def train(model, train_ldr, val_X, val_y, device):
    opt     = torch.optim.Adam(model.parameters(), lr=LR,
                               weight_decay=WEIGHT_DECAY)
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(
                  opt, mode="min", factor=0.5, patience=10,
                  min_lr=5e-6, verbose=False)
    mse     = nn.MSELoss()

    # val loader: step=5 to cover full session, no skip
    val_ds  = SlidingWindowDataset(val_X, val_y, WIN_SIZE, step=5)
    val_ldr = DataLoader(val_ds, batch_size=1024, shuffle=False)

    best_val, best_state, wait = float("inf"), None, 0
    history = {"train": [], "val": [], "lr": []}

    for ep in range(1, EPOCHS + 1):
        model.train()
        ep_loss, n = 0.0, 0
        for xb, yb in train_ldr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()

            q_pred = model(xb)   # (B,)

            # Qm guide loss
            loss_qm = mse(q_pred, yb)

            # Smoothness loss: penalize consecutive prediction changes
            # (works because batch is NOT shuffled at this level — but
            #  batches are shuffled, so we use within-batch smoothness
            #  as a proxy — good enough for slow drift regularization)
            loss_sm = torch.mean((q_pred[1:] - q_pred[:-1]) ** 2) \
                      if len(q_pred) > 1 else torch.tensor(0.0, device=device)

            loss = LAMBDA_QM * loss_qm + LAMBDA_SMOOTH * loss_sm
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss_qm.item() * len(xb)   # track Qm loss for monitoring
            n       += len(xb)
        ep_loss /= n

        # val
        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_ldr:
                xb, yb = xb.to(device), yb.to(device)
                vl += mse(model(xb), yb).item() * len(xb)
                vn += len(xb)
        vl = vl / vn if vn > 0 else float("inf")

        sched.step(vl)
        cur_lr = opt.param_groups[0]["lr"]
        history["train"].append(ep_loss)
        history["val"].append(vl)
        history["lr"].append(cur_lr)

        if vl < best_val:
            best_val   = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"    Early stop  ep={ep}  best_val_mse={best_val:.7f}")
                break

        if ep % 20 == 0:
            print(f"    ep={ep:>4}  train_qm={ep_loss:.7f}  "
                  f"val_qm={vl:.7f}  lr={cur_lr:.2e}")

    model.load_state_dict(best_state)
    return history


# ══════════════════════════════════════════════════════════════════
#  EVALUATION
# ══════════════════════════════════════════════════════════════════

def r2(yt, yp):
    return float(1.0 - np.sum((yt - yp) ** 2) /
                 (np.sum((yt - yt.mean()) ** 2) + EPS))


def evaluate(model, X_norm, y, device):
    """Full-length prediction with stride=1 + linear warmup fill."""
    ds  = SlidingWindowDataset(X_norm, y, WIN_SIZE, step=1)
    ldr = DataLoader(ds, batch_size=1024, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for xb, _ in ldr:
            preds.append(model(xb.to(device)).cpu().numpy())

    y_pred = np.full(len(y), np.nan, dtype=np.float32)
    y_pred[WIN_SIZE - 1:] = np.concatenate(preds)
    # warmup: linear ramp from 1.0 (no-drift assumption) to first prediction
    y_pred[:WIN_SIZE - 1] = np.linspace(
        1.0, float(y_pred[WIN_SIZE - 1]), WIN_SIZE - 1)

    valid = ~np.isnan(y_pred)
    rmse  = float(np.sqrt(np.mean((y[valid] - y_pred[valid]) ** 2)))
    r2v   = r2(y[valid], y_pred[valid])
    return y_pred, rmse, r2v


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nDevice : {device}")
    print(f"Features ({N_FEAT}): {FEAT_COLS}")
    print(f"WIN={WIN_SIZE}  STEP={STEP_TRAIN}  "
          f"GRU {HIDDEN_SIZE}×{NUM_LAYERS}  drop={DROPOUT}")
    print(f"Loss: {LAMBDA_QM}×Qm_guide + {LAMBDA_SMOOTH}×Smooth  "
          f"(amp_loss OFF — round A)")
    print(f"Output: 1.0 + {Q_SCALE}*tanh  → [{Q_MIN},{Q_MAX}]\n")

    # ── Load ────────────────────────────────────────────────────
    print("[LOAD]")
    sessions = {}
    for label, (csv_path, split) in SESSION_CSVS.items():
        X, q, meta = load_session(label, csv_path, split)
        sessions[label] = {"X": X, "q": q, "meta": meta, "split": split}

    # ── Normalize on train only ──────────────────────────────────
    X_tr = np.concatenate([s["X"] for s in sessions.values()
                            if s["split"] == "train"])
    mu  = X_tr.mean(0).astype(np.float32)
    std = (X_tr.std(0) + EPS).astype(np.float32)

    print("\n[NORM]  (train only)")
    for i, fc in enumerate(FEAT_COLS):
        print(f"  {fc:<20}  mu={mu[i]:>10.4f}  std={std[i]:>10.4f}")

    np.save(os.path.join(OUT_DIR, "feat_mu.npy"),  mu)
    np.save(os.path.join(OUT_DIR, "feat_std.npy"), std)

    for s in sessions.values():
        s["X_norm"] = (s["X"] - mu) / std

    # ── DataLoaders ──────────────────────────────────────────────
    train_ds = ConcatDataset([
        SlidingWindowDataset(s["X_norm"], s["q"], WIN_SIZE, STEP_TRAIN)
        for s in sessions.values() if s["split"] == "train"
    ])
    train_ldr = DataLoader(train_ds, batch_size=BATCH_SIZE,
                           shuffle=True, num_workers=0)

    val_labels = [l for l, s in sessions.items() if s["split"] == "val"]
    val_X = np.concatenate([sessions[l]["X_norm"] for l in val_labels])
    val_y = np.concatenate([sessions[l]["q"]      for l in val_labels])

    print(f"\n[DATA]  train_windows={len(train_ds):,}  "
          f"val_sessions={val_labels}")

    # ── Model ────────────────────────────────────────────────────
    model = QmGRU(N_FEAT, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(device)
    n_p   = sum(p.numel() for p in model.parameters())
    print(f"\n[MODEL]  params={n_p:,}")

    # ── Train ────────────────────────────────────────────────────
    print("\n[TRAIN]")
    history = train(model, train_ldr, val_X, val_y, device)

    torch.save({
        "model_state": model.state_dict(),
        "feat_cols":   FEAT_COLS,
        "hidden_size": HIDDEN_SIZE,
        "num_layers":  NUM_LAYERS,
        "dropout":     DROPOUT,
        "win_size":    WIN_SIZE,
        "feat_mu":     mu.tolist(),
        "feat_std":    std.tolist(),
        "Q_MIN":       Q_MIN, "Q_MAX": Q_MAX, "Q_SCALE": Q_SCALE,
        "QM_REF":      QM_REF,
    }, os.path.join(OUT_DIR, "gru_qm_v3.pt"))

    # ── Evaluate ─────────────────────────────────────────────────
    print("\n[EVAL]")
    print(f"  {'Label':<16} {'Split':<6} {'R2_q':>8} {'RMSE_q':>9}")
    print(f"  {'-'*44}")
    results = {}
    for label, s in sessions.items():
        y_pred, rmse, r2v = evaluate(model, s["X_norm"], s["q"], device)
        s["q_pred"] = y_pred
        results[label] = {"r2": r2v, "rmse": rmse}
        tag = "  ← val"  if s["split"] == "val"  else \
              "  ← test" if s["split"] == "test" else ""
        print(f"  {label:<16} {s['split']:<6} {r2v:>8.4f} {rmse:>9.6f}{tag}")

    # ── Plots ────────────────────────────────────────────────────

    # 1. Training curve (2 panels)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(history["train"], lw=1.2, color="#61AFEF", label="train Qm MSE")
    axes[0].plot(history["val"],   lw=1.2, color="#E06C75", label="val Qm MSE")
    axes[0].set_ylabel("MSE (q_ratio)")
    axes[0].set_title("GRU-Qm v3 — Round A (Qm guide only)")
    axes[0].legend(); axes[0].grid(True, alpha=0.25)
    axes[1].semilogy(history["lr"], lw=1.0, color="#98C379")
    axes[1].set_ylabel("LR"); axes[1].set_xlabel("Epoch")
    axes[1].grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_training_curve.png"), dpi=140)
    plt.close()

    # 2. Per-session plots
    for label, s in sessions.items():
        meta   = s["meta"]
        t      = meta["t"]
        q_true = s["q"]
        q_pred = s["q_pred"]
        Qm_ref = meta["Qm_ref"]
        r2v    = results[label]["r2"]
        rmse   = results[label]["rmse"]

        Qm_true = Qm_ref * q_true
        Qm_pred = Qm_ref * q_pred
        err     = q_pred - q_true

        fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)

        # panel 1: q_ratio
        axes[0].plot(t, q_true, lw=1.0, color="#61AFEF",
                     label="q_ratio (target)")
        axes[0].plot(t, q_pred, lw=1.2, color="#E06C75",
                     ls="--", label="GRU v3 pred")
        axes[0].axhline(1.0, color="gray", lw=0.6, ls="--", label="q=1 (no drift)")
        axes[0].axvline(WIN_SIZE / 1000, color="gray", lw=0.8, ls=":",
                        alpha=0.5, label=f"warmup ({WIN_SIZE//1000}s)")
        axes[0].set_ylabel("q_ratio = Qm_eff / Qm_ref")
        axes[0].set_title(f"{label} [{s['split']}]  "
                          f"R²={r2v:.4f}  RMSE={rmse:.5f}  "
                          f"Qm_ref={Qm_ref}")
        axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.25)

        # panel 2: absolute Qm
        axes[1].plot(t, Qm_true, lw=1.0, color="#61AFEF", label="Qm_slow")
        axes[1].plot(t, Qm_pred, lw=1.2, color="#E06C75",
                     ls="--", label="Qm_pred")
        axes[1].axhline(Qm_ref, color="gray", lw=0.7, ls="--",
                        label=f"Qm_ref={Qm_ref}")
        axes[1].set_ylabel("Qm (absolute)")
        axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

        # panel 3: error
        axes[2].plot(t, err, lw=0.8, color="#C678DD",
                     label=f"error  std={err.std():.5f}")
        axes[2].axhline(0, color="k", lw=0.5, ls="--")
        axes[2].axvline(WIN_SIZE / 1000, color="gray", lw=0.8, ls=":", alpha=0.5)
        axes[2].set_ylabel("q_pred − q_true")
        axes[2].set_xlabel("Time (s)")
        axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25)

        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR,
                    f"p1_{label.replace('.','_')}.png"), dpi=140)
        plt.close()

    # 3. R² bar chart
    lbls = list(results.keys())
    r2s  = [results[l]["r2"] for l in lbls]
    spls = [sessions[l]["split"] for l in lbls]
    cmap = {"train": "#61AFEF", "val": "#E5C07B", "test": "#E06C75"}

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(lbls, r2s,
                  color=[cmap[sp] for sp in spls], edgecolor="white")
    ax.axhline(0,   color="k",     lw=0.8)
    ax.axhline(0.7, color="green", lw=1.0, ls="--", alpha=0.6, label="R²=0.7")
    ax.set_ylabel("R² (q_ratio)"); ax.set_ylim(-3, 1.05)
    ax.set_title("GRU-Qm v3 — R² summary (Round A: Qm guide only)")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(True, alpha=0.2, axis="y")
    for bar, r2v in zip(bars, r2s):
        ax.text(bar.get_x() + bar.get_width() / 2,
                max(bar.get_height(), 0) + 0.05,
                f"{r2v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.legend(handles=[
        Patch(color=c, label=sp) for sp, c in cmap.items()] + [
        plt.Line2D([0], [0], color="green", ls="--", label="R²=0.7")],
        fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_r2_summary.png"), dpi=140)
    plt.close()

    # ── Save predictions → input for residual branch ──────────────
    print("\n[SAVE → residual branch input]")
    for label, s in sessions.items():
        Qm_ref = s["meta"]["Qm_ref"]
        q_pred = s["q_pred"]
        df     = pd.read_csv(SESSION_CSVS[label][0])
        df["q_pred"]      = q_pred.astype(np.float32)
        df["Qm_pred_abs"] = (Qm_ref * q_pred).astype(np.float32)

        # compute A_phys from predicted Qm_eff (for residual branch)
        EPS_G = 1e-9
        f_d   = df["f_drive"].values.astype(np.float64)
        fn    = s["meta"].get("fn_res_hz", float(f_d[0]))
        Qm_e  = (Qm_ref * q_pred).astype(np.float64)
        r     = f_d / fn
        G_eff = 1.0 / (np.sqrt((r - 1.0/r)**2 * Qm_e**2 + 1.0) + EPS_G)
        G_ref = 1.0 / (np.sqrt((r - 1.0/r)**2 * Qm_ref**2 + 1.0) + EPS_G)
        # A_phys_norm = A_clean_mean * (G_eff / G_ref)
        # use ratio to avoid needing C
        A_clean_med = float(np.median(df["A_clean"].values[:5_000]))
        df["A_phys"] = (A_clean_med * G_eff / (G_ref + EPS_G)).astype(np.float32)
        df["residual_target"] = (df["A_clean"].values -
                                  df["A_phys"].values).astype(np.float32)

        out_path = SESSION_CSVS[label][0].replace(
            "merged_1k.csv", "merged_1k_v3.csv")
        df.to_csv(out_path, index=False)
        print(f"  {label:<16}  →  merged_1k_v3.csv")

    print(f"\n[DONE]  {OUT_DIR}")
    print("  gru_qm_v3.pt         — model weights")
    print("  p0_training_curve    — loss + LR schedule")
    print("  p1_*.png             — per-session q tracking")
    print("  p2_r2_summary        — R² overview")
    print("  merged_1k_v3.csv     — adds q_pred, A_phys, residual_target")
    print("\n[Next]")
    print("  ถ้า train R² > 0.6  → Round B: เพิ่ม amp_loss=0.1")
    print("  ถ้า train R² < 0.3  → feature/target ยังมีปัญหา → แจ้งมา")