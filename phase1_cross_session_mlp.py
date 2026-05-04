# ============================================================
# phase1_cross_session_mlp.py
#
# Cross-session MLP for Qm drift prediction
#
# Input:  merged_1k.csv (per session, from phase1_batch_build.py)
# Target: Qm_slow_norm = (Qm_slow - Qm_base) / Qm_base
#         -> scale-free, C_scale has no effect
#
# Features (all causal, available at inference):
#   I_rms, dI_dt, I_mu30, pzt_delta, pzt_rate
#
# Split:
#   Train: exp5 -> 1.5, 2.0, 2.5, 3.0, 3.5V
#   Val:   exp5 -> 1.0V
#   Test:  exp1 -> 1.5, 2.5, 3.0V
#
# Inference:
#   Qm_pred = Qm_ref * (1 + Qm_pred_norm)
#   A_phys  = C * I_rms * G_res(f_drive, fn_res, Qm_pred)
# ============================================================

import os, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════

EXP5_ROOT = r"E:\raw_data\exp5(2026.3.27)"
EXP1_ROOT = r"E:\raw_data\exp1(2025.10.28)"

OUT_DIR = r"E:\raw_data\exp5(2026.3.27)\phase1_mlp_cross_session"

# merged_1k.csv paths per session
SESSION_CSVS = {
    # train
    "exp5_1.5V": (os.path.join(EXP5_ROOT, "1.5_fix18.0_processed_Qm", "phase1", "data", "merged_1k.csv"), "train"),
    "exp5_2.0V": (os.path.join(EXP5_ROOT, "2_fix17.7_processed_Qm",   "phase1", "data", "merged_1k.csv"), "train"),
    "exp5_2.5V": (os.path.join(EXP5_ROOT, "2.5_fix17.3_processed_Qm", "phase1", "data", "merged_1k.csv"), "train"),
    "exp5_3.0V": (os.path.join(EXP5_ROOT, "3_fix17.0_processed_Qm",   "phase1", "data", "merged_1k.csv"), "train"),
    "exp5_3.5V": (os.path.join(EXP5_ROOT, "3.5_fix16.7_processed_Qm", "phase1", "data", "merged_1k.csv"), "train"),
    # val
    "exp5_1.0V": (os.path.join(EXP5_ROOT, "1_fix18.2_processed_Qm",   "phase1", "data", "merged_1k.csv"), "val"),
    # test
    "exp1_1.5V": (os.path.join(EXP1_ROOT, "1.5nl-fix18_processed_Qm",    "phase1", "data", "merged_1k.csv"), "test"),
    "exp1_2.5V": (os.path.join(EXP1_ROOT, "2.5nl-fix17.37_processed_Qm", "phase1", "data", "merged_1k.csv"), "test"),
    "exp1_3.0V": (os.path.join(EXP1_ROOT, "3nl-fix17.37_processed_Qm",   "phase1", "data", "merged_1k.csv"), "test"),
}

# Qm_ref per experiment (for back-converting to amplitude space)
QM_REF = {"exp5": 40.974, "exp1": 34.634}

# Features (must be causal columns in merged_1k.csv)
FEAT_COLS = ["I_rms", "dI_dt", "I_mu30", "pzt_delta", "pzt_rate"]
TARGET_COL = "Qm_slow_norm"   # MLP target

# MLP hyperparams
HIDDEN     = [64, 32, 16]
DROPOUT    = 0.20
LR         = 3e-4
WEIGHT_DECAY = 1e-3
EPOCHS     = 400
PATIENCE   = 40
BATCH_SIZE = 2048

EPS = 1e-9

# ══════════════════════════════════════════════════════════════════
#  LOAD & PREP DATA
# ══════════════════════════════════════════════════════════════════

def load_session(label, csv_path, split):
    df = pd.read_csv(csv_path)
    missing = [c for c in FEAT_COLS + [TARGET_COL, "A_clean", "t"] if c not in df.columns]
    if missing:
        raise ValueError(f"[{label}] Missing columns: {missing}")
    X = df[FEAT_COLS].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.float32)
    meta = {
        "label": label, "split": split, "n": len(df),
        "A_clean": df["A_clean"].values.astype(np.float32),
        "t": df["t"].values.astype(np.float32),
        "Qm_slow": df["Qm_slow"].values.astype(np.float32),
        "I_rms": df["I_rms"].values.astype(np.float32),
    }
    # load meta.json for Qm_ref and Qm_base
    meta_path = csv_path.replace("merged_1k.csv", "meta.json")
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            m = json.load(f)
        meta["Qm_ref"]  = m.get("Qm_ref", 40.974)
        meta["Qm_base"] = m.get("Qm_base", 40.0)
        meta["fn_res"]  = m.get("fn_res_hz", 19000.0)
        meta["f_drive"] = m.get("f_drive_hz", 18000.0)
    else:
        exp_key = "exp1" if label.startswith("exp1") else "exp5"
        meta["Qm_ref"]  = QM_REF[exp_key]
        meta["Qm_base"] = 40.0
        meta["fn_res"]  = 19000.0
        meta["f_drive"] = 18000.0
    print(f"  [{split.upper():<5}] {label:<16}  n={len(df):,}  "
          f"y_std={y.std():.5f}  y_range=[{y.min():.4f},{y.max():.4f}]")
    return X, y, meta


# ══════════════════════════════════════════════════════════════════
#  NORMALIZE FEATURES
# ══════════════════════════════════════════════════════════════════

def fit_normalizer(X_list):
    X_all = np.concatenate(X_list, axis=0)
    mu  = X_all.mean(axis=0)
    std = X_all.std(axis=0) + EPS
    return mu, std

def normalize(X, mu, std):
    return (X - mu) / std


# ══════════════════════════════════════════════════════════════════
#  MODEL
# ══════════════════════════════════════════════════════════════════

class QmMLP(nn.Module):
    def __init__(self, n_feat, hidden, dropout):
        super().__init__()
        layers = []
        in_dim = n_feat
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ══════════════════════════════════════════════════════════════════
#  TRAIN
# ══════════════════════════════════════════════════════════════════

def train_model(model, X_tr, y_tr, X_val, y_val, device):
    opt      = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn  = nn.MSELoss()
    ds_tr    = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr))
    loader   = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True)

    Xv = torch.tensor(X_val).to(device)
    yv = torch.tensor(y_val).to(device)

    best_val = float("inf")
    best_state = None
    wait = 0
    history = {"train": [], "val": []}

    for ep in range(1, EPOCHS + 1):
        model.train()
        ep_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(xb)
        ep_loss /= len(ds_tr)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xv), yv).item()

        history["train"].append(ep_loss)
        history["val"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"    Early stop @ epoch {ep}  best_val_loss={best_val:.6f}")
                break

        if ep % 50 == 0:
            print(f"    ep={ep:>4}  train={ep_loss:.6f}  val={val_loss:.6f}")

    model.load_state_dict(best_state)
    return history


# ══════════════════════════════════════════════════════════════════
#  EVALUATE
# ══════════════════════════════════════════════════════════════════

def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2) + EPS
    return 1.0 - ss_res / ss_tot

def evaluate(model, X_norm, y_true, device):
    model.eval()
    with torch.no_grad():
        y_pred = model(torch.tensor(X_norm).to(device)).cpu().numpy()
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    r2   = float(r2_score(y_true, y_pred))
    return y_pred, rmse, r2


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    # Load all sessions
    print("\n[LOAD]")
    sessions = {}
    for label, (csv_path, split) in SESSION_CSVS.items():
        X, y, meta = load_session(label, csv_path, split)
        sessions[label] = {"X": X, "y": y, "meta": meta, "split": split}

    # Fit normalizer on train only
    X_train_list = [s["X"] for s in sessions.values() if s["split"] == "train"]
    mu, std = fit_normalizer(X_train_list)
    print(f"\n[NORM] fitted on {len(X_train_list)} train sessions")
    for i, feat in enumerate(FEAT_COLS):
        print(f"  {feat:<15} mu={mu[i]:>10.5f}  std={std[i]:>10.5f}")

    # Save normalizer
    np.save(os.path.join(OUT_DIR, "feat_mu.npy"), mu)
    np.save(os.path.join(OUT_DIR, "feat_std.npy"), std)

    # Normalize all
    for s in sessions.values():
        s["X_norm"] = normalize(s["X"], mu, std)

    # Stack train & val
    X_tr = np.concatenate([s["X_norm"] for s in sessions.values() if s["split"] == "train"])
    y_tr = np.concatenate([s["y"]      for s in sessions.values() if s["split"] == "train"])
    X_val = np.concatenate([s["X_norm"] for s in sessions.values() if s["split"] == "val"])
    y_val = np.concatenate([s["y"]      for s in sessions.values() if s["split"] == "val"])
    print(f"\n[DATA]  train={len(y_tr):,}  val={len(y_val):,}")

    # Build & train model
    model = QmMLP(len(FEAT_COLS), HIDDEN, DROPOUT).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[MODEL]  params={n_params}  hidden={HIDDEN}  dropout={DROPOUT}")
    print(f"         lr={LR}  wd={WEIGHT_DECAY}  patience={PATIENCE}\n")

    print("[TRAIN]")
    history = train_model(model, X_tr, y_tr, X_val, y_val, device)

    # Save model
    torch.save({
        "model_state": model.state_dict(),
        "feat_cols": FEAT_COLS,
        "hidden": HIDDEN,
        "dropout": DROPOUT,
        "feat_mu": mu.tolist(),
        "feat_std": std.tolist(),
        "QM_REF": QM_REF,
    }, os.path.join(OUT_DIR, "qm_mlp.pt"))

    # Evaluate all sessions
    print("\n[EVAL]")
    print(f"  {'Label':<16} {'Split':<6} {'R2_norm':>8} {'RMSE_norm':>10}")
    print(f"  {'-'*50}")

    all_results = {}
    for label, s in sessions.items():
        y_pred_norm, rmse_n, r2_n = evaluate(model, s["X_norm"], s["y"], device)
        s["y_pred_norm"] = y_pred_norm
        all_results[label] = {"rmse_norm": rmse_n, "r2_norm": r2_n}
        flag = ""
        if s["split"] == "val":  flag = "← val"
        if s["split"] == "test": flag = "← test"
        print(f"  {label:<16} {s['split']:<6} {r2_n:>8.4f} {rmse_n:>10.6f}  {flag}")

    # Training curve
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(history["train"], lw=1.2, color="#61AFEF", label="train loss")
    ax.plot(history["val"],   lw=1.2, color="#E06C75", label="val loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE")
    ax.set_title("Training curve — Qm_slow_norm prediction")
    ax.legend(); ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_training_curve.png"), dpi=140)
    plt.close()

    # Per-session plots: predicted vs true Qm_slow_norm + A_clean comparison
    for label, s in sessions.items():
        meta   = s["meta"]
        t      = meta["t"]
        y_true = s["y"]
        y_pred = s["y_pred_norm"]
        A_clean = meta["A_clean"]
        I_rms   = meta["I_rms"]
        Qm_base = meta["Qm_base"]
        Qm_ref  = meta["Qm_ref"]

        # back-convert: Qm_pred -> A_phys (for visual comparison only)
        Qm_pred_abs = Qm_ref * (1.0 + y_pred)

        r2_n   = all_results[label]["r2_norm"]
        rmse_n = all_results[label]["rmse_norm"]

        fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

        # Panel 1: Qm_slow_norm true vs pred
        axes[0].plot(t, y_true, lw=1.2, color="#61AFEF", label="Qm_slow_norm (true)")
        axes[0].plot(t, y_pred, lw=1.2, color="#E06C75", ls="--", label="Qm_pred_norm (MLP)")
        axes[0].axhline(0, color="k", lw=0.5, ls="--")
        axes[0].set_ylabel("Relative Qm drift")
        axes[0].set_title(f"{label} [{s['split']}]  |  "
                          f"R²={r2_n:.4f}  RMSE={rmse_n:.5f}")
        axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.25)

        # Panel 2: Qm absolute
        Qm_true_abs = Qm_ref * (1.0 + y_true)
        axes[1].plot(t, Qm_true_abs, lw=1.0, color="#61AFEF", label="Qm_slow (true)")
        axes[1].plot(t, Qm_pred_abs, lw=1.0, color="#E06C75", ls="--", label="Qm_pred (MLP)")
        axes[1].axhline(Qm_ref, color="gray", ls="--", lw=0.8, label=f"Qm_ref={Qm_ref}")
        axes[1].set_ylabel("Qm (absolute)")
        axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

        # Panel 3: error in norm space
        err = y_pred - y_true
        axes[2].plot(t, err, lw=0.8, color="#C678DD",
                     label=f"prediction error  std={err.std():.5f}")
        axes[2].axhline(0, color="k", lw=0.5, ls="--")
        axes[2].set_ylabel("Pred error (norm)")
        axes[2].set_xlabel("Time (s)")
        axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25)

        plt.tight_layout()
        safe_label = label.replace(".", "_")
        plt.savefig(os.path.join(OUT_DIR, f"p1_{safe_label}.png"), dpi=140)
        plt.close()

    # Summary R2 bar chart
    labels = list(all_results.keys())
    r2s    = [all_results[l]["r2_norm"] for l in labels]
    splits = [sessions[l]["split"] for l in labels]
    colors = {"train": "#61AFEF", "val": "#E5C07B", "test": "#E06C75"}
    bar_colors = [colors[s] for s in splits]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(labels, r2s, color=bar_colors, edgecolor="white", linewidth=0.5)
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(0.8, color="green", lw=1.0, ls="--", alpha=0.6, label="R²=0.8")
    ax.set_ylabel("R² (Qm_slow_norm)")
    ax.set_title("Cross-session MLP — R² per session")
    ax.set_ylim(-1, 1.05)
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    ax.grid(True, alpha=0.2, axis="y")
    for bar, r2 in zip(bars, r2s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{r2:.3f}", ha="center", va="bottom", fontsize=8)
    # legend for colors
    from matplotlib.patches import Patch
    legend_els = [Patch(color=c, label=s) for s, c in colors.items()]
    ax.legend(handles=legend_els + [plt.Line2D([0], [0], color="green",
              ls="--", label="R²=0.8")], fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_r2_summary.png"), dpi=140)
    plt.close()

    print(f"\n[DONE]  outputs -> {OUT_DIR}")
    print(f"  model : qm_mlp.pt")
    print(f"  plots : p0_training_curve.png, p1_*.png, p2_r2_summary.png")
    print(f"\n[NOTE]  Inference formula:")
    print(f"  Qm_pred = Qm_ref * (1 + MLP_output)")
    print(f"  A_phys  = C * I_rms * G_res(f_drive, fn_res, Qm_pred)")