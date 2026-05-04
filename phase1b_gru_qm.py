# ============================================================
# phase1b_gru_qm.py
# GRU for Qm thermal drift prediction
#
# Updated:
#   1. Use 8 features from phase1_batch_build.py
#   2. Smooth first 300 samples during warmup
#   3. WIN_SIZE = 500
#   4. DROPOUT = 0.35
#   5. WEIGHT_DECAY = 5e-3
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


EXP5_ROOT = r"E:\raw_data\exp5(2026.3.27)"
EXP1_ROOT = r"E:\raw_data\exp1(2025.10.28)"
OUT_DIR   = r"E:\raw_data\exp5(2026.3.27)\phase1b_gru_qm"


def _p(root, folder, fname="merged_1k.csv"):
    return os.path.join(root, folder, "phase1", "data", fname)


SESSION_CSVS = {
    "exp5_1.5V": (_p(EXP5_ROOT, "1.5_fix18.0_processed_Qm"),  "train"),
    "exp5_2.0V": (_p(EXP5_ROOT, "2_fix17.7_processed_Qm"),    "train"),
    "exp5_2.5V": (_p(EXP5_ROOT, "2.5_fix17.3_processed_Qm"),  "train"),
    "exp5_3.0V": (_p(EXP5_ROOT, "3_fix17.0_processed_Qm"),    "train"),
    "exp5_3.5V": (_p(EXP5_ROOT, "3.5_fix16.7_processed_Qm"),  "train"),
    "exp5_1.0V": (_p(EXP5_ROOT, "1_fix18.2_processed_Qm"),    "val"),

    "exp1_1.5V": (_p(EXP1_ROOT, "1.5nl-fix18_processed_Qm"),    "test"),
    "exp1_2.5V": (_p(EXP1_ROOT, "2.5nl-fix17.37_processed_Qm"), "test"),
    "exp1_3.0V": (_p(EXP1_ROOT, "3nl-fix17.37_processed_Qm"),   "test"),
}


QM_REF = {
    "exp5": 40.974,
    "exp1": 34.634,
}


FEAT_COLS = [
    "I_rms",
    "dI_dt",
    "I_mu30",
    "pzt_delta",
    "pzt_rate",
    "dI_over_I",
    "I2_pztd",
    "dT",
]

TARGET_COL = "Qm_slow_norm"

WIN_SIZE        = 500
WARMUP_SMOOTH_N = 300

STEP_SIZE    = 10
HIDDEN_SIZE  = 64
NUM_LAYERS   = 2
DROPOUT      = 0.35
LR           = 3e-4
WEIGHT_DECAY = 5e-3
EPOCHS       = 200
PATIENCE     = 30
BATCH_SIZE   = 512
EPS          = 1e-9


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
        return self.X[end - self.win + 1:end + 1], self.y[end]


class QmGRU(nn.Module):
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

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def load_session(label, csv_path, split):
    df = pd.read_csv(csv_path)

    missing = [c for c in FEAT_COLS + [TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError(
            f"{label}: missing columns in {csv_path}: {missing}\n"
            f"Please rerun phase1_batch_build.py first."
        )

    X = df[FEAT_COLS].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.float32)

    meta = {
        "label": label,
        "split": split,
        "t": df["t"].values,
        "A_clean": df["A_clean"].values,
        "I_rms": df["I_rms"].values,
        "Qm_slow": df["Qm_slow"].values,
    }

    meta_path = csv_path.replace("merged_1k.csv", "meta.json")

    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            m = json.load(f)

        for k in ["Qm_ref", "Qm_base", "fn_res_hz", "f_drive_hz", "feature_cols"]:
            if k in m:
                meta[k] = m[k]
    else:
        exp_key = "exp1" if label.startswith("exp1") else "exp5"
        meta["Qm_ref"] = QM_REF[exp_key]

    print(
        f"  [{split.upper():<5}] {label:<16} n={len(df):,}  "
        f"y_std={y.std():.5f}  range=[{y.min():.4f},{y.max():.4f}]"
    )

    return X, y, meta


def fit_norm(X_list):
    Xa = np.concatenate(X_list, axis=0)
    mu = Xa.mean(0).astype(np.float32)
    std = (Xa.std(0) + EPS).astype(np.float32)
    return mu, std


def r2_score(yt, yp):
    return float(
        1.0 - np.sum((yt - yp) ** 2) /
        (np.sum((yt - yt.mean()) ** 2) + EPS)
    )


def smooth_warmup(y_pred, warmup_n=WARMUP_SMOOTH_N):
    y_out = y_pred.copy()

    valid_idx = np.where(~np.isnan(y_out))[0]

    if len(valid_idx) == 0:
        return np.nan_to_num(y_out, nan=0.0)

    first_valid = int(valid_idx[0])
    first_value = float(y_out[first_valid])

    n = min(warmup_n, first_valid + 1)

    if n > 1:
        ramp = np.linspace(0.0, first_value, n, dtype=np.float32)
        y_out[:n] = ramp

    if first_valid + 1 > n:
        y_out[n:first_valid + 1] = first_value

    y_out = np.nan_to_num(y_out, nan=first_value)

    return y_out.astype(np.float32)


def evaluate_session(model, X_norm, y, device):
    ds = SlidingWindowDataset(X_norm, y, WIN_SIZE, step=1)
    ldr = DataLoader(ds, batch_size=2048, shuffle=False)

    preds = []

    model.eval()

    with torch.no_grad():
        for xb, _ in ldr:
            preds.append(model(xb.to(device)).cpu().numpy())

    y_pred_raw = np.full(len(y), np.nan, dtype=np.float32)
    y_pred_raw[WIN_SIZE - 1:] = np.concatenate(preds).astype(np.float32)

    y_pred = smooth_warmup(y_pred_raw, WARMUP_SMOOTH_N)

    valid = np.arange(len(y)) >= (WIN_SIZE - 1)

    rmse = float(np.sqrt(np.mean((y[valid] - y_pred[valid]) ** 2)))
    r2v = r2_score(y[valid], y_pred[valid])

    return y_pred, rmse, r2v


def train_gru(model, train_loader, X_val, y_val, device):
    opt = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    loss_fn = nn.MSELoss()

    val_ds = SlidingWindowDataset(X_val, y_val, WIN_SIZE, step=1)
    val_ldr = DataLoader(val_ds, batch_size=2048, shuffle=False)

    best_val = float("inf")
    best_state = None
    wait = 0

    history = {
        "train": [],
        "val": [],
    }

    for ep in range(1, EPOCHS + 1):
        model.train()

        ep_loss = 0.0
        n = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad()

            loss = loss_fn(model(xb), yb)
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            opt.step()

            ep_loss += loss.item() * len(xb)
            n += len(xb)

        ep_loss /= max(n, 1)

        model.eval()

        vl = 0.0
        vn = 0

        with torch.no_grad():
            for xb, yb in val_ldr:
                xb = xb.to(device)
                yb = yb.to(device)

                vl += loss_fn(model(xb), yb).item() * len(xb)
                vn += len(xb)

        vl /= max(vn, 1)

        history["train"].append(ep_loss)
        history["val"].append(vl)

        if vl < best_val:
            best_val = vl
            best_state = {
                k: v.cpu().clone()
                for k, v in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 1

            if wait >= PATIENCE:
                print(f"    Early stop ep={ep}  best_val={best_val:.6f}")
                break

        if ep % 20 == 0:
            print(f"    ep={ep:>4}  train={ep_loss:.6f}  val={vl:.6f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    return history


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nDevice: {device}")

    print("\n[LOAD]")

    sessions = {}

    for label, (csv_path, split) in SESSION_CSVS.items():
        X, y, meta = load_session(label, csv_path, split)

        sessions[label] = {
            "X": X,
            "y": y,
            "meta": meta,
            "split": split,
        }

    X_tr_list = [
        s["X"]
        for s in sessions.values()
        if s["split"] == "train"
    ]

    mu, std = fit_norm(X_tr_list)

    print(f"\n[NORM] fitted on {len(X_tr_list)} train sessions")

    for i, fc in enumerate(FEAT_COLS):
        print(f"  {fc:<15} mu={mu[i]:>12.6f}  std={std[i]:>12.6f}")

    np.save(os.path.join(OUT_DIR, "feat_mu.npy"), mu)
    np.save(os.path.join(OUT_DIR, "feat_std.npy"), std)

    for s in sessions.values():
        s["X_norm"] = (s["X"] - mu) / std

    train_ds = ConcatDataset([
        SlidingWindowDataset(s["X_norm"], s["y"], WIN_SIZE, STEP_SIZE)
        for s in sessions.values()
        if s["split"] == "train"
    ])

    train_ldr = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_label = next(
        l for l, s in sessions.items()
        if s["split"] == "val"
    )

    val_s = sessions[val_label]

    print(
        f"\n[DATA]  train_windows={len(train_ds):,}  "
        f"val_n={len(val_s['y']):,}"
    )

    model = QmGRU(
        len(FEAT_COLS),
        HIDDEN_SIZE,
        NUM_LAYERS,
        DROPOUT,
    ).to(device)

    n_p = sum(p.numel() for p in model.parameters())

    print(
        f"\n[MODEL]  params={n_p}  hidden={HIDDEN_SIZE}x{NUM_LAYERS}  "
        f"win={WIN_SIZE}  step={STEP_SIZE}  dropout={DROPOUT}  "
        f"weight_decay={WEIGHT_DECAY}"
    )

    print("\n[TRAIN]")

    history = train_gru(
        model,
        train_ldr,
        val_s["X_norm"],
        val_s["y"],
        device,
    )

    torch.save({
        "model_state": model.state_dict(),
        "feat_cols": FEAT_COLS,
        "target_col": TARGET_COL,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "win_size": WIN_SIZE,
        "warmup_smooth_n": WARMUP_SMOOTH_N,
        "feat_mu": mu.tolist(),
        "feat_std": std.tolist(),
        "QM_REF": QM_REF,
        "weight_decay": WEIGHT_DECAY,
    }, os.path.join(OUT_DIR, "gru_qm.pt"))

    print("\n[EVAL]")
    print(f"  {'Label':<16} {'Split':<6} {'R2':>8} {'RMSE':>10}")
    print(f"  {'-' * 46}")

    results = {}

    for label, s in sessions.items():
        y_pred, rmse, r2v = evaluate_session(
            model,
            s["X_norm"],
            s["y"],
            device,
        )

        s["y_pred"] = y_pred

        results[label] = {
            "r2": r2v,
            "rmse": rmse,
        }

        flag = (
            "<- val"
            if s["split"] == "val"
            else ("<- test" if s["split"] == "test" else "")
        )

        print(
            f"  {label:<16} {s['split']:<6} "
            f"{r2v:>8.4f} {rmse:>10.6f}  {flag}"
        )

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(history["train"], lw=1.2, label="train loss")
    ax.plot(history["val"], lw=1.2, label="val loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_title("GRU-Qm Training Curve")
    ax.legend()
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_training_curve.png"), dpi=140)
    plt.close()

    for label, s in sessions.items():
        meta = s["meta"]

        t = meta["t"]
        y_true = s["y"]
        y_pred = s["y_pred"]

        Qm_ref = meta.get("Qm_ref", 40.974)

        r2v = results[label]["r2"]
        rmse = results[label]["rmse"]

        valid = np.arange(len(y_pred)) >= (WIN_SIZE - 1)
        err = y_pred - y_true

        fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

        axes[0].plot(
            t,
            y_true,
            lw=1.2,
            label="Qm_slow_norm true",
        )

        axes[0].plot(
            t,
            y_pred,
            lw=1.2,
            ls="--",
            label="GRU prediction",
        )

        axes[0].axvspan(
            t[0],
            t[min(WARMUP_SMOOTH_N - 1, len(t) - 1)],
            alpha=0.12,
            label="warmup smoothed",
        )

        axes[0].axhline(0, lw=0.5, ls="--")
        axes[0].set_ylabel("Relative Qm drift")

        axes[0].set_title(
            f"{label} [{s['split']}]  "
            f"R²={r2v:.4f}  RMSE={rmse:.5f}"
        )

        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.25)

        Qm_ta = Qm_ref * (1 + y_true)
        Qm_pa = Qm_ref * (1 + y_pred)

        axes[1].plot(
            t,
            Qm_ta,
            lw=1.0,
            label="Qm_slow true",
        )

        axes[1].plot(
            t,
            Qm_pa,
            lw=1.0,
            ls="--",
            label="Qm_pred GRU",
        )

        axes[1].axvspan(
            t[0],
            t[min(WARMUP_SMOOTH_N - 1, len(t) - 1)],
            alpha=0.12,
        )

        axes[1].axhline(
            Qm_ref,
            ls="--",
            lw=0.8,
            label=f"Qm_ref={Qm_ref}",
        )

        axes[1].set_ylabel("Qm absolute")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, alpha=0.25)

        axes[2].plot(
            t[valid],
            err[valid],
            lw=0.8,
            label=f"error std={np.nanstd(err[valid]):.5f}",
        )

        axes[2].axhline(0, lw=0.5, ls="--")
        axes[2].set_ylabel("Pred error norm")
        axes[2].set_xlabel("Time s")
        axes[2].legend(fontsize=8)
        axes[2].grid(True, alpha=0.25)

        plt.tight_layout()

        safe = label.replace(".", "_")

        plt.savefig(
            os.path.join(OUT_DIR, f"p1_{safe}.png"),
            dpi=140,
        )

        plt.close()

    lbls = list(results.keys())
    r2s = [results[l]["r2"] for l in lbls]
    spls = [sessions[l]["split"] for l in lbls]

    cmap = {
        "train": "#61AFEF",
        "val": "#E5C07B",
        "test": "#E06C75",
    }

    fig, ax = plt.subplots(figsize=(12, 5))

    bars = ax.bar(
        lbls,
        r2s,
        color=[cmap[sp] for sp in spls],
        edgecolor="white",
    )

    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(0.8, color="green", lw=1.0, ls="--", alpha=0.6)

    ax.set_ylabel("R² Qm_slow_norm")
    ax.set_title("GRU-Qm Cross-session R²")
    ax.set_ylim(-2, 1.05)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(True, alpha=0.2, axis="y")

    for bar, r2v in zip(bars, r2s):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            max(bar.get_height(), 0) + 0.03,
            f"{r2v:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.legend(
        handles=[
            Patch(color=c, label=sp)
            for sp, c in cmap.items()
        ] + [
            plt.Line2D(
                [0],
                [0],
                color="green",
                ls="--",
                label="R²=0.8",
            )
        ],
        fontsize=8,
    )

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_r2_summary.png"), dpi=140)
    plt.close()

    print("\n[SAVE for Phase 2 GRU-R]")

    for label, s in sessions.items():
        Qm_ref = s["meta"].get("Qm_ref", 40.974)

        yp = s["y_pred"].copy().astype(np.float32)

        df = pd.read_csv(SESSION_CSVS[label][0])

        df["Qm_pred_norm"] = yp.astype(np.float32)
        df["Qm_pred_abs"] = (Qm_ref * (1 + yp)).astype(np.float32)

        out_path = SESSION_CSVS[label][0].replace(
            "merged_1k.csv",
            "merged_1k_with_qmpred.csv",
        )

        df.to_csv(out_path, index=False)

        print(f"  {label:<16} -> merged_1k_with_qmpred.csv")

    print(f"\n[DONE]  {OUT_DIR}")
    print("  gru_qm.pt                  — model weights + config")
    print("  p0_training_curve.png      — train/val MSE")
    print("  p1_*.png                   — per-session pred vs true")
    print("  p2_r2_summary.png          — R² bar chart")
    print("  merged_1k_with_qmpred.csv  — input for phase2_gru_residual.py")

    print("\n[Inference]")
    print("  Qm_pred = Qm_ref * (1 + gru_output)")
    print("  A_phys  = C * I_rms * G_res(f_drive, fn_res, Qm_pred)")