"""
phase2_slow_chrono.py
─────────────────────────────────────────────────────────────────
Slow branch สำหรับ exp8+exp9 แบบ chrono split

เปลี่ยนจากเดิม:
  - input: combined_train.csv (หลาย session รวมกัน)
  - split: chrono — train=80%, val=10%, test=10% ตามลำดับเวลา
           (ไม่ใช้ interleaved อีกต่อไป)
  - target: delta_slow = log(A_clean / A_phys_ref)
  - output: predictions_slow.csv + model_slow.pt

Architecture: GRU (เหมือนเดิม)
  input:  electrical + thermal + phase features
  output: delta_slow_pred
  A_slow_hat = A_phys_ref × exp(delta_slow_pred)
"""

import os, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ══════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════

TRAIN_CSV = r"E:\processed_baseline\phase1_2V\combined_train.csv"
TEST_CSV  = r"E:\processed_baseline\phase1_2V\combined_test.csv"
OUT_DIR   = r"E:\processed_baseline\phase2_slow_2V"

FS      = 1000
VAL_FRAC = 0.15   # 15% ท้ายของ train → val (chrono)
WIN     = 300     # GRU window (s × FS)
STEP    = 3       # step ใน train (เร็วขึ้น 3×)
BATCH   = 256
LR      = 3e-4
WEIGHT_DECAY = 1e-4
EPOCHS  = 60
PATIENCE = 20
EPS     = 1e-9

# Features ที่ใช้ (ปรับได้)
FEAT_COLS = [
    "I_rms", "dI_dt", "I_mu30", "I_std30",
    "I_dev", "dI_over_I", "cum_I2_norm",
    "pzt_delta", "tool_delta", "pzt_rate",
    "dT_pzt_tool", "pzt_vs_room",
    "sin_phase", "cos_phase", "phase_mu30",
]

# ══════════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════════

class SlowDS(Dataset):
    def __init__(self, X, y, win, indices):
        self.X   = torch.tensor(X, dtype=torch.float32)
        self.y   = torch.tensor(y, dtype=torch.float32)
        self.win = win
        self.idx = [i for i in indices if i >= win - 1]

    def __len__(self): return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return self.X[j - self.win + 1:j + 1], self.y[j]

# ══════════════════════════════════════════════════════════════════
#  MODEL
# ══════════════════════════════════════════════════════════════════

class SlowGRU(nn.Module):
    def __init__(self, n_feat, hidden=64, n_layers=1, dropout=0.2):
        super().__init__()
        self.gru  = nn.GRU(n_feat, hidden, n_layers, batch_first=True,
                           dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)

# ══════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════

def r2_score(yt, yp, mask=None):
    if mask is not None: yt, yp = yt[mask], yp[mask]
    v = ~np.isnan(yp)
    yt, yp = yt[v], yp[v]
    ss_res = np.sum((yt - yp)**2)
    ss_tot = np.sum((yt - yt.mean())**2)
    return float(1.0 - ss_res / (ss_tot + EPS))

def predict_all(model, X_norm, win, device, batch=2048):
    N = len(X_norm)
    ds = SlowDS(X_norm, np.zeros(N), win, list(range(N)))
    ld = DataLoader(ds, batch, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for xb, _ in ld:
            preds.append(model(xb.to(device)).cpu().numpy())
    y = np.full(N, np.nan)
    y[win - 1:] = np.concatenate(preds)
    y[:win - 1] = y[win - 1]
    return y

# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Phase2 Slow Branch (Chrono Split)")
    print(f"  Device: {device}")
    print(f"{'='*60}")

    # ── Load data ─────────────────────────────────────────────
    df_tr_full = pd.read_csv(TRAIN_CSV)
    df_te      = pd.read_csv(TEST_CSV)

    # ตรวจ feature columns
    missing = [c for c in FEAT_COLS if c not in df_tr_full.columns]
    if missing:
        print(f"  ⚠️  Missing features: {missing}")
        FEAT_COLS_USE = [c for c in FEAT_COLS if c in df_tr_full.columns]
    else:
        FEAT_COLS_USE = FEAT_COLS
    print(f"  Features: {len(FEAT_COLS_USE)}")

    N_tr_full = len(df_tr_full)
    N_val     = int(N_tr_full * VAL_FRAC)
    N_tr      = N_tr_full - N_val

    # Chrono split
    df_tr  = df_tr_full.iloc[:N_tr].reset_index(drop=True)
    df_val = df_tr_full.iloc[N_tr:].reset_index(drop=True)

    print(f"\n  Train:  {N_tr:,} samples  "
          f"({df_tr['label'].unique().tolist()})")
    print(f"  Val:    {N_val:,} samples")
    print(f"  Test:   {len(df_te):,} samples  "
          f"({df_te['label'].unique().tolist()})")

    # ── Build arrays ──────────────────────────────────────────
    def get_arrays(df):
        X = df[FEAT_COLS_USE].values.astype(np.float32)
        y = df["delta_slow"].values.astype(np.float32)
        A_clean    = df["A_clean"].values.astype(np.float64)
        A_phys_ref = df["A_phys_ref"].values.astype(np.float64)
        t          = df["t"].values.astype(np.float64)
        return X, y, A_clean, A_phys_ref, t

    X_tr, y_tr, A_clean_tr, A_phys_tr, t_tr = get_arrays(df_tr)
    X_val, y_val, A_clean_val, A_phys_val, t_val = get_arrays(df_val)
    X_te, y_te, A_clean_te, A_phys_te, t_te = get_arrays(df_te)

    # Normalize บน train
    mu  = X_tr.mean(0).astype(np.float32)
    std = (X_tr.std(0) + EPS).astype(np.float32)
    X_tr_n  = (X_tr  - mu) / std
    X_val_n = (X_val - mu) / std
    X_te_n  = (X_te  - mu) / std

    # ── Datasets ──────────────────────────────────────────────
    tr_idx  = list(range(0, N_tr, STEP))
    val_idx = list(range(len(df_val)))

    tr_ds  = SlowDS(X_tr_n,  y_tr,  WIN, tr_idx)
    val_ds = SlowDS(X_val_n, y_val, WIN, val_idx)
    tr_ld  = DataLoader(tr_ds,  BATCH, shuffle=True,  num_workers=0, pin_memory=True)
    val_ld = DataLoader(val_ds, 1024,  shuffle=False, num_workers=0)

    print(f"\n  Train samples: {len(tr_ds):,}  Val samples: {len(val_ds):,}")

    # ── Model ─────────────────────────────────────────────────
    model = SlowGRU(len(FEAT_COLS_USE), hidden=64, n_layers=1, dropout=0.2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model: SlowGRU  params={n_params:,}")

    opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, "min", factor=0.5, patience=6, min_lr=1e-5)
    mse   = nn.MSELoss()

    # ── Training loop ─────────────────────────────────────────
    best_val, best_state, wait = float("inf"), None, 0
    hist = {"train": [], "val": [], "lr": []}
    t0 = time.time()

    for ep in range(1, EPOCHS + 1):
        model.train()
        ep_loss, n = 0.0, 0
        for xb, yb in tr_ld:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = mse(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item() * len(xb); n += len(xb)
        ep_loss /= n

        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_ld:
                xb, yb = xb.to(device), yb.to(device)
                vl += mse(model(xb), yb).item() * len(xb); vn += len(xb)
        vl /= vn
        sched.step(vl)

        hist["train"].append(ep_loss)
        hist["val"].append(vl)
        hist["lr"].append(opt.param_groups[0]["lr"])

        if vl < best_val:
            best_val = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  Early stop @ ep={ep}")
                break

        if ep % 5 == 0 or ep == 1:
            print(f"  ep={ep:3d}  train={ep_loss:.6f}  val={vl:.6f}  "
                  f"lr={opt.param_groups[0]['lr']:.2e}")

    elapsed = time.time() - t0
    print(f"\n  Training done: {elapsed:.0f}s  best_val={best_val:.6f}")
    model.load_state_dict(best_state)

    # ── Predict ───────────────────────────────────────────────
    delta_tr  = predict_all(model, X_tr_n,  WIN, device)
    delta_val = predict_all(model, X_val_n, WIN, device)
    delta_te  = predict_all(model, X_te_n,  WIN, device)

    A_slow_tr  = A_phys_tr  * np.exp(delta_tr)
    A_slow_val = A_phys_val * np.exp(delta_val)
    A_slow_te  = A_phys_te  * np.exp(delta_te)

    # ── Metrics ───────────────────────────────────────────────
    r2_amp = {
        "train": r2_score(A_clean_tr,  A_slow_tr),
        "val":   r2_score(A_clean_val, A_slow_val),
        "test":  r2_score(A_clean_te,  A_slow_te),
    }
    r2_delta = {
        "train": r2_score(y_tr,  delta_tr),
        "val":   r2_score(y_val, delta_val),
        "test":  r2_score(y_te,  delta_te),
    }
    rmse_te = float(np.sqrt(np.nanmean((A_clean_te - A_slow_te)**2)))

    print(f"\n  R²_amp:   train={r2_amp['train']:.4f}  "
          f"val={r2_amp['val']:.4f}  test={r2_amp['test']:.4f}")
    print(f"  R²_delta: train={r2_delta['train']:.4f}  "
          f"val={r2_delta['val']:.4f}  test={r2_delta['test']:.4f}")
    print(f"  RMSE_test = {rmse_te:.5f} µm")

    # ── Save model ────────────────────────────────────────────
    torch.save({
        "model_state": best_state,
        "feat_cols":   FEAT_COLS_USE,
        "feat_mu":     mu.tolist(),
        "feat_std":    std.tolist(),
        "win":         WIN,
        "r2_amp":      r2_amp,
        "rmse_te":     rmse_te,
    }, os.path.join(OUT_DIR, "model_slow.pt"))

    # ── Save predictions ──────────────────────────────────────
    # train+val รวมกัน (ทั้ง combined_train)
    delta_full = np.concatenate([delta_tr, delta_val])
    A_slow_full= np.concatenate([A_slow_tr, A_slow_val])
    A_clean_full = np.concatenate([A_clean_tr, A_clean_val])
    A_phys_full  = np.concatenate([A_phys_tr,  A_phys_val])
    t_full       = np.concatenate([t_tr, t_val])
    lbl_full     = df_tr_full["label"].values
    split_label  = (["train"] * N_tr + ["val"] * N_val)

    df_pred_tr = pd.DataFrame({
        "t": t_full, "label": lbl_full, "split": split_label,
        "A_clean": A_clean_full, "A_phys_ref": A_phys_full,
        "delta_true": df_tr_full["delta_slow"].values,
        "delta_pred": delta_full,
        "A_slow_hat": A_slow_full,
        "residual_fast": A_clean_full - A_slow_full,
    })
    df_pred_tr.to_csv(os.path.join(OUT_DIR, "predictions_slow_train.csv"), index=False)

    df_pred_te = pd.DataFrame({
        "t": t_te, "label": df_te["label"].values, "split": "test",
        "A_clean": A_clean_te, "A_phys_ref": A_phys_te,
        "delta_true": y_te,
        "delta_pred": delta_te,
        "A_slow_hat": A_slow_te,
        "residual_fast": A_clean_te - A_slow_te,
    })
    df_pred_te.to_csv(os.path.join(OUT_DIR, "predictions_slow_test.csv"), index=False)

    # ── Plots ─────────────────────────────────────────────────
    fig, axes = plt.subplots(4, 1, figsize=(14, 14), sharex=False)

    # Training curve
    ep_ax = axes[0]
    ep_ax.plot(hist["train"], lw=1.5, color="#3498DB", label="train MSE")
    ep_ax.plot(hist["val"],   lw=1.5, color="#E74C3C", label="val MSE")
    ep_ax.set_ylabel("MSE"); ep_ax.set_xlabel("Epoch")
    ep_ax.set_title(f"Training Curve  |  best_val={best_val:.6f}  time={elapsed:.0f}s")
    ep_ax.legend(fontsize=8); ep_ax.grid(True, alpha=0.25)

    # Slow prediction — train
    axes[1].plot(t_tr, A_clean_tr,  lw=0.4, color="#3498DB", alpha=0.5, label="A_clean")
    axes[1].plot(t_tr, A_slow_tr,   lw=1.2, color="#2ECC71", label="A_slow_hat")
    axes[1].set_ylabel("Amplitude (µm)")
    axes[1].set_title(f"Train  R²_amp={r2_amp['train']:.4f}")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

    # Slow prediction — val
    axes[2].plot(t_val, A_clean_val, lw=0.4, color="#3498DB", alpha=0.5, label="A_clean")
    axes[2].plot(t_val, A_slow_val,  lw=1.2, color="#F39C12", label="A_slow_hat")
    axes[2].set_ylabel("Amplitude (µm)")
    axes[2].set_title(f"Val  R²_amp={r2_amp['val']:.4f}")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25)

    # Slow prediction — test (per session)
    for lbl in df_te["label"].unique():
        m = df_te["label"].values == lbl
        axes[3].plot(t_te[m], A_clean_te[m], lw=0.4, alpha=0.5)
        axes[3].plot(t_te[m], A_slow_te[m],  lw=1.2, label=lbl)
    axes[3].set_ylabel("Amplitude (µm)"); axes[3].set_xlabel("Time (s)")
    axes[3].set_title(f"Test  R²_amp={r2_amp['test']:.4f}  RMSE={rmse_te:.5f}")
    axes[3].legend(fontsize=7, ncol=3); axes[3].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p1_slow_prediction.png"), dpi=140)
    plt.close()

    # ── Meta ─────────────────────────────────────────────────
    meta = dict(
        feat_cols=FEAT_COLS_USE, win=WIN, step=STEP,
        epochs_run=len(hist["train"]), time_s=round(elapsed, 1),
        r2_amp=r2_amp, r2_delta=r2_delta, rmse_te=rmse_te,
        n_train=N_tr, n_val=N_val, n_test=len(df_te),
    )
    with open(os.path.join(OUT_DIR, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"\n  ✅ Output: {OUT_DIR}")
    print(f"     model_slow.pt")
    print(f"     predictions_slow_train.csv  ← ใช้เป็น input phase3")
    print(f"     predictions_slow_test.csv")
    print(f"     p1_slow_prediction.png")
    print(f"\n  Next: รัน phase3_fast_chrono.py")
    print(f"        input = predictions_slow_train.csv")