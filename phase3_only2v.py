"""
phase3_fast_chrono.py
─────────────────────────────────────────────────────────────────
Fast residual branch สำหรับ exp8+exp9 pipeline

Input:
  predictions_slow_train.csv  ← output จาก phase2 (มี residual_fast)
  predictions_slow_test.csv   ← output จาก phase2

Target:
  residual_fast = A_clean - A_slow_hat  (สิ่งที่ slow branch ยังทำนายผิด)

Output:
  A_hybrid = A_slow_hat + fast_pred   (ผลรวม slow + fast)
  predictions_fast_train.csv
  predictions_fast_test.csv
  model_fast.pt
  p2_fast_prediction.png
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

TRAIN_CSV    = r"E:\processed_baseline\phase2_slow_2V\predictions_slow_train.csv"
TEST_CSV     = r"E:\processed_baseline\phase2_slow_2V\predictions_slow_test.csv"
PHASE1_TRAIN = r"E:\processed_baseline\phase1_2V\combined_train.csv"
PHASE1_TEST  = r"E:\processed_baseline\phase1_2V\combined_test.csv"
OUT_DIR      = r"E:\processed_baseline\phase3_fast_2V"

FS           = 1000
VAL_FRAC     = 0.15    # 15% ท้ายของแต่ละ session → val
WIN          = 200     # GRU window size (samples)
STEP         = 2       # step ใน train
BATCH        = 512
LR           = 3e-4
WEIGHT_DECAY = 1e-3
EPOCHS       = 100
PATIENCE     = 20
EPS          = 1e-9

# Features ที่ใช้ (มีอยู่ใน predictions_slow CSV ทุกอัน)
FEAT_COLS = [
    # electrical
    "I_rms", "dI_dt", "I_mu30", "I_std30",
    "I_dev", "dI_over_I",
    # thermal
    "pzt_delta", "tool_delta", "pzt_rate",
    "dT_pzt_tool", "pzt_vs_room",
    # phase
    "sin_phase", "cos_phase", "phase_mu30",
    # slow branch output → ให้ fast รู้ว่า slow ทำนายไปแค่ไหนแล้ว
    "delta_pred",
]

# ══════════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════════

class FastDS(Dataset):
    def __init__(self, X, y, win, indices, session_ids):
        self.X   = torch.tensor(X, dtype=torch.float32)
        self.y   = torch.tensor(y, dtype=torch.float32)
        self.win = win
        self.sid = session_ids
        # กรอง index ที่ window ไม่ข้ามสอง session
        self.idx = [
            i for i in indices
            if i >= win - 1
            and self.sid[i - win + 1] == self.sid[i]
        ]

    def __len__(self): return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return self.X[j - self.win + 1:j + 1], self.y[j]

# ══════════════════════════════════════════════════════════════════
#  MODEL
# ══════════════════════════════════════════════════════════════════

class FastGRU(nn.Module):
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

def predict_all(model, X_norm, win, device, session_ids, batch=2048):
    N = len(X_norm)
    sid_dummy = np.zeros(N, dtype=np.int32)   # predict ทีละ chunk ไม่ข้าม session
    ds  = FastDS(X_norm, np.zeros(N), win, list(range(N)), sid_dummy)
    ldr = DataLoader(ds, batch, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for xb, _ in ldr:
            preds.append(model(xb.to(device)).cpu().numpy())
    y = np.full(N, np.nan)
    y[win - 1:] = np.concatenate(preds)
    y[:win - 1] = y[win - 1]   # fill ช่วงต้น
    return y

def r2_score(yt: np.ndarray, yp: np.ndarray) -> float:
    v = ~np.isnan(yp)
    yt, yp = yt[v], yp[v]
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - yt.mean()) ** 2)
    return float(1.0 - ss_res / (ss_tot + EPS))

# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"  Phase3 Fast Branch")
    print(f"  Device: {device}")
    print(f"{'='*60}")

    # ── Load data ─────────────────────────────────────────────
    df_pred_tr = pd.read_csv(TRAIN_CSV)
    df_pred_te = pd.read_csv(TEST_CSV)

    df_feat_tr = pd.read_csv(PHASE1_TRAIN)
    df_feat_te = pd.read_csv(PHASE1_TEST)

    MERGE_COLS = FEAT_COLS + ["session_id"]

    df_tr_full = df_pred_tr.copy()
    for c in [c for c in MERGE_COLS if c in df_feat_tr.columns]:
        df_tr_full[c] = df_feat_tr[c].values

    df_te = df_pred_te.copy()
    for c in [c for c in MERGE_COLS if c in df_feat_te.columns]:
        df_te[c] = df_feat_te[c].values

    # ตรวจ feature columns
    missing = [c for c in FEAT_COLS if c not in df_tr_full.columns]
    if missing:
        print(f"  ⚠️  Missing features: {missing}")
        FEAT_COLS_USE = [c for c in FEAT_COLS if c in df_tr_full.columns]
    else:
        FEAT_COLS_USE = FEAT_COLS
    print(f"  Features: {len(FEAT_COLS_USE)}")

    # target = residual_fast
    # (A_clean - A_slow_hat) ที่ slow branch ยังทำนายผิด
    if "residual_fast" not in df_tr_full.columns:
        raise ValueError("ไม่มี residual_fast ใน CSV — รัน phase2 ก่อน")

    # ── Per-session val split (15% ท้าย) ──────────────────────
    train_dfs, val_dfs = [], []
    for lbl, grp in df_tr_full.groupby("label", sort=False):
        n   = len(grp)
        cut = int(n * (1 - VAL_FRAC))
        train_dfs.append(grp.iloc[:cut])
        val_dfs.append(grp.iloc[cut:])

    df_tr  = pd.concat(train_dfs).reset_index(drop=True)
    df_val = pd.concat(val_dfs).reset_index(drop=True)

    print(f"\n  Train: {len(df_tr):,}  Val: {len(df_val):,}  Test: {len(df_te):,}")
    print(f"  Train labels: {df_tr['label'].unique().tolist()}")
    print(f"  Test labels:  {df_te['label'].unique().tolist()}")

    # ── Arrays ────────────────────────────────────────────────
    def get_arrays(df):
        X          = df[FEAT_COLS_USE].values.astype(np.float32)
        y          = df["residual_fast"].values.astype(np.float32)
        A_clean    = df["A_clean"].values.astype(np.float64)
        A_slow_hat = df["A_slow_hat"].values.astype(np.float64)
        t          = df["t"].values.astype(np.float64)
        sid        = df["session_id"].values.astype(np.int32)
        return X, y, A_clean, A_slow_hat, t, sid

    X_tr,  y_tr,  A_clean_tr,  A_slow_tr,  t_tr,  sid_tr  = get_arrays(df_tr)
    X_val, y_val, A_clean_val, A_slow_val, t_val, sid_val = get_arrays(df_val)
    X_te,  y_te,  A_clean_te,  A_slow_te,  t_te,  sid_te  = get_arrays(df_te)

    # ── Normalize บน train ─────────────────────────────────────
    mu  = X_tr.mean(0).astype(np.float32)
    std = (X_tr.std(0) + EPS).astype(np.float32)
    X_tr_n  = (X_tr  - mu) / std
    X_val_n = (X_val - mu) / std
    X_te_n  = (X_te  - mu) / std

    # ── Datasets ──────────────────────────────────────────────
    tr_idx  = list(range(0, len(df_tr),  STEP))
    val_idx = list(range(len(df_val)))

    tr_ds  = FastDS(X_tr_n,  y_tr,  WIN, tr_idx,  sid_tr)
    val_ds = FastDS(X_val_n, y_val, WIN, val_idx, sid_val)
    tr_ld  = DataLoader(tr_ds,  BATCH, shuffle=True,  num_workers=0, pin_memory=True)
    val_ld = DataLoader(val_ds, 1024,  shuffle=False, num_workers=0)

    print(f"\n  Train samples: {len(tr_ds):,}  Val samples: {len(val_ds):,}")

    # ── Model ─────────────────────────────────────────────────
    model = FastGRU(len(FEAT_COLS_USE), hidden=64, n_layers=1, dropout=0.2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model: FastGRU  params={n_params:,}")

    opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, "min", factor=0.5, patience=8, min_lr=1e-5)
    mse   = nn.MSELoss()

    # ── Training loop ─────────────────────────────────────────
    best_val, best_state, wait = float("inf"), None, 0
    hist = {"train": [], "val": []}
    t0 = time.time()

    for ep in range(1, EPOCHS + 1):
        model.train()
        ep_loss, n = 0.0, 0
        for xb, yb in tr_ld:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = mse(pred, yb) + 0.005 * pred.abs().mean()   # MSE + L1 sparse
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

        if vl < best_val:
            best_val   = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  Early stop @ ep={ep}")
                break

        if ep % 10 == 0 or ep == 1:
            print(f"  ep={ep:3d}  train={ep_loss:.6f}  val={vl:.6f}  "
                  f"lr={opt.param_groups[0]['lr']:.2e}")

    elapsed = time.time() - t0
    print(f"\n  Training done: {elapsed:.0f}s  best_val={best_val:.6f}")
    model.load_state_dict(best_state)

    # ── Predict ───────────────────────────────────────────────
    fast_tr  = predict_all(model, X_tr_n,  WIN, device, sid_tr)
    fast_val = predict_all(model, X_val_n, WIN, device, sid_val)
    fast_te  = predict_all(model, X_te_n,  WIN, device, sid_te)

    A_hybrid_tr  = A_slow_tr  + fast_tr
    A_hybrid_val = A_slow_val + fast_val
    A_hybrid_te  = A_slow_te  + fast_te

    # ── Metrics ───────────────────────────────────────────────
    r2_slow = {
        "train": r2_score(A_clean_tr,  A_slow_tr),
        "val":   r2_score(A_clean_val, A_slow_val),
        "test":  r2_score(A_clean_te,  A_slow_te),
    }
    r2_fast = {
        "train": r2_score(y_tr,  fast_tr),
        "val":   r2_score(y_val, fast_val),
        "test":  r2_score(y_te,  fast_te),
    }
    r2_hybrid = {
        "train": r2_score(A_clean_tr,  A_hybrid_tr),
        "val":   r2_score(A_clean_val, A_hybrid_val),
        "test":  r2_score(A_clean_te,  A_hybrid_te),
    }
    rmse_te = float(np.sqrt(np.nanmean((A_clean_te - A_hybrid_te)**2)))

    print(f"\n  R²_slow:   train={r2_slow['train']:.4f}  val={r2_slow['val']:.4f}  test={r2_slow['test']:.4f}")
    print(f"  R²_fast:   train={r2_fast['train']:.4f}  val={r2_fast['val']:.4f}  test={r2_fast['test']:.4f}")
    print(f"  R²_hybrid: train={r2_hybrid['train']:.4f}  val={r2_hybrid['val']:.4f}  test={r2_hybrid['test']:.4f}")
    print(f"  RMSE_test  = {rmse_te:.5f} µm")

    # ── Per-session test R² ───────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  {'Label':<25} {'R²_slow':>9} {'R²_hybrid':>10}")
    print(f"  {'-'*50}")
    for lbl in df_te["label"].unique():
        m = df_te["label"].values == lbl
        r2s = r2_score(A_clean_te[m], A_slow_te[m])
        r2h = r2_score(A_clean_te[m], A_hybrid_te[m])
        arrow = "↑" if r2h > r2s else "↓"
        print(f"  {lbl:<25} {r2s:>9.4f} {r2h:>10.4f}  {arrow}")
    print(f"{'='*55}")

    # ── Save model ────────────────────────────────────────────
    torch.save({
        "model_state": best_state,
        "feat_cols":   FEAT_COLS_USE,
        "feat_mu":     mu.tolist(),
        "feat_std":    std.tolist(),
        "win":         WIN,
        "r2_hybrid":   r2_hybrid,
        "rmse_te":     rmse_te,
    }, os.path.join(OUT_DIR, "model_fast.pt"))

    # ── Save predictions ──────────────────────────────────────
    # Train+Val
    fast_full    = np.concatenate([fast_tr, fast_val])
    A_slow_full  = np.concatenate([A_slow_tr,  A_slow_val])
    A_clean_full = np.concatenate([A_clean_tr, A_clean_val])
    A_hybrid_full= np.concatenate([A_hybrid_tr, A_hybrid_val])
    t_full       = np.concatenate([t_tr, t_val])
    lbl_full     = pd.concat([df_tr["label"], df_val["label"]]).values
    split_full   = ["train"] * len(df_tr) + ["val"] * len(df_val)

    pd.DataFrame({
        "t": t_full, "label": lbl_full, "split": split_full,
        "A_clean": A_clean_full, "A_slow_hat": A_slow_full,
        "fast_pred": fast_full, "A_hybrid": A_hybrid_full,
        "residual_after_fast": A_clean_full - A_hybrid_full,
    }).to_csv(os.path.join(OUT_DIR, "predictions_fast_train.csv"), index=False)

    # Test
    pd.DataFrame({
        "t": t_te, "label": df_te["label"].values, "split": "test",
        "A_clean": A_clean_te, "A_slow_hat": A_slow_te,
        "fast_pred": fast_te, "A_hybrid": A_hybrid_te,
        "residual_after_fast": A_clean_te - A_hybrid_te,
    }).to_csv(os.path.join(OUT_DIR, "predictions_fast_test.csv"), index=False)

    # ── Plots ─────────────────────────────────────────────────
    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=False)

    # Training curve
    axes[0].plot(hist["train"], lw=1.5, color="#3498DB", label="train MSE")
    axes[0].plot(hist["val"],   lw=1.5, color="#E74C3C", label="val MSE")
    axes[0].set_ylabel("MSE"); axes[0].set_xlabel("Epoch")
    axes[0].set_title(f"Training Curve | best_val={best_val:.6f}  time={elapsed:.0f}s")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.25)

    # Train: A_clean vs A_slow vs A_hybrid
    axes[1].plot(t_tr, A_clean_tr,  lw=0.3, color="#3498DB", alpha=0.4, label="A_clean")
    axes[1].plot(t_tr, A_slow_tr,   lw=0.8, color="#F39C12", alpha=0.6, label="A_slow_hat")
    axes[1].plot(t_tr, A_hybrid_tr, lw=1.2, color="#2ECC71",            label="A_hybrid")
    axes[1].set_ylabel("Amplitude (µm)")
    axes[1].set_title(f"Train  R²_slow={r2_slow['train']:.4f}  R²_hybrid={r2_hybrid['train']:.4f}")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

    # Val
    axes[2].plot(t_val, A_clean_val,  lw=0.3, color="#3498DB", alpha=0.4, label="A_clean")
    axes[2].plot(t_val, A_slow_val,   lw=0.8, color="#F39C12", alpha=0.6, label="A_slow_hat")
    axes[2].plot(t_val, A_hybrid_val, lw=1.2, color="#F39C12",            label="A_hybrid")
    axes[2].set_ylabel("Amplitude (µm)")
    axes[2].set_title(f"Val  R²_slow={r2_slow['val']:.4f}  R²_hybrid={r2_hybrid['val']:.4f}")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25)

    # Test per session
    colors_te = plt.cm.tab10(np.linspace(0, 1, len(df_te["label"].unique())))
    for i, lbl in enumerate(df_te["label"].unique()):
        m = df_te["label"].values == lbl
        axes[3].plot(t_te[m], A_clean_te[m],  lw=0.4, color=colors_te[i], alpha=0.4)
        axes[3].plot(t_te[m], A_hybrid_te[m], lw=1.5, color=colors_te[i], label=lbl)
    axes[3].set_ylabel("Amplitude (µm)"); axes[3].set_xlabel("Time (s)")
    axes[3].set_title(f"Test  R²_slow={r2_slow['test']:.4f}  R²_hybrid={r2_hybrid['test']:.4f}  RMSE={rmse_te:.5f}")
    axes[3].legend(fontsize=7, ncol=3); axes[3].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_fast_prediction.png"), dpi=140)
    plt.close()

    # Meta
    with open(os.path.join(OUT_DIR, "meta.json"), "w") as f:
        json.dump({
            "feat_cols": FEAT_COLS_USE, "win": WIN,
            "epochs_run": len(hist["train"]), "time_s": round(elapsed, 1),
            "r2_slow": r2_slow, "r2_fast": r2_fast,
            "r2_hybrid": r2_hybrid, "rmse_te": rmse_te,
        }, f, indent=2)

    print(f"\n  ✅ Output: {OUT_DIR}")
    print(f"     model_fast.pt")
    print(f"     predictions_fast_train.csv")
    print(f"     predictions_fast_test.csv")
    print(f"     p2_fast_prediction.png")