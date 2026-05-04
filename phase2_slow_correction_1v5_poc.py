# ============================================================
# phase2_slow_correction_1v5_poc.py
# Proof of Concept: Physics-guided slow drift correction
# Within-file split on exp5_1.5V only
#
# Design decisions (locked):
#   - NO sweep file: fn_ref = f_drive_initial from fix
#   - NO Qm adaptive: use Qm_ref = nominal (fixed)
#   - C_hat = fitted from first 5s baseline (absorbs scale)
#   - target = log(A_clean / A_phys_ref)  <- slow correction
#   - A_phys_ref = C_hat * I_rms * G_res(f_drive, fn_ref, Qm_ref)
#   - Split: train=70%, val=15%, test=15% (chronological)
#
# Why log target?
#   A_hat = A_phys_ref * exp(delta_slow)
#   => delta_slow = log(A_clean / A_phys_ref)
#   => scale-free, additive in log space, no C needed at inference
#
# Architecture: GRU (small) or MLP for within-file first
#   - Start simple: if MLP achieves R2>0.8, GRU not needed
#   - Features: only slow-varying, sensorless at inference
#
# Success criterion: R2_amp > 0.8 on within-file test split
# ============================================================

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════
#  USER CONFIG — แก้ตรงนี้อย่างเดียว
# ══════════════════════════════════════════════════════════════

# Path ไปยัง merged_1k.csv ของ 1.5V (จาก phase1_batch_build)
CSV_PATH = r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_processed_Qm\phase1\data\merged_1k.csv"

# Output directory
OUT_DIR  = r"E:\raw_data\exp5(2026.3.27)\phase2_slow_poc"

# ── Physics reference (จาก fix file เท่านั้น — ไม่ใช้ sweep) ──
# fn_ref = f_drive ตอนเริ่ม fix (ค่าที่ตั้งตอนจูนให้ current สูงสุด)
FN_REF_HZ = 18_000.0   # Hz — f_drive ของ 1.5V fix file

# Qm_ref = nominal value จาก range ที่รู้จากการทดลอง
# (ไม่ต้องแม่น เพราะ C_hat จะ absorb scale difference)
QM_REF    = 41.0

# Baseline window สำหรับ fit C_hat (วินาที)
BASELINE_S = 5.0

# ── Model config ──
USE_GRU    = True       # True=GRU, False=MLP
WIN_SIZE   = 500        # samples (0.5s) สำหรับ GRU; MLP ใช้ point-wise
HIDDEN     = 32
N_LAYERS   = 1
DROPOUT    = 0.20
LR         = 3e-4
WEIGHT_DECAY = 1e-3
EPOCHS     = 300
PATIENCE   = 20
BATCH_SIZE = 512

# ── Split ratio (chronological) ──
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
# TEST_FRAC  = 0.15 (remainder)

# ── Loss weights ──
LAMBDA_SLOW = 1.0    # main: log(A_clean/A_phys_ref) prediction
LAMBDA_SM   = 0.02   # smoothness: penalize rapid changes in delta_slow

EPS = 1e-9

# ══════════════════════════════════════════════════════════════
#  PHYSICS
# ══════════════════════════════════════════════════════════════

def resonance_gain(f_drive, fn_res, Qm):
    """
    G_res = 1 / sqrt((r - 1/r)^2 * Qm^2 + 1)
    where r = f_drive / fn_res

    At resonance (f_drive = fn_res): r=1, G_res = 1
    Off-resonance: G_res < 1
    """
    r   = np.asarray(f_drive, dtype=np.float64) / fn_res
    den = np.sqrt((r - 1.0 / r)**2 * Qm**2 + 1.0)
    return 1.0 / (den + EPS)


def compute_A_phys_ref(I_rms, f_drive, fn_ref, Qm_ref, baseline_n):
    """
    A_phys_ref = C_hat * I_rms * G_res(f_drive, fn_ref, Qm_ref)

    C_hat fitted from first baseline_n samples so that
    mean(A_phys_ref[:baseline_n]) = mean(A_clean[:baseline_n])
    -> C_hat absorbs all unknown scale factors (NG, MLT, m1, etc.)
    -> No sweep file needed
    """
    G = resonance_gain(f_drive, fn_ref, Qm_ref)  # scalar (f_drive fixed)
    # unnormalized physics
    A_unnorm = I_rms * G   # shape (N,)
    return A_unnorm, float(G)


# ══════════════════════════════════════════════════════════════
#  FEATURES
# ══════════════════════════════════════════════════════════════

def build_features(df, fs=1000):
    """
    Features: slow-varying, sensorless at inference
    No Z_app/dZ_dt (voltage not from transducer terminal)
    No t_norm (not generalizable across sessions)
    """
    EPS_F = 1e-9
    I = df["I_rms"].values.astype(np.float64)
    P = df["PZT"].values.astype(np.float64)
    T = df["Tool_temp"].values.astype(np.float64)

    # Electrical slow trend
    I_mu30 = pd.Series(I).rolling(int(30*fs), min_periods=1).mean().to_numpy()

    # Cumulative thermal proxies (start from t=0, no warm-up needed)
    cum_I2 = np.cumsum(I**2) / fs
    cum_I2_norm = cum_I2 / (cum_I2[-1] + EPS_F)   # 0 -> 1

    cum_I = np.cumsum(I) / fs
    cum_I_norm  = cum_I  / (cum_I[-1]  + EPS_F)   # 0 -> 1

    # Temperature features (slow, meaningful)
    pzt_delta   = P - float(P[0])
    tool_delta  = T - float(T[0])
    dT_pzt_tool = P - T

    # pzt_vs_room (absolute loading) — use Room_temp if available
    if "pzt_vs_room" in df.columns:
        pzt_vs_room = df["pzt_vs_room"].values
    elif "Room_temp" in df.columns:
        room_ref = float(np.nanmean(df["Room_temp"].values[:int(5*fs)]))
        pzt_vs_room = P - room_ref
    else:
        pzt_vs_room = pzt_delta   # fallback

    feat = np.column_stack([
        I,              # current level
        I_mu30,         # 30s slow electrical trend
        cum_I2_norm,    # cumulative I² (heat proxy)
        cum_I_norm,     # cumulative I  (charge proxy)
        pzt_delta,      # PZT rise from start
        pzt_vs_room,    # absolute PZT above room
        tool_delta,     # tool temperature drift
        dT_pzt_tool,    # heat flow PZT → tool
    ]).astype(np.float32)

    feat_names = [
        "I_rms", "I_mu30", "cum_I2_norm", "cum_I_norm",
        "pzt_delta", "pzt_vs_room", "tool_delta", "dT_pzt_tool"
    ]
    return feat, feat_names


# ══════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════

class SlowDriftDataset(Dataset):
    """Sliding window dataset for GRU or point-wise for MLP."""
    def __init__(self, X, y, win, step=1, use_gru=True):
        self.X       = torch.tensor(X, dtype=torch.float32)
        self.y       = torch.tensor(y, dtype=torch.float32)
        self.win     = win
        self.use_gru = use_gru
        if use_gru:
            self.indices = list(range(win - 1, len(y), step))
        else:
            self.indices = list(range(len(y)))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        if self.use_gru:
            x = self.X[idx - self.win + 1: idx + 1]  # (win, n_feat)
        else:
            x = self.X[idx]  # (n_feat,)
        return x, self.y[idx]


# ══════════════════════════════════════════════════════════════
#  MODELS
# ══════════════════════════════════════════════════════════════

class SlowGRU(nn.Module):
    """Small GRU for slow drift correction."""
    def __init__(self, n_feat, hidden, n_layers, dropout):
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_feat, hidden_size=hidden,
            num_layers=n_layers, batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class SlowMLP(nn.Module):
    """MLP baseline for slow drift correction."""
    def __init__(self, n_feat, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_feat, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ══════════════════════════════════════════════════════════════
#  TRAINING
# ══════════════════════════════════════════════════════════════

def smoothness_loss(pred):
    """Penalize rapid changes in predicted delta_slow."""
    if len(pred) < 2:
        return torch.tensor(0.0, device=pred.device)
    return torch.mean((pred[1:] - pred[:-1])**2)


def train_model(model, train_ldr, val_ldr, device):
    opt    = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched  = torch.optim.lr_scheduler.ReduceLROnPlateau(
                 opt, mode="min", factor=0.5, patience=10, min_lr=1e-5)
    mse    = nn.MSELoss()

    best_val, best_state, wait = float("inf"), None, 0
    history = {"train": [], "val": [], "lr": []}

    for ep in range(1, EPOCHS + 1):
        # ── train ──
        model.train()
        ep_loss, n = 0.0, 0
        for xb, yb in train_ldr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = LAMBDA_SLOW * mse(pred, yb) + LAMBDA_SM * smoothness_loss(pred)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item() * len(xb); n += len(xb)
        ep_loss /= n

        # ── val ──
        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_ldr:
                xb, yb = xb.to(device), yb.to(device)
                vl += mse(model(xb), yb).item() * len(xb); vn += len(xb)
        vl /= vn

        sched.step(vl)
        lr_now = opt.param_groups[0]["lr"]
        history["train"].append(ep_loss)
        history["val"].append(vl)
        history["lr"].append(lr_now)

        if vl < best_val:
            best_val   = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"    Early stop @ ep={ep}  best_val={best_val:.6f}")
                break

        if ep % 20 == 0:
            print(f"    ep={ep:>4}  train={ep_loss:.6f}  val={vl:.6f}  lr={lr_now:.2e}")

    model.load_state_dict(best_state)
    return history


# ══════════════════════════════════════════════════════════════
#  EVALUATION
# ══════════════════════════════════════════════════════════════

def predict_full(model, X_norm, win, use_gru, device):
    """Predict full sequence (stride=1)."""
    ds  = SlowDriftDataset(X_norm, np.zeros(len(X_norm)), win, step=1, use_gru=use_gru)
    ldr = DataLoader(ds, batch_size=2048, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for xb, _ in ldr:
            preds.append(model(xb.to(device)).cpu().numpy())
    y_pred = np.full(len(X_norm), np.nan)
    offset = win - 1 if use_gru else 0
    y_pred[offset:] = np.concatenate(preds)
    # fill warmup with first valid value
    if offset > 0:
        y_pred[:offset] = y_pred[offset]
    return y_pred


def r2(yt, yp):
    mask = ~np.isnan(yp)
    yt, yp = yt[mask], yp[mask]
    return float(1.0 - np.sum((yt - yp)**2) / (np.sum((yt - yt.mean())**2) + EPS))


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Phase 2 — Slow Correction PoC  |  1.5V within-file")
    print(f"  Device: {device}")
    print(f"  Model: {'GRU' if USE_GRU else 'MLP'}")
    print(f"{'='*60}")

    # ── 1. Load ──────────────────────────────────────────────
    df  = pd.read_csv(CSV_PATH)
    N   = len(df)
    FS  = 1000
    t   = df["t"].values.astype(np.float64)
    A_clean = df["A_clean"].values.astype(np.float64)
    I_rms   = df["I_rms"].values.astype(np.float64)

    print(f"\n[Load]  N={N:,}  duration={t[-1]:.1f}s")
    print(f"        A_clean: mean={A_clean.mean():.4f}  std={A_clean.std():.4f}")

    # ── 2. A_phys_ref ────────────────────────────────────────
    # fn_ref = f_drive (fix file) — NO sweep
    # f_drive is constant throughout session
    f_drive = FN_REF_HZ
    fn_ref  = FN_REF_HZ

    G_scalar = float(resonance_gain(f_drive, fn_ref, QM_REF))
    A_unnorm, _ = compute_A_phys_ref(I_rms, f_drive, fn_ref, QM_REF,
                                     baseline_n=int(BASELINE_S * FS))

    # Fit C_hat: align A_phys_ref to A_clean in first BASELINE_S seconds
    n_base  = int(BASELINE_S * FS)
    C_hat   = float(np.mean(A_clean[:n_base]) / (np.mean(A_unnorm[:n_base]) + EPS))
    A_phys_ref = C_hat * A_unnorm

    print(f"\n[Physics ref]")
    print(f"  fn_ref   = {fn_ref:.0f} Hz  (= f_drive, no sweep)")
    print(f"  Qm_ref   = {QM_REF}")
    print(f"  G_scalar = {G_scalar:.6f}  (at f_drive=fn_ref → 1.0 always)")
    print(f"  C_hat    = {C_hat:.6f}  (fitted from first {BASELINE_S}s)")
    print(f"  A_phys_ref: mean={A_phys_ref.mean():.4f}  std={A_phys_ref.std():.4f}")

    # NOTE: When f_drive = fn_ref exactly, G_res = 1 for all t
    # So A_phys_ref = C_hat * I_rms  (pure I proportionality)
    # The slow model learns: log(A_clean / A_phys_ref) = log(A_clean / (C_hat*I_rms))
    # This is the residual that physics (I proportionality) can't explain
    print(f"\n  Note: f_drive=fn_ref → G_res=1 → A_phys_ref = C_hat × I_rms")
    print(f"  target = log(A_clean / A_phys_ref) = deviation from I-proportionality")

    # ── 3. Target ────────────────────────────────────────────
    y_slow = np.log(A_clean / (A_phys_ref + EPS))

    print(f"\n[Target: log(A_clean/A_phys_ref)]")
    print(f"  mean={y_slow.mean():.5f}  std={y_slow.std():.5f}")
    print(f"  range=[{y_slow.min():.4f}, {y_slow.max():.4f}]")

    # ── 4. Features ──────────────────────────────────────────
    X, feat_names = build_features(df, fs=FS)
    n_feat = X.shape[1]
    print(f"\n[Features]  {n_feat} total:")
    for fn in feat_names:
        print(f"  {fn}")

    # ── 5. Chronological split ───────────────────────────────
    n_train = int(N * TRAIN_FRAC)
    n_val   = int(N * VAL_FRAC)
    n_test  = N - n_train - n_val

    idx_tr  = slice(0,       n_train)
    idx_val = slice(n_train, n_train + n_val)
    idx_te  = slice(n_train + n_val, N)

    print(f"\n[Split]  N={N:,}")
    print(f"  train: 0 → {n_train:,}  ({t[n_train-1]:.1f}s)")
    print(f"  val:   {n_train:,} → {n_train+n_val:,}  ({t[n_train+n_val-1]:.1f}s)")
    print(f"  test:  {n_train+n_val:,} → {N:,}  (end {t[-1]:.1f}s)")

    # Normalize on train only
    X_tr_raw = X[idx_tr]
    mu  = X_tr_raw.mean(0).astype(np.float32)
    std = (X_tr_raw.std(0) + EPS).astype(np.float32)
    X_norm = (X - mu) / std

    print(f"\n[Norm]  fitted on train")
    for i, fn in enumerate(feat_names):
        print(f"  {fn:<18}  mu={mu[i]:>10.4f}  std={std[i]:>10.4f}")

    # Datasets
    win = WIN_SIZE if USE_GRU else 1
    tr_ds  = SlowDriftDataset(X_norm[idx_tr],  y_slow[idx_tr],  win, step=5,  use_gru=USE_GRU)
    val_ds = SlowDriftDataset(X_norm[idx_val], y_slow[idx_val], win, step=1,  use_gru=USE_GRU)
    te_ds  = SlowDriftDataset(X_norm[idx_te],  y_slow[idx_te],  win, step=1,  use_gru=USE_GRU)

    tr_ldr  = DataLoader(tr_ds,  batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ldr = DataLoader(val_ds, batch_size=2048,       shuffle=False, num_workers=0)

    print(f"\n[Data]  train_windows={len(tr_ds):,}  val={len(val_ds):,}  test={len(te_ds):,}")

    # ── 6. Model ─────────────────────────────────────────────
    if USE_GRU:
        model = SlowGRU(n_feat, HIDDEN, N_LAYERS, DROPOUT).to(device)
    else:
        model = SlowMLP(n_feat, HIDDEN, DROPOUT).to(device)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"\n[Model]  {'GRU' if USE_GRU else 'MLP'}  params={n_p}")

    # ── 7. Train ─────────────────────────────────────────────
    print("\n[Train]")
    history = train_model(model, tr_ldr, val_ldr, device)

    # Save model
    torch.save({
        "model_state": model.state_dict(),
        "feat_names":  feat_names,
        "feat_mu":     mu.tolist(),
        "feat_std":    std.tolist(),
        "use_gru":     USE_GRU,
        "win_size":    win,
        "C_hat":       C_hat,
        "fn_ref":      fn_ref,
        "Qm_ref":      QM_REF,
        "n_feat":      n_feat,
        "hidden":      HIDDEN,
        "n_layers":    N_LAYERS if USE_GRU else 0,
    }, os.path.join(OUT_DIR, "slow_model.pt"))

    # ── 8. Predict full sequence ──────────────────────────────
    delta_pred_full = predict_full(model, X_norm, win, USE_GRU, device)
    A_slow_hat = A_phys_ref * np.exp(delta_pred_full)

    # Ground truth delta
    delta_true = y_slow  # = log(A_clean / A_phys_ref)

    # ── 9. Metrics per split ──────────────────────────────────
    def split_metrics(name, sl):
        dt = delta_true[sl];  dp = delta_pred_full[sl]
        ac = A_clean[sl];     ah = A_slow_hat[sl]
        r2_d = r2(dt, dp)
        r2_a = r2(ac, ah)
        rmse_a = float(np.sqrt(np.nanmean((ac - ah)**2)))
        rel_err = float(np.nanmean(np.abs(ac - ah) / (ac + EPS)) * 100)
        print(f"  {name:<6}  R2_delta={r2_d:>7.4f}  "
              f"R2_amp={r2_a:>7.4f}  RMSE_amp={rmse_a:.5f}  rel%={rel_err:.2f}%")
        return r2_d, r2_a, rmse_a

    print("\n[Eval]")
    print(f"  {'Split':<6}  {'R2_delta':>9}  {'R2_amp':>8}  {'RMSE_amp':>10}  {'rel%':>6}")
    print(f"  {'-'*55}")
    r2d_tr,  r2a_tr,  _ = split_metrics("train", idx_tr)
    r2d_val, r2a_val, _ = split_metrics("val",   idx_val)
    r2d_te,  r2a_te,  _ = split_metrics("test",  idx_te)

    # Save meta
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({
            "R2_delta": {"train": r2d_tr, "val": r2d_val, "test": r2d_te},
            "R2_amp":   {"train": r2a_tr, "val": r2a_val, "test": r2a_te},
            "C_hat": C_hat, "fn_ref": fn_ref, "Qm_ref": QM_REF,
            "model": "GRU" if USE_GRU else "MLP",
        }, f, indent=2)

    # Save predictions (for fast residual model later)
    df_out = pd.DataFrame({
        "t":           t.astype(np.float32),
        "A_clean":     A_clean.astype(np.float32),
        "A_phys_ref":  A_phys_ref.astype(np.float32),
        "delta_true":  delta_true.astype(np.float32),
        "delta_pred":  delta_pred_full.astype(np.float32),
        "A_slow_hat":  A_slow_hat.astype(np.float32),
        "residual_fast": (A_clean - A_slow_hat).astype(np.float32),  # for phase 3
    })
    df_out.to_csv(os.path.join(OUT_DIR, "predictions_1v5.csv"), index=False)

    # ── 10. Plots ────────────────────────────────────────────
    split_colors = {
        "train": ("#2ECC71", slice(0, n_train)),
        "val":   ("#F39C12", slice(n_train, n_train+n_val)),
        "test":  ("#E74C3C", slice(n_train+n_val, N)),
    }

    # Plot 1: Training curve
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(history["train"], lw=1.2, color="#3498DB", label="train loss")
    ax1.plot(history["val"],   lw=1.2, color="#E74C3C", label="val loss")
    ax1.set_ylabel("Loss"); ax1.legend(); ax1.grid(True, alpha=0.25)
    ax1.set_title("Slow Correction PoC — Training Curve")
    ax2.semilogy(history["lr"], lw=1.0, color="#2ECC71")
    ax2.set_ylabel("LR (log)"); ax2.set_xlabel("Epoch")
    ax2.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_training_curve.png"), dpi=150)
    plt.close()

    # Plot 2: Full prediction — 3 rows
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # Row 1: A_clean vs A_phys_ref vs A_slow_hat
    axes[0].plot(t, A_clean,    lw=0.8, color="#3498DB", label="A_clean (target)", alpha=0.9)
    axes[0].plot(t, A_phys_ref, lw=1.0, color="#95A5A6", ls="--", label="A_phys_ref (C×I_rms)", alpha=0.7)
    axes[0].plot(t, A_slow_hat, lw=1.2, color="#E74C3C", label="A_slow_hat (corrected)")
    # shade splits
    for name, (col, sl) in split_colors.items():
        axes[0].axvspan(t[sl.start], t[min(sl.stop, N) - 1], alpha=0.07, color=col, label=name)
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title(f"1.5V within-file PoC  |  "
                      f"R²_amp: train={r2a_tr:.3f}  val={r2a_val:.3f}  test={r2a_te:.3f}")
    axes[0].legend(fontsize=8, ncol=3); axes[0].grid(True, alpha=0.25)

    # Row 2: delta (log correction)
    axes[1].plot(t, delta_true, lw=0.8, color="#3498DB", label="delta true = log(A_clean/A_phys_ref)", alpha=0.9)
    axes[1].plot(t, delta_pred_full, lw=1.2, color="#E74C3C", ls="--", label="delta pred (GRU/MLP)")
    axes[1].axhline(0, color="k", lw=0.5, ls="--")
    axes[1].set_ylabel("log(A_clean / A_phys_ref)")
    axes[1].set_title(f"R²_delta: train={r2d_tr:.3f}  val={r2d_val:.3f}  test={r2d_te:.3f}")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

    # Row 3: fast residual (for phase 3 planning)
    fast_res = A_clean - A_slow_hat
    axes[2].plot(t, fast_res, lw=0.6, color="#9B59B6", alpha=0.8,
                 label=f"fast residual  std={fast_res.std():.5f}")
    axes[2].axhline(0, color="k", lw=0.5, ls="--")
    for name, (col, sl) in split_colors.items():
        axes[2].axvspan(t[sl.start], t[min(sl.stop, N)-1], alpha=0.07, color=col)
    axes[2].set_ylabel("A_clean − A_slow_hat (µm)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title("Fast residual — input for Phase 3 fast model")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p1_prediction_full.png"), dpi=150)
    plt.close()

    # Plot 3: Zoom each split separately
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    for ax, (name, (col, sl)) in zip(axes, split_colors.items()):
        t_sl = t[sl]; ac_sl = A_clean[sl]; ah_sl = A_slow_hat[sl]
        r2v = {"train": r2a_tr, "val": r2a_val, "test": r2a_te}[name]
        ax.plot(t_sl, ac_sl, lw=0.9, color="#3498DB", label="A_clean", alpha=0.9)
        ax.plot(t_sl, ah_sl, lw=1.2, color=col,       label="A_slow_hat")
        ax.set_title(f"{name.upper()}  R²={r2v:.3f}")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (µm)")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.25)
    plt.suptitle("Slow Correction PoC — Per-split zoom", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_split_zoom.png"), dpi=150)
    plt.close()

    # Plot 4: Training curve + fast residual check
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].hist(fast_res, bins=100, color="#9B59B6", alpha=0.7, edgecolor="none")
    axes[0].axvline(0, color="k", lw=0.8, ls="--")
    axes[0].set_ylabel("Count"); axes[0].set_xlabel("Residual (µm)")
    axes[0].set_title(f"Fast residual distribution  "
                      f"mean={fast_res.mean():.5f}  std={fast_res.std():.5f}")
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(t, np.abs(fast_res), lw=0.5, color="#9B59B6", alpha=0.7)
    for name, (col, sl) in split_colors.items():
        axes[1].axvspan(t[sl.start], t[min(sl.stop,N)-1], alpha=0.1, color=col, label=name)
    axes[1].set_ylabel("|residual| (µm)"); axes[1].set_xlabel("Time (s)")
    axes[1].set_title("Absolute fast residual over time")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p3_residual_analysis.png"), dpi=150)
    plt.close()

    # ── 11. Summary ──────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  Model   : {'GRU' if USE_GRU else 'MLP'}  hidden={HIDDEN}  params={n_p}")
    print(f"  A_phys  : C_hat={C_hat:.5f}  fn_ref={fn_ref:.0f}Hz  Qm_ref={QM_REF}")
    print(f"  R2_amp  : train={r2a_tr:.4f}  val={r2a_val:.4f}  test={r2a_te:.4f}")
    print(f"  R2_delta: train={r2d_tr:.4f}  val={r2d_val:.4f}  test={r2d_te:.4f}")
    print(f"\n  Success criterion: R2_amp test > 0.8")
    if r2a_te > 0.8:
        print(f"  ✅ PASSED — proceed to Phase 3 fast residual model")
        print(f"     Use: predictions_1v5.csv -> column 'residual_fast'")
    elif r2a_te > 0.5:
        print(f"  ⚠️  Partial — check p1_prediction_full.png for drift pattern")
        print(f"     If residual has slow trend remaining: tune LAMBDA_SM or features")
        print(f"     If residual looks fast/random: proceed to Phase 3")
    else:
        print(f"  ❌ Not yet — check if target has usable pattern:")
        print(f"     1. Plot A_clean vs t: is there clear slow trend?")
        print(f"     2. Check C_hat: is A_phys_ref tracking I_rms properly?")
        print(f"     3. Check feature correlations with delta_true")
    print(f"\n  Outputs: {OUT_DIR}")
    print(f"    slow_model.pt            model weights")
    print(f"    predictions_1v5.csv      includes residual_fast for phase 3")
    print(f"    p0_training_curve.png")
    print(f"    p1_prediction_full.png   main diagnostic plot")
    print(f"    p2_split_zoom.png        per-split detail")
    print(f"    p3_residual_analysis.png fast residual check")
    print(f"{'='*60}\n")