# ============================================================
# phase2_slow_v2_with_phase.py
# Slow Correction Model — v2 with Phase Feature
#
# Changes from v1 (phase2_slow_correction_1v5_poc.py):
#   1. เพิ่ม phase_sin, phase_cos, phase_mu30 เข้า FEAT_COLS
#      corr(phase_mu30, A_clean) = -0.912 → feature ที่ดีที่สุด
#   2. TRAIN_FRAC=0.80 (เพิ่มจาก 0.70) เพื่อให้โมเดลเห็น
#      thermal state ช่วงปลาย session ด้วย
#   3. Smooth delta_pred ด้วย EMA ก่อน compute A_slow_hat
#      เพื่อให้ slow branch เป็นเส้นเนียน ไม่ noisy
#
# Physics rationale ของ phase:
#   ที่ resonance:  phase(V,I) ≈ 0°
#   เมื่อ thermal drift → fn shift → phase เพิ่มขึ้น
#   corr(phase, A_clean) = -0.912 → บอก detuning ได้โดยตรง
#   I_rms เพียงอย่างเดียวบอกได้แค่ "กระแสเปลี่ยน" ไม่รู้สาเหตุ
#   phase + I_rms บอกได้ว่า "detune เพราะ thermal" vs "load เปลี่ยน"
#
# Data requirement:
#   merged_1k.csv ต้องมี columns:
#     phase_VI, phase_sin, phase_cos, phase_mu30
#   (จาก phase0_add_phase.py)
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
#  CONFIG
# ══════════════════════════════════════════════════════════════

CSV_PATH = r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_processed_Qm\phase1\data\merged_1k.csv"
OUT_DIR  = r"E:\raw_data\exp5(2026.3.27)\phase2_slow_v2_phase"

FN_REF_HZ  = 18_000.0
QM_REF     = 41.0
BASELINE_S = 5.0

# ── Model ──
USE_GRU    = True
WIN_SIZE   = 500
HIDDEN     = 32
N_LAYERS   = 1
DROPOUT    = 0.20
LR         = 3e-4
WEIGHT_DECAY = 1e-3
EPOCHS     = 300
PATIENCE   = 25
BATCH_SIZE = 512

# ── Split (เพิ่ม train เป็น 80%) ──
TRAIN_FRAC = 0.80   # v1=0.70 → v2=0.80: train เห็น thermal saturation ด้วย
VAL_FRAC   = 0.10
# TEST_FRAC  = 0.10

# ── Loss ──
LAMBDA_SLOW = 1.0
LAMBDA_SM   = 0.05   # เพิ่มจาก 0.02 เพื่อให้ slow output เนียนขึ้น

# ── Post-processing: smooth delta_pred ──
# EMA ใช้หลัง predict เพื่อให้ A_slow_hat เป็น smooth trend
# ไม่กระทบ training เลย — แค่ smooth output ก่อน evaluate
SMOOTH_TAU_S = 2.0   # วินาที (EMA time constant)
FS = 1000

EPS = 1e-9

# ══════════════════════════════════════════════════════════════
#  PHYSICS
# ══════════════════════════════════════════════════════════════

def resonance_gain(f_drive, fn_res, Qm):
    r   = float(f_drive) / fn_res
    den = np.sqrt((r - 1.0/r)**2 * Qm**2 + 1.0)
    return 1.0 / (den + EPS)


def smooth_ema(x, tau_s, fs):
    """EMA smoother: alpha = 1 - exp(-1/(tau_s * fs))"""
    alpha = 1.0 - np.exp(-1.0 / (tau_s * fs))
    out   = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i-1]
    return out

# ══════════════════════════════════════════════════════════════
#  FEATURES
# ══════════════════════════════════════════════════════════════

def build_features(df, fs=1000):
    """
    Feature set v2: เพิ่ม phase features
    ทุก feature เป็น sensorless ที่ inference time ยกเว้น PZT/Tool
    phase_sin, phase_cos: circular encoding ของ V-I phase
    phase_mu30: slow trend ของ phase — corr=-0.912 กับ A_clean
    """
    EPS_F = 1e-9
    I = df["I_rms"].values.astype(np.float64)
    P = df["PZT"].values.astype(np.float64)
    T = df["Tool_temp"].values.astype(np.float64)

    # Electrical
    I_mu30      = pd.Series(I).rolling(int(30*fs), min_periods=1).mean().to_numpy()
    cum_I2      = np.cumsum(I**2) / fs
    cum_I2_norm = cum_I2 / (cum_I2[-1] + EPS_F)
    cum_I       = np.cumsum(I) / fs
    cum_I_norm  = cum_I  / (cum_I[-1]  + EPS_F)

    # Thermal
    pzt_delta   = P - float(P[0])
    tool_delta  = T - float(T[0])
    dT_pzt_tool = P - T
    if "pzt_vs_room" in df.columns:
        pzt_vs_room = df["pzt_vs_room"].values
    elif "Room_temp" in df.columns:
        room_ref    = float(np.nanmean(df["Room_temp"].values[:int(5*fs)]))
        pzt_vs_room = P - room_ref
    else:
        pzt_vs_room = pzt_delta

    # Phase features (จาก phase0_add_phase.py)
    has_phase = all(c in df.columns for c in ["phase_sin", "phase_cos", "phase_mu30"])
    if has_phase:
        sin_phase  = df["phase_sin"].values.astype(np.float64)
        cos_phase  = df["phase_cos"].values.astype(np.float64)
        phase_mu30 = df["phase_mu30"].values.astype(np.float64)
        print(f"  ✅ Phase features loaded  "
              f"sin_range=[{sin_phase.min():.3f},{sin_phase.max():.3f}]  "
              f"phase_mu30_range=[{np.degrees(phase_mu30.min()):.1f}°,"
              f"{np.degrees(phase_mu30.max()):.1f}°]")
    else:
        print(f"  ⚠️  Phase columns not found — using zeros")
        print(f"      Run phase0_add_phase.py first")
        N = len(df)
        sin_phase  = np.zeros(N)
        cos_phase  = np.ones(N)    # cos(0) = 1 = at resonance
        phase_mu30 = np.zeros(N)

    feat = np.column_stack([
        # Electrical (4)
        I,
        I_mu30,
        cum_I2_norm,
        cum_I_norm,
        # Thermal (4)
        pzt_delta,
        pzt_vs_room,
        tool_delta,
        dT_pzt_tool,
        # Phase — resonance detuning indicator (3) ← NEW
        sin_phase,     # sin(phi): sensitive ใกล้ phi=0 (ที่ resonance)
        cos_phase,     # cos(phi): sensitive ตอน phi ใหญ่
        phase_mu30,    # slow drift ของ phase — corr=-0.912 กับ A_clean
    ]).astype(np.float32)

    feat_names = [
        "I_rms", "I_mu30", "cum_I2_norm", "cum_I_norm",
        "pzt_delta", "pzt_vs_room", "tool_delta", "dT_pzt_tool",
        "sin_phase", "cos_phase", "phase_mu30",   # ← NEW
    ]
    return feat, feat_names

# ══════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════

class SlowDriftDataset(Dataset):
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
            x = self.X[idx - self.win + 1: idx + 1]
        else:
            x = self.X[idx]
        return x, self.y[idx]

# ══════════════════════════════════════════════════════════════
#  MODELS
# ══════════════════════════════════════════════════════════════

class SlowGRU(nn.Module):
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

# ══════════════════════════════════════════════════════════════
#  TRAINING
# ══════════════════════════════════════════════════════════════

def smoothness_loss(pred):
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
    if offset > 0:
        y_pred[:offset] = y_pred[offset]
    return y_pred


def r2(yt, yp):
    mask = ~np.isnan(yp)
    yt, yp = yt[mask], yp[mask]
    ss_res = np.sum((yt - yp)**2)
    ss_tot = np.sum((yt - yt.mean())**2)
    return float(1.0 - ss_res / (ss_tot + EPS))

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"  Slow Correction v2 — with Phase Feature")
    print(f"  Device: {device}  |  train={TRAIN_FRAC*100:.0f}%")
    print(f"{'='*60}")

    # ── 1. Load ──────────────────────────────────────────────
    df      = pd.read_csv(CSV_PATH)
    N       = len(df)
    t       = df["t"].values.astype(np.float64)
    A_clean = df["A_clean"].values.astype(np.float64)
    I_rms   = df["I_rms"].values.astype(np.float64)
    print(f"\n[Load]  N={N:,}  duration={t[-1]:.1f}s")

    # ── 2. A_phys_ref (ไม่ใช้ sweep) ────────────────────────
    G_scalar   = float(resonance_gain(FN_REF_HZ, FN_REF_HZ, QM_REF))  # = 1.0
    A_unnorm   = I_rms * G_scalar   # = I_rms (G=1 when f_drive=fn_ref)
    n_base     = int(BASELINE_S * FS)
    C_hat      = float(np.mean(A_clean[:n_base]) / (np.mean(A_unnorm[:n_base]) + EPS))
    A_phys_ref = C_hat * A_unnorm

    print(f"\n[Physics]  C_hat={C_hat:.5f}  G_scalar={G_scalar:.4f}  "
          f"(f_drive=fn_ref → G=1)")

    # ── 3. Target ────────────────────────────────────────────
    y_slow = np.log(A_clean / (A_phys_ref + EPS))
    print(f"[Target]  mean={y_slow.mean():.5f}  std={y_slow.std():.5f}  "
          f"range=[{y_slow.min():.4f},{y_slow.max():.4f}]")

    # ── 4. Features ──────────────────────────────────────────
    print(f"\n[Features]")
    X, feat_names = build_features(df, fs=FS)
    n_feat = X.shape[1]
    print(f"  Total: {n_feat} features")
    for fn in feat_names:
        marker = " ← NEW" if fn in ["sin_phase", "cos_phase", "phase_mu30"] else ""
        print(f"    {fn}{marker}")

    # ── 5. Split ─────────────────────────────────────────────
    n_train = int(N * TRAIN_FRAC)
    n_val   = int(N * VAL_FRAC)
    n_test  = N - n_train - n_val

    idx_tr  = slice(0,       n_train)
    idx_val = slice(n_train, n_train + n_val)
    idx_te  = slice(n_train + n_val, N)

    print(f"\n[Split]")
    print(f"  train: 0 → {t[n_train-1]:.1f}s  ({n_train:,} samples)")
    print(f"  val:   {t[n_train]:.1f}s → {t[n_train+n_val-1]:.1f}s  ({n_val:,} samples)")
    print(f"  test:  {t[n_train+n_val]:.1f}s → {t[-1]:.1f}s  ({n_test:,} samples)")

    # Normalize on train
    mu  = X[idx_tr].mean(0).astype(np.float32)
    std = (X[idx_tr].std(0) + EPS).astype(np.float32)
    X_norm = (X - mu) / std
    print(f"\n[Norm]  fitted on train")
    for i, fn in enumerate(feat_names):
        print(f"  {fn:<18}  mu={mu[i]:>10.4f}  std={std[i]:>10.4f}")

    # ── 6. Datasets ──────────────────────────────────────────
    win = WIN_SIZE if USE_GRU else 1
    tr_ds  = SlowDriftDataset(X_norm[idx_tr],  y_slow[idx_tr],  win, step=5,  use_gru=USE_GRU)
    val_ds = SlowDriftDataset(X_norm[idx_val], y_slow[idx_val], win, step=1,  use_gru=USE_GRU)
    tr_ldr  = DataLoader(tr_ds,  batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ldr = DataLoader(val_ds, batch_size=2048,       shuffle=False, num_workers=0)
    print(f"\n[Data]  train_windows={len(tr_ds):,}  val={len(val_ds):,}  test={n_test:,}")

    # ── 7. Model ─────────────────────────────────────────────
    model = SlowGRU(n_feat, HIDDEN, N_LAYERS, DROPOUT).to(device)
    n_p   = sum(p.numel() for p in model.parameters())
    print(f"\n[Model]  GRU hidden={HIDDEN}×{N_LAYERS}  params={n_p}")

    # ── 8. Train ─────────────────────────────────────────────
    print("\n[Train]")
    history = train_model(model, tr_ldr, val_ldr, device)

    torch.save({
        "model_state": model.state_dict(),
        "feat_names":  feat_names,
        "feat_mu":     mu.tolist(),
        "feat_std":    std.tolist(),
        "use_gru":     USE_GRU,
        "win_size":    win,
        "C_hat":       C_hat,
        "fn_ref":      FN_REF_HZ,
        "Qm_ref":      QM_REF,
        "n_feat":      n_feat,
    }, os.path.join(OUT_DIR, "slow_model_v2.pt"))

    # ── 9. Predict & smooth ──────────────────────────────────
    delta_pred_raw = predict_full(model, X_norm, win, USE_GRU, device)

    # EMA smooth: slow branch ควรเป็น trend ไม่ใช่ noisy
    delta_pred = smooth_ema(delta_pred_raw, SMOOTH_TAU_S, FS)

    A_slow_hat = A_phys_ref * np.exp(delta_pred)
    delta_true = y_slow

    # ── 10. Metrics ──────────────────────────────────────────
    def metrics(name, sl):
        dt = delta_true[sl]; dp = delta_pred[sl]
        ac = A_clean[sl];    ah = A_slow_hat[sl]
        r2d = r2(dt, dp)
        r2a = r2(ac, ah)
        rmse_a  = float(np.sqrt(np.nanmean((ac - ah)**2)))
        rel_err = float(np.nanmean(np.abs(ac - ah) / (ac + EPS)) * 100)
        print(f"  {name:<6}  R2_delta={r2d:>7.4f}  R2_amp={r2a:>7.4f}  "
              f"RMSE_amp={rmse_a:.5f}  rel%={rel_err:.2f}%")
        return r2d, r2a, rmse_a

    print(f"\n[Eval]  (after EMA smooth tau={SMOOTH_TAU_S}s)")
    print(f"  {'Split':<6}  {'R2_delta':>9}  {'R2_amp':>8}  {'RMSE_amp':>10}  {'rel%':>6}")
    print(f"  {'-'*55}")
    r2d_tr,  r2a_tr,  _  = metrics("train", idx_tr)
    r2d_val, r2a_val, _  = metrics("val",   idx_val)
    r2d_te,  r2a_te,  _  = metrics("test",  idx_te)

    # Save results
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({
            "R2_delta": {"train": r2d_tr, "val": r2d_val, "test": r2d_te},
            "R2_amp":   {"train": r2a_tr, "val": r2a_val, "test": r2a_te},
            "feat_names": feat_names, "C_hat": C_hat,
            "smooth_tau_s": SMOOTH_TAU_S, "train_frac": TRAIN_FRAC,
        }, f, indent=2)

    # Save predictions (for fast residual)
    df_out = pd.DataFrame({
        "t":             t.astype(np.float32),
        "A_clean":       A_clean.astype(np.float32),
        "A_phys_ref":    A_phys_ref.astype(np.float32),
        "delta_true":    delta_true.astype(np.float32),
        "delta_pred_raw":delta_pred_raw.astype(np.float32),
        "delta_pred":    delta_pred.astype(np.float32),
        "A_slow_hat":    A_slow_hat.astype(np.float32),
        "residual_fast": (A_clean - A_slow_hat).astype(np.float32),
    })
    df_out.to_csv(os.path.join(OUT_DIR, "predictions_v2.csv"), index=False)

    # ── 11. Plots ────────────────────────────────────────────
    split_colors = {
        "train": ("#2ECC71", idx_tr),
        "val":   ("#F39C12", idx_val),
        "test":  ("#E74C3C", idx_te),
    }

    # Plot 0: Training curve
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(history["train"], lw=1.2, color="#3498DB", label="train")
    ax1.plot(history["val"],   lw=1.2, color="#E74C3C", label="val")
    ax1.set_ylabel("Loss"); ax1.legend(); ax1.grid(True, alpha=0.25)
    ax1.set_title("Slow v2 (+ Phase) — Training Curve")
    ax2.semilogy(history["lr"], lw=1.0, color="#2ECC71")
    ax2.set_ylabel("LR"); ax2.set_xlabel("Epoch"); ax2.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_training_curve.png"), dpi=150)
    plt.close()

    # Plot 1: Full prediction (4 rows)
    fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=True)

    # Row 0: Amplitude
    axes[0].plot(t, A_clean,    lw=0.8, color="#3498DB", alpha=0.9, label="A_clean")
    axes[0].plot(t, A_phys_ref, lw=0.8, color="#95A5A6", ls="--",  label="A_phys_ref (C×I_rms)", alpha=0.6)
    axes[0].plot(t, A_slow_hat, lw=1.5, color="#E74C3C",           label="A_slow_hat (v2+phase)")
    for name, (col, sl) in split_colors.items():
        s, e = sl.start, min(sl.stop, N)
        axes[0].axvspan(t[s], t[e-1], alpha=0.07, color=col, label=name)
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title(f"Slow v2 + Phase  |  "
                      f"R²_amp: train={r2a_tr:.3f}  val={r2a_val:.3f}  test={r2a_te:.3f}")
    axes[0].legend(fontsize=8, ncol=3); axes[0].grid(True, alpha=0.25)

    # Row 1: delta (log correction)
    axes[1].plot(t, delta_true,    lw=0.6, color="#3498DB", alpha=0.7, label="delta true")
    axes[1].plot(t, delta_pred_raw,lw=0.8, color="#E5C07B", alpha=0.6, label="delta raw")
    axes[1].plot(t, delta_pred,    lw=1.5, color="#E74C3C", label=f"delta smooth (EMA τ={SMOOTH_TAU_S}s)")
    axes[1].axhline(0, color="k", lw=0.5, ls="--")
    axes[1].set_ylabel("log(A_clean / A_phys_ref)")
    axes[1].set_title(f"R²_delta: train={r2d_tr:.3f}  val={r2d_val:.3f}  test={r2d_te:.3f}")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

    # Row 2: Phase (เพื่อดู correlation)
    if "phase_mu30" in df.columns:
        ph_deg = np.degrees(df["phase_mu30"].values)
        ax2b   = axes[2].twinx()
        axes[2].plot(t, ph_deg, lw=1.2, color="#C678DD", label="phase_mu30 (°)")
        ax2b.plot(t, A_clean,  lw=0.8, color="#3498DB", alpha=0.5, label="A_clean")
        axes[2].set_ylabel("Phase (°)", color="#C678DD")
        ax2b.set_ylabel("A_clean (µm)", color="#3498DB")
        axes[2].set_title("Phase V-I (slow trend) vs A_clean  |  corr=-0.912")
        axes[2].legend(loc="upper left", fontsize=8)
        ax2b.legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.25)

    # Row 3: Fast residual
    fast_res = A_clean - A_slow_hat
    axes[3].plot(t, fast_res, lw=0.5, color="#9B59B6", alpha=0.8,
                 label=f"fast residual  std={fast_res.std():.5f}")
    axes[3].axhline(0, color="k", lw=0.5, ls="--")
    for name, (col, sl) in split_colors.items():
        s, e = sl.start, min(sl.stop, N)
        axes[3].axvspan(t[s], t[e-1], alpha=0.07, color=col)
    axes[3].set_ylabel("A_clean − A_slow_hat (µm)")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_title("Fast residual — ถ้าไม่มี trend ยาว = พร้อม Phase 3")
    axes[3].legend(fontsize=8); axes[3].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p1_prediction_full.png"), dpi=150)
    plt.close()

    # Plot 2: Per-split zoom
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    for ax, (name, (col, sl)) in zip(axes, split_colors.items()):
        s, e = sl.start, min(sl.stop, N)
        r2v  = {"train": r2a_tr, "val": r2a_val, "test": r2a_te}[name]
        ax.plot(t[s:e], A_clean[s:e],    lw=0.9, color="#3498DB", label="A_clean")
        ax.plot(t[s:e], A_slow_hat[s:e], lw=1.5, color=col,       label="A_slow_hat")
        ax.set_title(f"{name.upper()}  R²={r2v:.3f}")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (µm)")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.25)
    plt.suptitle("Slow v2 + Phase — Per-split zoom", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_split_zoom.png"), dpi=150)
    plt.close()

    # ── 12. Summary ──────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  Features: {n_feat} (incl. sin_phase, cos_phase, phase_mu30)")
    print(f"  R²_amp : train={r2a_tr:.4f}  val={r2a_val:.4f}  test={r2a_te:.4f}")
    print(f"  R²_delta: train={r2d_tr:.4f}  val={r2d_val:.4f}  test={r2d_te:.4f}")
    print(f"\n  Success: R²_amp test > 0.8")
    if r2a_te > 0.8:
        print(f"  ✅ PASSED — proceed to Phase 3 (fast residual model)")
        print(f"     Use: predictions_v2.csv → column 'residual_fast'")
    elif r2a_te > 0.5:
        print(f"  ⚠️  Partial — check if residual has remaining slow trend")
        print(f"     If yes: อาจต้องเพิ่ม phase_mu30 rolling window ยาวขึ้น")
    else:
        print(f"  ❌ Not yet")
        print(f"     Check p1_prediction_full.png row 3: residual มี slope ไหม?")
        print(f"     ถ้า A_slow_hat สวนทาง A_clean: อาจต้องเพิ่ม WIN_SIZE")
    print(f"\n  Outputs: {OUT_DIR}")
    print(f"    slow_model_v2.pt     model weights")
    print(f"    predictions_v2.csv   incl. residual_fast for Phase 3")
    print(f"    p0_training_curve.png")
    print(f"    p1_prediction_full.png  (4 rows incl. phase overlay)")
    print(f"    p2_split_zoom.png")
    print(f"{'='*60}\n")