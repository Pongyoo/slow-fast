# ============================================================
# phase2_slow_v3_relative_features.py
#
# Key fix from v2: เปลี่ยน feature ที่เป็น cumulative/absolute
# ให้เป็น session-relative เพื่อแก้ปัญหา distribution shift
#
# Root cause ของ v2 ที่ R² แย่:
#   phase_mu30 (absolute 2°→17°) + cum_I2_norm (0→1)
#   → train เห็น 0→80% ของ range
#   → test อยู่ปลาย session เห็น 80→100%
#   → GRU extrapolate นอก distribution → R² ติดลบ
#
# Feature changes:
#   ลบ:  cum_I2_norm, cum_I_norm  (cumulative 0→1 monotone)
#   ลบ:  phase_mu30 raw           (absolute, monotone ขึ้น)
#   เพิ่ม: phase_delta = phase_mu30 - phase_mu30[0]  (เริ่มจาก 0)
#   เพิ่ม: phase_rate  = d(phase_mu30)/dt            (rate of change)
#   คง:   I_dev = I_rms - I_rms[0]                  (ยังใช้ได้)
#   คง:   pzt_delta, dT_pzt_tool                     (ยังใช้ได้)
#
# Split: 50/25/25 ตามที่ขอ
# ============================================================

import os, json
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
OUT_DIR  = r"E:\raw_data\exp5(2026.3.27)\phase2_slow_v3"

FN_REF_HZ  = 18_000.0
QM_REF     = 41.0
BASELINE_S = 5.0
FS         = 1000

# Model
USE_GRU      = True
WIN_SIZE     = 500
HIDDEN       = 32
N_LAYERS     = 1
DROPOUT      = 0.20
LR           = 3e-4
WEIGHT_DECAY = 1e-3
EPOCHS       = 300
PATIENCE     = 25
BATCH_SIZE   = 512

# Split 50/25/25
TRAIN_FRAC = 0.50
VAL_FRAC   = 0.25
# TEST_FRAC  = 0.25

LAMBDA_SLOW = 1.0
LAMBDA_SM   = 0.05
SMOOTH_TAU_S = 2.0

EPS = 1e-9

# ══════════════════════════════════════════════════════════════
#  PHYSICS
# ══════════════════════════════════════════════════════════════

def smooth_ema(x, tau_s, fs):
    alpha = 1.0 - np.exp(-1.0 / (tau_s * fs))
    out   = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i-1]
    return out

# ══════════════════════════════════════════════════════════════
#  FEATURES v3  (relative, no cumulative monotone)
# ══════════════════════════════════════════════════════════════

def build_features(df, fs=1000):
    """
    Feature set v3: ทุก feature เป็น session-relative
    ไม่มี feature ที่ต้องการรู้ absolute value ของ session
    → GRU ไม่ต้อง extrapolate นอก range ที่เคยเห็น

    Removed (cumulative/absolute):
      cum_I2_norm  → 0→1 monotone, test อยู่นอก train range
      cum_I_norm   → เดียวกัน
      phase_mu30   → absolute 2°→17°, test นอก range

    Added (relative/stationary):
      phase_delta  → phase_mu30 - phase_mu30[0], เริ่ม 0 ทุก session
      phase_rate   → d(phase_mu30)/dt, บอก speed ของ detuning
    """
    EPS_F = 1e-9
    I = df["I_rms"].values.astype(np.float64)
    P = df["PZT"].values.astype(np.float64)
    T = df["Tool_temp"].values.astype(np.float64)

    # ── Electrical (relative) ─────────────────────────────────
    I_mu30 = pd.Series(I).rolling(int(30*fs), min_periods=1).mean().to_numpy()
    I_dev  = I - float(I[0])          # drift จาก session start → ไม่ monotone

    # ── Thermal (relative, เริ่มจาก 0) ───────────────────────
    pzt_delta   = P - float(P[0])     # temp rise from start
    tool_delta  = T - float(T[0])
    dT_pzt_tool = P - T               # heat flow proxy

    if "pzt_vs_room" in df.columns:
        pzt_vs_room = df["pzt_vs_room"].values.astype(np.float64)
    elif "Room_temp" in df.columns:
        room_ref    = float(np.nanmean(df["Room_temp"].values[:int(5*fs)]))
        pzt_vs_room = P - room_ref
    else:
        pzt_vs_room = pzt_delta

    # ── Phase (relative) ──────────────────────────────────────
    has_phase = all(c in df.columns for c in ["phase_sin", "phase_cos", "phase_mu30"])
    if has_phase:
        sin_phase  = df["phase_sin"].values.astype(np.float64)
        cos_phase  = df["phase_cos"].values.astype(np.float64)
        phase_mu30 = df["phase_mu30"].values.astype(np.float64)

        # KEY FIX: ใช้ delta จาก start แทน absolute value
        phase_delta = phase_mu30 - float(phase_mu30[0])   # เริ่มจาก 0°

        # rate of change of slow phase trend (บอก detuning speed)
        phase_rate  = np.gradient(phase_mu30, 1.0/fs)
        # smooth phase_rate เพื่อลด noise
        phase_rate  = pd.Series(phase_rate).rolling(
                          int(10*fs), min_periods=1).mean().to_numpy()

        print(f"  ✅ Phase features (relative):")
        print(f"     phase_delta: [{np.degrees(phase_delta.min()):.1f}°, "
              f"{np.degrees(phase_delta.max()):.1f}°]  (starts at 0)")
        print(f"     phase_rate:  [{np.degrees(phase_rate.min()):.4f}°/s, "
              f"{np.degrees(phase_rate.max()):.4f}°/s]")
    else:
        print(f"  ⚠️  Phase columns not found — run phase0_add_phase.py first")
        N = len(df)
        sin_phase   = np.zeros(N)
        cos_phase   = np.ones(N)
        phase_delta = np.zeros(N)
        phase_rate  = np.zeros(N)

    # ── Stack features ────────────────────────────────────────
    feat = np.column_stack([
        # Electrical (3)
        I,             # current level
        I_mu30,        # 30s slow trend
        I_dev,         # drift from start (not cumulative)
        # Thermal (4)
        pzt_delta,     # PZT rise from start
        pzt_vs_room,   # absolute thermal above room
        tool_delta,    # tool temp drift
        dT_pzt_tool,   # heat flow
        # Phase — relative (4)
        sin_phase,     # circular encoding
        cos_phase,
        phase_delta,   # ← KEY: relative phase change (not absolute)
        phase_rate,    # ← KEY: speed of detuning
    ]).astype(np.float32)

    feat_names = [
        "I_rms", "I_mu30", "I_dev",
        "pzt_delta", "pzt_vs_room", "tool_delta", "dT_pzt_tool",
        "sin_phase", "cos_phase",
        "phase_delta",  # ← relative (เริ่มจาก 0)
        "phase_rate",   # ← rate of phase change
    ]
    return feat, feat_names

# ══════════════════════════════════════════════════════════════
#  DATASET / MODEL / TRAIN  (เหมือน v2)
# ══════════════════════════════════════════════════════════════

class SlowDriftDataset(Dataset):
    def __init__(self, X, y, win, step=1, use_gru=True):
        self.X       = torch.tensor(X, dtype=torch.float32)
        self.y       = torch.tensor(y, dtype=torch.float32)
        self.win     = win
        self.use_gru = use_gru
        self.indices = list(range(win-1, len(y), step)) if use_gru else list(range(len(y)))

    def __len__(self): return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        x   = self.X[idx-self.win+1:idx+1] if self.use_gru else self.X[idx]
        return x, self.y[idx]


class SlowGRU(nn.Module):
    def __init__(self, n_feat, hidden, n_layers, dropout):
        super().__init__()
        self.gru = nn.GRU(n_feat, hidden, n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden, 16),
            nn.Tanh(), nn.Linear(16, 1))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def smoothness_loss(pred):
    return torch.mean((pred[1:] - pred[:-1])**2) if len(pred) > 1 \
           else torch.tensor(0.0, device=pred.device)


def train_model(model, tr_ldr, val_ldr, device):
    opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="min", factor=0.5, patience=10, min_lr=1e-5)
    mse   = nn.MSELoss()
    best_val, best_state, wait = float("inf"), None, 0
    history = {"train": [], "val": [], "lr": []}

    for ep in range(1, EPOCHS+1):
        model.train()
        ep_loss, n = 0.0, 0
        for xb, yb in tr_ldr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = LAMBDA_SLOW * mse(pred, yb) + LAMBDA_SM * smoothness_loss(pred)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()*len(xb); n += len(xb)
        ep_loss /= n

        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_ldr:
                xb, yb = xb.to(device), yb.to(device)
                vl += mse(model(xb), yb).item()*len(xb); vn += len(xb)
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


def predict_full(model, X_norm, win, use_gru, device):
    ds  = SlowDriftDataset(X_norm, np.zeros(len(X_norm)), win, step=1, use_gru=use_gru)
    ldr = DataLoader(ds, batch_size=2048, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for xb, _ in ldr:
            preds.append(model(xb.to(device)).cpu().numpy())
    y_pred = np.full(len(X_norm), np.nan)
    offset = win-1 if use_gru else 0
    y_pred[offset:] = np.concatenate(preds)
    if offset > 0:
        y_pred[:offset] = y_pred[offset]
    return y_pred


def r2(yt, yp):
    mask = ~np.isnan(yp)
    yt, yp = yt[mask], yp[mask]
    return float(1.0 - np.sum((yt-yp)**2) / (np.sum((yt-yt.mean())**2) + EPS))

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*62}")
    print(f"  Slow Correction v3 — Relative Features + 50/25/25 Split")
    print(f"  Device: {device}")
    print(f"{'='*62}")

    # ── Load ──────────────────────────────────────────────────
    df      = pd.read_csv(CSV_PATH)
    N, t    = len(df), df["t"].values.astype(np.float64)
    A_clean = df["A_clean"].values.astype(np.float64)
    I_rms   = df["I_rms"].values.astype(np.float64)
    print(f"\n[Load]  N={N:,}  duration={t[-1]:.1f}s")

    # ── A_phys_ref ────────────────────────────────────────────
    n_base     = int(BASELINE_S * FS)
    A_unnorm   = I_rms   # G_res=1 when f_drive=fn_ref
    C_hat      = float(np.mean(A_clean[:n_base]) / (np.mean(A_unnorm[:n_base]) + EPS))
    A_phys_ref = C_hat * A_unnorm
    print(f"[Physics]  C_hat={C_hat:.5f}  (f_drive=fn_ref → G=1)")

    # ── Target ────────────────────────────────────────────────
    y_slow = np.log(A_clean / (A_phys_ref + EPS))
    print(f"[Target]  std={y_slow.std():.5f}  "
          f"range=[{y_slow.min():.4f},{y_slow.max():.4f}]")

    # ── Features ──────────────────────────────────────────────
    print(f"\n[Features v3]")
    X, feat_names = build_features(df, fs=FS)
    n_feat = X.shape[1]
    print(f"  Total: {n_feat} features")
    for fn in feat_names:
        tag = " ← relative (was absolute)" if fn in ["phase_delta","phase_rate","I_dev"] else ""
        print(f"    {fn}{tag}")

    # ── Split 50/25/25 ────────────────────────────────────────
    n_train = int(N * TRAIN_FRAC)
    n_val   = int(N * VAL_FRAC)
    n_test  = N - n_train - n_val
    idx_tr  = slice(0,       n_train)
    idx_val = slice(n_train, n_train + n_val)
    idx_te  = slice(n_train + n_val, N)

    print(f"\n[Split 50/25/25]")
    print(f"  train: 0 → {t[n_train-1]:.1f}s  ({n_train:,} samples)")
    print(f"  val:   {t[n_train]:.1f}s → {t[n_train+n_val-1]:.1f}s  ({n_val:,} samples)")
    print(f"  test:  {t[n_train+n_val]:.1f}s → {t[-1]:.1f}s  ({n_test:,} samples)")

    # ── Normalize on train ────────────────────────────────────
    mu  = X[idx_tr].mean(0).astype(np.float32)
    std = (X[idx_tr].std(0) + EPS).astype(np.float32)
    X_norm = (X - mu) / std

    print(f"\n[Norm check — key features]")
    for i, fn in enumerate(feat_names):
        if fn in ["phase_delta", "phase_rate", "I_dev", "cum_I2_norm"]:
            # ดูว่า test range อยู่ใน train range ไหม
            tr_min = float(X_norm[idx_tr, i].min())
            tr_max = float(X_norm[idx_tr, i].max())
            te_min = float(X_norm[idx_te, i].min())
            te_max = float(X_norm[idx_te, i].max())
            in_range = (te_min >= tr_min - 0.5) and (te_max <= tr_max + 0.5)
            flag = "✅" if in_range else "⚠️  test OUT OF TRAIN RANGE"
            print(f"  {fn:<16}  train=[{tr_min:.2f},{tr_max:.2f}]  "
                  f"test=[{te_min:.2f},{te_max:.2f}]  {flag}")

    # ── Datasets ──────────────────────────────────────────────
    win    = WIN_SIZE if USE_GRU else 1
    tr_ds  = SlowDriftDataset(X_norm[idx_tr],  y_slow[idx_tr],  win, step=5, use_gru=USE_GRU)
    val_ds = SlowDriftDataset(X_norm[idx_val], y_slow[idx_val], win, step=1, use_gru=USE_GRU)
    tr_ldr  = DataLoader(tr_ds,  batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ldr = DataLoader(val_ds, batch_size=2048,       shuffle=False, num_workers=0)
    print(f"\n[Data]  train_windows={len(tr_ds):,}  val={len(val_ds):,}  test={n_test:,}")

    # ── Model ─────────────────────────────────────────────────
    model = SlowGRU(n_feat, HIDDEN, N_LAYERS, DROPOUT).to(device)
    n_p   = sum(p.numel() for p in model.parameters())
    print(f"[Model]  GRU hidden={HIDDEN}×{N_LAYERS}  params={n_p}")

    # ── Train ─────────────────────────────────────────────────
    print("\n[Train]")
    history = train_model(model, tr_ldr, val_ldr, device)
    torch.save({
        "model_state": model.state_dict(), "feat_names": feat_names,
        "feat_mu": mu.tolist(), "feat_std": std.tolist(),
        "use_gru": USE_GRU, "win_size": win,
        "C_hat": C_hat, "fn_ref": FN_REF_HZ, "Qm_ref": QM_REF,
    }, os.path.join(OUT_DIR, "slow_model_v3.pt"))

    # ── Predict & smooth ──────────────────────────────────────
    delta_pred_raw = predict_full(model, X_norm, win, USE_GRU, device)
    delta_pred     = smooth_ema(delta_pred_raw, SMOOTH_TAU_S, FS)
    A_slow_hat     = A_phys_ref * np.exp(delta_pred)

    # ── Metrics ───────────────────────────────────────────────
    def metrics(name, sl):
        dt = y_slow[sl];     dp = delta_pred[sl]
        ac = A_clean[sl];    ah = A_slow_hat[sl]
        r2d = r2(dt, dp);    r2a = r2(ac, ah)
        rmse = float(np.sqrt(np.nanmean((ac-ah)**2)))
        rel  = float(np.nanmean(np.abs(ac-ah)/(ac+EPS))*100)
        print(f"  {name:<6}  R2_delta={r2d:>7.4f}  R2_amp={r2a:>7.4f}  "
              f"RMSE={rmse:.5f}  rel%={rel:.2f}%")
        return r2d, r2a, rmse

    print(f"\n[Eval]")
    print(f"  {'Split':<6}  {'R2_delta':>9}  {'R2_amp':>8}  {'RMSE':>10}  {'rel%':>6}")
    print(f"  {'-'*52}")
    r2d_tr,  r2a_tr,  _ = metrics("train", idx_tr)
    r2d_val, r2a_val, _ = metrics("val",   idx_val)
    r2d_te,  r2a_te,  _ = metrics("test",  idx_te)

    # Save
    pd.DataFrame({
        "t": t, "A_clean": A_clean, "A_phys_ref": A_phys_ref,
        "delta_true": y_slow, "delta_pred": delta_pred,
        "A_slow_hat": A_slow_hat,
        "residual_fast": A_clean - A_slow_hat,
    }).to_csv(os.path.join(OUT_DIR, "predictions_v3.csv"), index=False)

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({"R2_delta": {"train":r2d_tr,"val":r2d_val,"test":r2d_te},
                   "R2_amp":   {"train":r2a_tr,"val":r2a_val,"test":r2a_te},
                   "feat_names": feat_names, "split": "50/25/25"}, f, indent=2)

    # ── Plots ─────────────────────────────────────────────────
    SC = {"train":("#2ECC71",idx_tr), "val":("#F39C12",idx_val), "test":("#E74C3C",idx_te)}

    # Training curve
    fig, (ax1,ax2) = plt.subplots(2,1,figsize=(10,6),sharex=True)
    ax1.plot(history["train"], lw=1.2, color="#3498DB", label="train")
    ax1.plot(history["val"],   lw=1.2, color="#E74C3C", label="val")
    ax1.set_ylabel("Loss"); ax1.legend(); ax1.grid(True, alpha=0.25)
    ax1.set_title("Slow v3 (Relative Features) — Training Curve")
    ax2.semilogy(history["lr"], lw=1.0, color="#2ECC71")
    ax2.set_ylabel("LR"); ax2.set_xlabel("Epoch"); ax2.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_training_curve.png"), dpi=150); plt.close()

    # Full prediction (4 rows)
    fig, axes = plt.subplots(4, 1, figsize=(14,13), sharex=True)

    axes[0].plot(t, A_clean,    lw=0.8, color="#3498DB", alpha=0.9, label="A_clean")
    axes[0].plot(t, A_phys_ref, lw=0.8, color="#95A5A6", ls="--",  label="A_phys_ref", alpha=0.6)
    axes[0].plot(t, A_slow_hat, lw=1.5, color="#E74C3C",           label="A_slow_hat v3")
    for nm,(col,sl) in SC.items():
        s,e = sl.start, min(sl.stop,N)
        axes[0].axvspan(t[s], t[e-1], alpha=0.07, color=col, label=nm)
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title(f"Slow v3 (Relative Feat, 50/25/25)  |  "
                      f"R²_amp: train={r2a_tr:.3f}  val={r2a_val:.3f}  test={r2a_te:.3f}")
    axes[0].legend(fontsize=8, ncol=3); axes[0].grid(True, alpha=0.25)

    axes[1].plot(t, y_slow,        lw=0.5, color="#3498DB", alpha=0.6, label="delta true")
    axes[1].plot(t, delta_pred_raw,lw=0.7, color="#E5C07B", alpha=0.5, label="delta raw")
    axes[1].plot(t, delta_pred,    lw=1.5, color="#E74C3C",
                 label=f"delta smooth (EMA τ={SMOOTH_TAU_S}s)")
    axes[1].axhline(0, color="k", lw=0.5, ls="--")
    axes[1].set_ylabel("log(A_clean/A_phys_ref)")
    axes[1].set_title(f"R²_delta: train={r2d_tr:.3f}  val={r2d_val:.3f}  test={r2d_te:.3f}")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

    # Phase delta plot (key new feature)
    if "phase_mu30" in df.columns:
        ph_mu30 = df["phase_mu30"].values
        ph_delta_deg = np.degrees(ph_mu30 - float(ph_mu30[0]))
        ax2b = axes[2].twinx()
        axes[2].plot(t, ph_delta_deg, lw=1.5, color="#C678DD",
                     label="phase_delta (°, from start=0)")
        ax2b.plot(t, A_clean, lw=0.8, color="#3498DB", alpha=0.5, label="A_clean")
        axes[2].set_ylabel("phase_delta (°)", color="#C678DD")
        ax2b.set_ylabel("A_clean (µm)", color="#3498DB")
        axes[2].set_title("phase_delta (relative) — เริ่มจาก 0 ทุก session")
        axes[2].legend(loc="upper left", fontsize=8)
        ax2b.legend(loc="upper right", fontsize=8)
        # mark train/val/test boundary
        axes[2].axvline(t[n_train],       color="#F39C12", lw=1.0, ls="--", alpha=0.7)
        axes[2].axvline(t[n_train+n_val], color="#E74C3C", lw=1.0, ls="--", alpha=0.7)
    axes[2].grid(True, alpha=0.25)

    fast_res = A_clean - A_slow_hat
    axes[3].plot(t, fast_res, lw=0.5, color="#9B59B6", alpha=0.8,
                 label=f"fast residual  std={fast_res.std():.5f}")
    axes[3].axhline(0, color="k", lw=0.5, ls="--")
    for nm,(col,sl) in SC.items():
        s,e = sl.start, min(sl.stop,N)
        axes[3].axvspan(t[s], t[e-1], alpha=0.07, color=col)
    axes[3].set_ylabel("A_clean − A_slow_hat (µm)")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_title("Fast residual — ถ้าไม่มี slope ยาว = พร้อม Phase 3")
    axes[3].legend(fontsize=8); axes[3].grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p1_prediction_full.png"), dpi=150); plt.close()

    # Per-split zoom
    fig, axes = plt.subplots(1,3,figsize=(15,4),sharey=False)
    for ax,(nm,(col,sl)) in zip(axes, SC.items()):
        s,e  = sl.start, min(sl.stop,N)
        r2v  = {"train":r2a_tr,"val":r2a_val,"test":r2a_te}[nm]
        ax.plot(t[s:e], A_clean[s:e],    lw=0.9, color="#3498DB", label="A_clean")
        ax.plot(t[s:e], A_slow_hat[s:e], lw=1.5, color=col,       label="A_slow_hat")
        ax.set_title(f"{nm.upper()}  R²={r2v:.3f}")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (µm)")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.25)
    plt.suptitle("Slow v3 — Per-split zoom (50/25/25)", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_split_zoom.png"), dpi=150); plt.close()

    # ── Summary ───────────────────────────────────────────────
    fast_res = A_clean - A_slow_hat
    print(f"\n{'='*62}")
    print(f"  SUMMARY — v3 Relative Features + 50/25/25")
    print(f"{'='*62}")
    print(f"  R²_amp : train={r2a_tr:.4f}  val={r2a_val:.4f}  test={r2a_te:.4f}")
    print(f"  R²_delta: train={r2d_tr:.4f}  val={r2d_val:.4f}  test={r2d_te:.4f}")
    print(f"  fast residual std = {fast_res.std():.5f}")
    print()
    if r2a_te > 0.8:
        print(f"  ✅ R²_amp test > 0.8 → proceed to Phase 3 fast model")
    elif r2a_val > 0.7 and r2a_te > 0.5:
        print(f"  ⚠️  Partial — check if test residual has remaining slope")
        print(f"     ถ้า slope เหลือน้อย: ดำเนินต่อ Phase 3 ได้")
        print(f"     ถ้า slope ใหญ่: ลอง เพิ่ม WIN_SIZE หรือ tau smoother")
    else:
        print(f"  ❌ Check p1_prediction_full.png:")
        print(f"     - Row 1: A_slow_hat ตาม A_clean ทิศทางได้ไหม?")
        print(f"     - Row 3: fast residual มี slow trend เหลือไหม?")
        print(f"     - Norm check ด้านบน: feature อยู่ใน range หรือเปล่า?")
    print(f"\n  Outputs: {OUT_DIR}")
    print(f"    slow_model_v3.pt       model weights")
    print(f"    predictions_v3.csv     incl. residual_fast")
    print(f"    p0_training_curve.png")
    print(f"    p1_prediction_full.png")
    print(f"    p2_split_zoom.png")
    print(f"{'='*62}\n")