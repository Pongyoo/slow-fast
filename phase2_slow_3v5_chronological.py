# ============================================================
# phase2_slow_3v5_chronological.py
#
# ใช้ exp5_3.5V — ตัดเฉพาะช่วง stable (หลัง transient)
# แล้วเทรนแบบ chronological split
#
# Rationale สำหรับ defend กับอาจารย์:
#   "Initial transient (0-20s) ถูกตัดออก เพื่อวิเคราะห์
#    เฉพาะ steady operating region ที่ thermal drift
#    มีพฤติกรรม consistent"
#
# Split: chronological (มีน้ำหนักมากกว่า interleaved)
#   train: t_start → 75%
#   val:   75% → 87%
#   test:  87% → end
#
# ถ้า R²_amp test > 0.7 → พูดได้ว่า:
#   "Model can predict future amplitude drift within
#    stable operating regime using electrical + phase features"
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

# Path ของ 3.5V merged_1k.csv
CSV_PATH = r"E:\raw_data\exp5(2026.3.27)\3.5_fix16.7_processed_Qm\phase1\data\merged_1k.csv"
OUT_DIR  = r"E:\raw_data\exp5(2026.3.27)\phase2_slow_3v5_chron"

FN_REF_HZ  = 16_700.0   # f_drive ของ 3.5V fix
BASELINE_S = 5.0         # fit C_hat จากช่วงแรกของ segment ที่ตัดแล้ว
FS         = 1000

# ── ตัด transient ออก ──
# ดูจากรูปว่าช่วงไหนเริ่ม stable
# 3.5V มี transient ช่วงแรก ~20s
T_START_S = 20.0   # ตัดช่วงก่อนนี้ออก
# T_END_S = None   # ใช้ถึงสุดท้าย (หรือกำหนดถ้าจะตัดท้ายด้วย)

# ── Split (chronological) ──
TRAIN_FRAC = 0.75
VAL_FRAC   = 0.12
# TEST_FRAC  = 0.13

# ── Model ──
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

LAMBDA_SLOW  = 1.0
LAMBDA_SM    = 0.05
SMOOTH_TAU_S = 2.0

EPS = 1e-9

# ══════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════

def ema_smooth(x, tau_s, fs):
    alpha = 1.0 - np.exp(-1.0 / (tau_s * fs))
    out   = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i-1]
    return out


def build_features(df, fs=1000):
    """Same feature set as v4 — phase_mu30 absolute"""
    EPS_F = 1e-9
    I = df["I_rms"].values.astype(np.float64)
    P = df["PZT"].values.astype(np.float64)
    T = df["Tool_temp"].values.astype(np.float64)

    I_mu30 = pd.Series(I).rolling(int(30*fs), min_periods=1).mean().to_numpy()
    I_dev  = I - float(I[0])

    pzt_delta   = P - float(P[0])
    tool_delta  = T - float(T[0])
    dT_pzt_tool = P - T

    if "pzt_vs_room" in df.columns:
        pzt_vs_room = df["pzt_vs_room"].values.astype(np.float64)
    elif "Room_temp" in df.columns:
        room_ref    = float(np.nanmean(df["Room_temp"].values[:int(5*fs)]))
        pzt_vs_room = P - room_ref
    else:
        pzt_vs_room = pzt_delta

    has_phase = all(c in df.columns for c in ["phase_sin", "phase_cos", "phase_mu30"])
    if has_phase:
        sin_phase  = df["phase_sin"].values.astype(np.float64)
        cos_phase  = df["phase_cos"].values.astype(np.float64)
        phase_mu30 = df["phase_mu30"].values.astype(np.float64)
        print(f"  ✅ Phase: [{np.degrees(phase_mu30.min()):.1f}°,"
              f"{np.degrees(phase_mu30.max()):.1f}°]")
    else:
        print(f"  ⚠️  Phase not found — run phase0_add_phase.py for 3.5V first")
        N = len(df)
        sin_phase  = np.zeros(N)
        cos_phase  = np.ones(N)
        phase_mu30 = np.zeros(N)

    feat = np.column_stack([
        I, I_mu30, I_dev,
        pzt_delta, pzt_vs_room, tool_delta, dT_pzt_tool,
        sin_phase, cos_phase, phase_mu30,
    ]).astype(np.float32)

    feat_names = [
        "I_rms", "I_mu30", "I_dev",
        "pzt_delta", "pzt_vs_room", "tool_delta", "dT_pzt_tool",
        "sin_phase", "cos_phase", "phase_mu30",
    ]
    return feat, feat_names


class SlowDS(Dataset):
    def __init__(self, X, y, win, indices):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.win = win
        self.idx = [i for i in indices if i >= win - 1]

    def __len__(self): return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return self.X[j - self.win + 1: j + 1], self.y[j]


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

    for ep in range(1, EPOCHS + 1):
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


def predict_full(model, X_norm, win, device):
    N = len(X_norm)
    ds  = SlowDS(X_norm, np.zeros(N), win, list(range(N)))
    ldr = DataLoader(ds, batch_size=2048, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for xb, _ in ldr:
            preds.append(model(xb.to(device)).cpu().numpy())
    y_pred = np.full(N, np.nan)
    y_pred[win-1:] = np.concatenate(preds)
    y_pred[:win-1] = y_pred[win-1]
    return y_pred


def r2(yt, yp):
    v = ~np.isnan(yp)
    yt, yp = yt[v], yp[v]
    return float(1.0 - np.sum((yt-yp)**2)/(np.sum((yt-yt.mean())**2)+EPS))

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*64}")
    print(f"  Slow Model — exp5_3.5V (Chronological Split)")
    print(f"  T_start={T_START_S}s  (transient ถูกตัดออก)")
    print(f"  Split: {TRAIN_FRAC*100:.0f}/{VAL_FRAC*100:.0f}/{(1-TRAIN_FRAC-VAL_FRAC)*100:.0f}")
    print(f"  Device: {device}")
    print(f"{'='*64}")

    # ── Load ──────────────────────────────────────────────────
    df_full = pd.read_csv(CSV_PATH)
    t_full  = df_full["t"].values.astype(np.float64)

    # ── ตัด transient ────────────────────────────────────────
    start_idx = int(T_START_S * FS)
    df = df_full.iloc[start_idx:].copy().reset_index(drop=True)

    # Reset time ให้เริ่มจาก 0 ใหม่ — ดูง่ายในกราฟ
    t_orig   = df["t"].values.astype(np.float64)
    t        = t_orig - t_orig[0]           # เริ่มจาก 0
    df["t"]  = t.astype(np.float32)

    N        = len(df)
    A_clean  = df["A_clean"].values.astype(np.float64)
    I_rms    = df["I_rms"].values.astype(np.float64)

    print(f"\n[Load]  full={len(df_full):,} → after cut={N:,}  "
          f"duration={t[-1]:.1f}s")
    print(f"  (ตัด {T_START_S:.0f}s แรกออก = {start_idx:,} samples)")
    print(f"  A_clean: mean={A_clean.mean():.4f}  std={A_clean.std():.5f}")

    # ── A_phys_ref ────────────────────────────────────────────
    # fit C_hat จาก baseline_s แรกของ segment (ไม่ใช่ทั้งไฟล์)
    n_base     = int(BASELINE_S * FS)
    C_hat      = float(np.mean(A_clean[:n_base]) / (np.mean(I_rms[:n_base]) + EPS))
    A_phys_ref = C_hat * I_rms   # G=1 เพราะ f_drive=fn_ref
    print(f"[Physics]  C_hat={C_hat:.5f}  "
          f"(fitted from t=0–{BASELINE_S:.0f}s of segment)")

    # ── Target ────────────────────────────────────────────────
    y_slow = np.log(A_clean / (A_phys_ref + EPS))
    print(f"[Target]  std={y_slow.std():.5f}  "
          f"range=[{y_slow.min():.4f},{y_slow.max():.4f}]")

    # ── Features ──────────────────────────────────────────────
    print(f"\n[Features]")
    X, feat_names = build_features(df, fs=FS)
    n_feat = X.shape[1]
    for fn in feat_names:
        print(f"  {fn}")

    # ── Chronological split ───────────────────────────────────
    n_train = int(N * TRAIN_FRAC)
    n_val   = int(N * VAL_FRAC)
    n_test  = N - n_train - n_val

    idx_tr  = slice(0,       n_train)
    idx_val = slice(n_train, n_train + n_val)
    idx_te  = slice(n_train + n_val, N)

    print(f"\n[Split — Chronological (segment t=0→{t[-1]:.1f}s)]")
    print(f"  train: t=0 → {t[n_train-1]:.1f}s  ({n_train:,} samples)  "
          f"[original: {T_START_S:.0f}–{T_START_S+t[n_train-1]:.1f}s]")
    print(f"  val:   t={t[n_train]:.1f} → {t[n_train+n_val-1]:.1f}s  ({n_val:,} samples)")
    print(f"  test:  t={t[n_train+n_val]:.1f} → {t[-1]:.1f}s  ({n_test:,} samples)  "
          f"← chronological future prediction")

    # ── Normalize on train ────────────────────────────────────
    mu  = X[idx_tr].mean(0).astype(np.float32)
    std = (X[idx_tr].std(0) + EPS).astype(np.float32)
    X_norm = (X - mu) / std

    # Norm check: phase_mu30 ใน test อยู่ใน train range ไหม
    print(f"\n[Norm check]")
    for i, fn in enumerate(feat_names):
        if fn in ["phase_mu30", "I_dev", "pzt_delta"]:
            tr_min = float(X_norm[idx_tr, i].min())
            tr_max = float(X_norm[idx_tr, i].max())
            te_min = float(X_norm[idx_te, i].min())
            te_max = float(X_norm[idx_te, i].max())
            in_rng = (te_min >= tr_min - 0.5) and (te_max <= tr_max + 0.5)
            flag   = "✅" if in_rng else "⚠️  extrapolation"
            print(f"  {fn:<16} train=[{tr_min:.2f},{tr_max:.2f}]  "
                  f"test=[{te_min:.2f},{te_max:.2f}]  {flag}")

    # ── Datasets ──────────────────────────────────────────────
    win    = WIN_SIZE
    tr_ds  = SlowDS(X_norm[idx_tr],  y_slow[idx_tr],  win,
                    list(range(0, n_train, 5)))
    val_ds = SlowDS(X_norm[idx_val], y_slow[idx_val], win,
                list(range(0, n_val)))
    tr_ldr  = DataLoader(tr_ds,  batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ldr = DataLoader(val_ds, batch_size=2048,       shuffle=False, num_workers=0)
    print(f"\n[Data]  train_windows={len(tr_ds):,}  "
          f"val={len(val_ds):,}  test={n_test:,}")

    # ── Model ─────────────────────────────────────────────────
    model = SlowGRU(n_feat, HIDDEN, N_LAYERS, DROPOUT).to(device)
    n_p   = sum(p.numel() for p in model.parameters())
    print(f"[Model]  GRU hidden={HIDDEN}×{N_LAYERS}  params={n_p}")

    # ── Train ─────────────────────────────────────────────────
    print("\n[Train]")
    history = train_model(model, tr_ldr, val_ldr, device)

    torch.save({
        "model_state": model.state_dict(),
        "feat_names":  feat_names,
        "feat_mu":     mu.tolist(),
        "feat_std":    std.tolist(),
        "win_size":    win,
        "C_hat":       C_hat,
        "fn_ref":      FN_REF_HZ,
        "t_start_s":   T_START_S,
        "note": "trained on 3.5V stable segment, chronological split",
    }, os.path.join(OUT_DIR, "slow_model_3v5.pt"))

    # ── Predict ───────────────────────────────────────────────
    delta_raw  = predict_full(model, X_norm, win, device)
    delta_pred = ema_smooth(delta_raw, SMOOTH_TAU_S, FS)
    A_slow_hat = A_phys_ref * np.exp(delta_pred)
    fast_res   = A_clean - A_slow_hat

    # ── Metrics ───────────────────────────────────────────────
    def met(name, sl):
        r2d  = r2(y_slow[sl],  delta_pred[sl])
        r2a  = r2(A_clean[sl], A_slow_hat[sl])
        rmse = float(np.sqrt(np.mean((A_clean[sl]-A_slow_hat[sl])**2)))
        rel  = float(np.mean(np.abs(A_clean[sl]-A_slow_hat[sl])/(A_clean[sl]+EPS))*100)
        print(f"  {name:<6}  R²_delta={r2d:.4f}  R²_amp={r2a:.4f}  "
              f"RMSE={rmse:.5f}  rel%={rel:.2f}%")
        return r2d, r2a

    print(f"\n[Eval — Chronological]")
    print(f"  {'Split':<6}  {'R²_delta':>9}  {'R²_amp':>8}  {'RMSE':>10}  {'rel%':>6}")
    print(f"  {'-'*50}")
    r2d_tr, r2a_tr   = met("train", idx_tr)
    r2d_val, r2a_val = met("val",   idx_val)
    r2d_te, r2a_te   = met("test",  idx_te)

    # Save
    pd.DataFrame({
        "t":            t,
        "t_original":   t_orig,
        "A_clean":      A_clean,
        "A_phys_ref":   A_phys_ref,
        "delta_true":   y_slow,
        "delta_pred":   delta_pred,
        "A_slow_hat":   A_slow_hat,
        "residual_fast":fast_res,
        "split": np.where(np.arange(N) < n_train, "train",
                 np.where(np.arange(N) < n_train+n_val, "val", "test")),
    }).to_csv(os.path.join(OUT_DIR, "predictions_3v5.csv"), index=False)

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({
            "file": "exp5_3.5V",
            "t_start_s": T_START_S,
            "segment_duration_s": float(t[-1]),
            "split": f"{TRAIN_FRAC}/{VAL_FRAC}/{1-TRAIN_FRAC-VAL_FRAC:.2f}",
            "R2_delta": {"train":r2d_tr,"val":r2d_val,"test":r2d_te},
            "R2_amp":   {"train":r2a_tr,"val":r2a_val,"test":r2a_te},
            "fast_res_std": float(fast_res.std()),
        }, f, indent=2)

    # ══════════════════════════════════════════════════════════
    #  PLOTS
    # ══════════════════════════════════════════════════════════

    SC = {
        "train": ("#2ECC71", idx_tr),
        "val":   ("#F39C12", idx_val),
        "test":  ("#E74C3C", idx_te),
    }

    # Training curve
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(history["train"], lw=1.2, color="#3498DB", label="train")
    ax1.plot(history["val"],   lw=1.2, color="#E74C3C", label="val")
    ax1.set_ylabel("Loss"); ax1.legend(); ax1.grid(True, alpha=0.25)
    ax1.set_title(f"3.5V Slow Model — Training Curve  "
                  f"(stable segment t={T_START_S:.0f}–{T_START_S+t[-1]:.0f}s)")
    ax2.semilogy(history["lr"], lw=1.0, color="#2ECC71")
    ax2.set_ylabel("LR"); ax2.set_xlabel("Epoch"); ax2.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_training_curve.png"), dpi=150); plt.close()

    # Main prediction
    fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=True)

    # Row 0: Amplitude
    axes[0].plot(t, A_clean,    lw=0.8, color="#3498DB", alpha=0.8, label="A_clean")
    axes[0].plot(t, A_phys_ref, lw=0.8, color="#95A5A6", ls="--",   label="A_phys_ref", alpha=0.6)
    axes[0].plot(t, A_slow_hat, lw=1.5, color="#E74C3C",             label="A_slow_hat")
    for nm, (col, sl) in SC.items():
        s, e = sl.start, min(sl.stop, N)
        axes[0].axvspan(t[s], t[e-1], alpha=0.07, color=col, label=nm)
    axes[0].axvline(t[n_train],       color="#F39C12", lw=1.2, ls="--", alpha=0.7)
    axes[0].axvline(t[n_train+n_val], color="#E74C3C", lw=1.2, ls="--", alpha=0.7)
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title(
        f"exp5_3.5V (stable segment, t restarted from 0)  |  "
        f"R²_amp: train={r2a_tr:.3f}  val={r2a_val:.3f}  test={r2a_te:.3f}  "
        f"[chronological]")
    axes[0].legend(fontsize=8, ncol=3); axes[0].grid(True, alpha=0.25)

    # Row 1: delta
    axes[1].plot(t, y_slow,     lw=0.5, color="#3498DB", alpha=0.6, label="delta true")
    axes[1].plot(t, delta_pred, lw=1.5, color="#E74C3C",             label="delta pred (smoothed)")
    axes[1].axhline(0, color="k", lw=0.5, ls="--")
    axes[1].axvline(t[n_train],       color="#F39C12", lw=1.2, ls="--", alpha=0.7)
    axes[1].axvline(t[n_train+n_val], color="#E74C3C", lw=1.2, ls="--", alpha=0.7)
    axes[1].set_ylabel("log(A_clean/A_phys_ref)")
    axes[1].set_title(f"R²_delta: train={r2d_tr:.3f}  val={r2d_val:.3f}  test={r2d_te:.3f}")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

    # Row 2: Phase (ถ้ามี)
    if "phase_mu30" in df.columns:
        ph_deg = np.degrees(df["phase_mu30"].values)
        ax2b   = axes[2].twinx()
        axes[2].plot(t, ph_deg, lw=1.2, color="#C678DD",
                     label=f"phase_mu30 [{ph_deg.min():.1f}°,{ph_deg.max():.1f}°]")
        ax2b.plot(t, A_clean, lw=0.7, color="#3498DB", alpha=0.4, label="A_clean")
        axes[2].set_ylabel("Phase V-I (°)", color="#C678DD")
        ax2b.set_ylabel("A_clean (µm)", color="#3498DB")
        axes[2].set_title(f"Phase V-I — corr={np.corrcoef(ph_deg, A_clean)[0,1]:.3f}")
        axes[2].legend(loc="upper left", fontsize=8)
        ax2b.legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.25)

    # Row 3: Fast residual
    ma_res = pd.Series(fast_res).rolling(1000, center=True, min_periods=1).mean()
    axes[3].plot(t, fast_res, lw=0.4, color="#9B59B6", alpha=0.5,
                 label=f"residual  std={fast_res.std():.5f}")
    axes[3].plot(t, ma_res,   lw=1.5, color="k", alpha=0.7, label="1s MA")
    axes[3].axhline(0, color="gray", lw=0.5, ls="--")
    axes[3].axvline(t[n_train],       color="#F39C12", lw=1.2, ls="--", alpha=0.7)
    axes[3].axvline(t[n_train+n_val], color="#E74C3C", lw=1.2, ls="--", alpha=0.7)
    axes[3].set_ylabel("A_clean − A_slow_hat (µm)")
    axes[3].set_xlabel("Time (s)  [0 = start of stable segment]")
    axes[3].set_title("Fast residual — MA ≈ 0 = slow branch ทำหน้าที่ครบ")
    axes[3].legend(fontsize=8); axes[3].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p1_prediction_full.png"), dpi=150); plt.close()

    # Per-split zoom
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    for ax, (nm, (col, sl)) in zip(axes, SC.items()):
        s, e  = sl.start, min(sl.stop, N)
        r2v   = {"train":r2a_tr,"val":r2a_val,"test":r2a_te}[nm]
        ax.plot(t[s:e], A_clean[s:e],    lw=0.8, color="#3498DB", label="A_clean")
        ax.plot(t[s:e], A_slow_hat[s:e], lw=1.5, color=col,       label="A_slow_hat")
        ax.set_title(f"{nm.upper()}  R²={r2v:.3f}")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (µm)")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.25)
    plt.suptitle(f"exp5_3.5V — Chronological Split Zoom  "
                 f"(segment: {T_START_S:.0f}–{T_START_S+t[-1]:.0f}s)", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_split_zoom.png"), dpi=150); plt.close()

    # ── Summary ───────────────────────────────────────────────
    print(f"\n{'='*64}")
    print(f"  SUMMARY — exp5_3.5V Chronological")
    print(f"{'='*64}")
    print(f"  Segment: {T_START_S:.0f}–{T_START_S+t[-1]:.0f}s  "
          f"(transient {T_START_S:.0f}s ถูกตัดออก)")
    print(f"  R²_amp : train={r2a_tr:.4f}  val={r2a_val:.4f}  test={r2a_te:.4f}")
    print(f"  R²_delta: train={r2d_tr:.4f}  val={r2d_val:.4f}  test={r2d_te:.4f}")
    print(f"  fast residual std = {fast_res.std():.5f}")
    print()
    if r2a_te > 0.7:
        print(f"  ✅ R²_amp test > 0.7")
        print(f"     → พูดได้ว่า:")
        print(f"       'Model predicts future amplitude drift in stable regime'")
        print(f"     → พร้อมไป fast residual model")
    elif r2a_te > 0.5:
        print(f"  ⚠️  R²_amp test = {r2a_te:.3f}")
        print(f"     → ดู p2_split_zoom: test region ตาม trend ได้ไหม?")
        print(f"     → ถ้าทิศทางถูก: เริ่ม fast model ได้")
    else:
        print(f"  ❌ R²_amp test = {r2a_te:.3f}")
        print(f"     → ดู p1 row 3: fast residual มี slow trend เหลือไหม?")
        print(f"     → ลอง เพิ่ม T_START_S หรือปรับ phase feature")
    print(f"\n  Outputs: {OUT_DIR}")
    print(f"    slow_model_3v5.pt")
    print(f"    predictions_3v5.csv")
    print(f"    p0_training_curve.png")
    print(f"    p1_prediction_full.png")
    print(f"    p2_split_zoom.png")
    print(f"{'='*64}\n")
    print(f"  [For thesis defense]")
    print(f"  Split rationale: Initial transient ({T_START_S:.0f}s) excluded;")
    print(f"  chronological train→val→test ensures future-prediction evaluation.")