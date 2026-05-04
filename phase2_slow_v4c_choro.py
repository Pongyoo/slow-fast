# ============================================================
# phase2_slow_v4c_choro.py
#
# เหมือน v4b ทุกอย่าง ต่างแค่ split เปลี่ยนเป็น chronological
#   train = 70% แรก
#   val   = 15% กลาง
#   test  = 15% สุดท้าย
#
# วัตถุประสงค์: เทียบกับ v4b (interleaved) ว่าแบบไหนให้ R² ดีกว่า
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
from matplotlib.patches import Patch

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════

CSV_PATH = r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_processed_Qm\phase1\data\merged_1k.csv"
OUT_DIR  = r"E:\raw_data\exp5(2026.3.27)\phase2_slow_v4c"

FN_REF_HZ  = 18_000.0
QM_REF     = 41.0
BASELINE_S = 5.0
FS         = 1000

# ── Chronological split ratio ──
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
# TEST_FRAC  = 0.15 (ส่วนที่เหลือ)

# ── Model (เหมือน v4b ทุกอย่าง) ──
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

EPS = 1e-9

# ══════════════════════════════════════════════════════════════
#  CHRONOLOGICAL SPLIT
# ══════════════════════════════════════════════════════════════

def make_choro_masks(N, train_frac, val_frac):
    """
    แบ่งแบบ chronological ตรงๆ
      train = 0         → train_end
      val   = train_end → val_end
      test  = val_end   → N
    """
    train_end = int(N * train_frac)
    val_end   = int(N * (train_frac + val_frac))

    mask_tr  = np.zeros(N, dtype=bool)
    mask_val = np.zeros(N, dtype=bool)
    mask_te  = np.zeros(N, dtype=bool)

    mask_tr[:train_end]        = True
    mask_val[train_end:val_end] = True
    mask_te[val_end:]          = True

    return mask_tr, mask_val, mask_te

# ══════════════════════════════════════════════════════════════
#  FEATURES (v2: phase_mu30 absolute — เหมือน v4b)
# ══════════════════════════════════════════════════════════════

def build_features(df, fs=1000):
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
        print(f"  ✅ Phase features: phase_mu30=[{np.degrees(phase_mu30.min()):.1f}°,"
              f"{np.degrees(phase_mu30.max()):.1f}°]")
    else:
        print(f"  ⚠️  Phase not found — run phase0_add_phase.py first")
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

# ══════════════════════════════════════════════════════════════
#  DATASET & MODEL (เหมือน v4b)
# ══════════════════════════════════════════════════════════════

class SlowDriftDataset(Dataset):
    def __init__(self, X, y, win, indices, use_gru=True):
        self.X       = torch.tensor(X, dtype=torch.float32)
        self.y       = torch.tensor(y, dtype=torch.float32)
        self.win     = win
        self.use_gru = use_gru
        min_idx      = win - 1 if use_gru else 0
        self.indices = [i for i in indices if i >= min_idx]

    def __len__(self): return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        x   = self.X[idx - self.win + 1: idx + 1] if self.use_gru else self.X[idx]
        return x, self.y[idx]


class SlowGRU(nn.Module):
    def __init__(self, n_feat, hidden, n_layers, dropout):
        super().__init__()
        self.gru  = nn.GRU(n_feat, hidden, n_layers, batch_first=True,
                           dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden, 16),
            nn.Tanh(), nn.Linear(16, 1))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)

# ══════════════════════════════════════════════════════════════
#  TRAIN
# ══════════════════════════════════════════════════════════════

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
#  PREDICT
# ══════════════════════════════════════════════════════════════

def predict_full(model, X_norm, win, use_gru, device):
    all_idx = list(range(win - 1 if use_gru else 0, len(X_norm)))
    ds  = SlowDriftDataset(X_norm, np.zeros(len(X_norm)), win, all_idx, use_gru)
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


def r2(yt, yp, mask=None):
    if mask is not None:
        yt, yp = yt[mask], yp[mask]
    valid = ~np.isnan(yp)
    yt, yp = yt[valid], yp[valid]
    return float(1.0 - np.sum((yt-yp)**2) / (np.sum((yt-yt.mean())**2) + EPS))

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*64}")
    print(f"  Slow Correction v4c — Chronological Split")
    print(f"  train={TRAIN_FRAC*100:.0f}%  val={VAL_FRAC*100:.0f}%  "
          f"test={(1-TRAIN_FRAC-VAL_FRAC)*100:.0f}%  (chronological)")
    print(f"  A_slow_hat = A_phys_ref * exp(delta_RAW)  ← ไม่ smooth")
    print(f"  Device: {device}")
    print(f"{'='*64}")

    # ── Load ──────────────────────────────────────────────────
    df      = pd.read_csv(CSV_PATH)
    N       = len(df)
    t       = df["t"].values.astype(np.float64)
    A_clean = df["A_clean"].values.astype(np.float64)
    I_rms   = df["I_rms"].values.astype(np.float64)
    print(f"\n[Load]  N={N:,}  duration={t[-1]:.1f}s")

    # ── A_phys_ref ────────────────────────────────────────────
    n_base     = int(BASELINE_S * FS)
    C_hat      = float(np.mean(A_clean[:n_base]) / (np.mean(I_rms[:n_base]) + EPS))
    A_phys_ref = C_hat * I_rms
    print(f"[Physics]  C_hat={C_hat:.5f}")

    # ── Target ────────────────────────────────────────────────
    y_slow = np.log(A_clean / (A_phys_ref + EPS))
    print(f"[Target]  std={y_slow.std():.5f}  range=[{y_slow.min():.4f},{y_slow.max():.4f}]")

    # ── Features ──────────────────────────────────────────────
    print(f"\n[Features v2]")
    X, feat_names = build_features(df, fs=FS)
    n_feat = X.shape[1]

    # ── Chronological split ───────────────────────────────────
    mask_tr, mask_val, mask_te = make_choro_masks(N, TRAIN_FRAC, VAL_FRAC)

    train_end = int(N * TRAIN_FRAC)
    val_end   = int(N * (TRAIN_FRAC + VAL_FRAC))

    n_tr, n_val, n_te = mask_tr.sum(), mask_val.sum(), mask_te.sum()
    print(f"\n[Split — Chronological {TRAIN_FRAC*100:.0f}/{VAL_FRAC*100:.0f}/{(1-TRAIN_FRAC-VAL_FRAC)*100:.0f}]")
    print(f"  train: {n_tr:,} samples ({n_tr/N*100:.0f}%)  t=0→{t[train_end-1]:.1f}s")
    print(f"  val:   {n_val:,} samples ({n_val/N*100:.0f}%)  t={t[train_end]:.1f}→{t[val_end-1]:.1f}s")
    print(f"  test:  {n_te:,} samples ({n_te/N*100:.0f}%)  t={t[val_end]:.1f}→{t[-1]:.1f}s")

    # ── Normalize on train ────────────────────────────────────
    mu  = X[mask_tr].mean(0).astype(np.float32)
    std = (X[mask_tr].std(0) + EPS).astype(np.float32)
    X_norm = (X - mu) / std

    # Norm check — สำคัญสำหรับ choro split
    fi = feat_names.index("phase_mu30")
    tr_min = float(X_norm[mask_tr, fi].min())
    tr_max = float(X_norm[mask_tr, fi].max())
    te_min = float(X_norm[mask_te, fi].min())
    te_max = float(X_norm[mask_te, fi].max())
    in_range = (te_min >= tr_min - 0.3) and (te_max <= tr_max + 0.3)
    flag = "✅ IN RANGE" if in_range else "⚠️  OUT OF RANGE (distribution shift)"
    print(f"\n[Norm check — phase_mu30]")
    print(f"  train=[{tr_min:.2f},{tr_max:.2f}]  test=[{te_min:.2f},{te_max:.2f}]  {flag}")
    if not in_range:
        print(f"  → test เจอ phase ที่ train ไม่เคยเห็น → R²_test อาจต่ำ")

    # ── Datasets ──────────────────────────────────────────────
    win     = WIN_SIZE if USE_GRU else 1
    tr_idx  = np.where(mask_tr)[0][::5].tolist()
    val_idx = np.where(mask_val)[0][::1].tolist()

    tr_ds   = SlowDriftDataset(X_norm, y_slow, win, tr_idx,  USE_GRU)
    val_ds  = SlowDriftDataset(X_norm, y_slow, win, val_idx, USE_GRU)
    tr_ldr  = DataLoader(tr_ds,  batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ldr = DataLoader(val_ds, batch_size=2048,       shuffle=False, num_workers=0)

    print(f"\n[Data]  train_windows={len(tr_ds):,}  val_windows={len(val_ds):,}")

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
        "use_gru":     USE_GRU,
        "win_size":    win,
        "C_hat":       C_hat,
        "fn_ref":      FN_REF_HZ,
        "Qm_ref":      QM_REF,
        "version":     "v4c_choro",
        "split":       f"choro_{TRAIN_FRAC}/{VAL_FRAC}",
    }, os.path.join(OUT_DIR, "slow_model_v4c.pt"))

    # ── Predict ───────────────────────────────────────────────
    delta_raw  = predict_full(model, X_norm, win, USE_GRU, device)
    A_slow_hat = A_phys_ref * np.exp(delta_raw)   # ← raw ตรงๆ ไม่ smooth
    fast_res   = A_clean - A_slow_hat

    # ── Metrics ───────────────────────────────────────────────
    def met(name, mask):
        r2d  = r2(y_slow,  delta_raw,  mask)
        r2a  = r2(A_clean, A_slow_hat, mask)
        rmse = float(np.sqrt(np.mean((A_clean[mask] - A_slow_hat[mask])**2)))
        rel  = float(np.mean(np.abs(A_clean[mask] - A_slow_hat[mask])
                             / (A_clean[mask] + EPS)) * 100)
        print(f"  {name:<6}  R2_delta={r2d:>7.4f}  R2_amp={r2a:>7.4f}  "
              f"RMSE={rmse:.5f}  rel%={rel:.2f}%")
        return r2d, r2a

    print(f"\n[Eval — Chronological split, delta_RAW]")
    print(f"  {'Split':<6}  {'R2_delta':>9}  {'R2_amp':>8}  {'RMSE':>10}  {'rel%':>6}")
    print(f"  {'-'*52}")
    r2d_tr,  r2a_tr  = met("train", mask_tr)
    r2d_val, r2a_val = met("val",   mask_val)
    r2d_te,  r2a_te  = met("test",  mask_te)

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({
            "version": "v4c_choro",
            "split": f"choro_{TRAIN_FRAC}/{VAL_FRAC}",
            "R2_delta": {"train": r2d_tr, "val": r2d_val, "test": r2d_te},
            "R2_amp":   {"train": r2a_tr, "val": r2a_val, "test": r2a_te},
            "fast_res_std": float(fast_res.std()),
        }, f, indent=2)

    split_label = np.where(mask_tr, "train", np.where(mask_val, "val", "test"))
    pd.DataFrame({
        "t":             t,
        "A_clean":       A_clean,
        "A_phys_ref":    A_phys_ref,
        "delta_true":    y_slow,
        "delta_raw":     delta_raw,
        "A_slow_hat":    A_slow_hat,
        "residual_fast": fast_res,
        "split":         split_label,
    }).to_csv(os.path.join(OUT_DIR, "predictions_v4c.csv"), index=False)

    # ── Plots ─────────────────────────────────────────────────
    COL = {"train": "#2ECC71", "val": "#F39C12", "test": "#E74C3C"}

    # p0: Training curve
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(history["train"], lw=1.2, color="#3498DB", label="train")
    ax1.plot(history["val"],   lw=1.2, color="#E74C3C", label="val")
    ax1.set_ylabel("Loss"); ax1.legend(); ax1.grid(True, alpha=0.25)
    ax1.set_title(f"Slow v4c (Choro {TRAIN_FRAC*100:.0f}/{VAL_FRAC*100:.0f}/{(1-TRAIN_FRAC-VAL_FRAC)*100:.0f}) — Training Curve")
    ax2.semilogy(history["lr"], lw=1.0, color="#2ECC71")
    ax2.set_ylabel("LR"); ax2.set_xlabel("Epoch"); ax2.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_training_curve.png"), dpi=150); plt.close()

    # p1: Full prediction (4 rows)
    fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=True)

    # Row 0: Amplitude
    for sp, col in COL.items():
        m = {"train": mask_tr, "val": mask_val, "test": mask_te}[sp]
        axes[0].scatter(t[m], A_clean[m],    s=0.3, color="#3498DB", alpha=0.3)
        axes[0].scatter(t[m], A_slow_hat[m], s=0.3, color=col,       alpha=0.5)
    axes[0].plot(t, A_phys_ref, lw=0.8, color="#95A5A6", ls="--", alpha=0.5, label="A_phys_ref")
    axes[0].plot(t, A_slow_hat, lw=1.2, color="#E74C3C",            label="A_slow_hat (delta_raw)")
    axes[0].plot(t, A_clean,    lw=0.8, color="#3498DB", alpha=0.6,  label="A_clean")
    # เส้นแบ่ง split
    axes[0].axvline(t[train_end], color="#F39C12", lw=1.0, ls="--", alpha=0.7, label="train|val")
    axes[0].axvline(t[val_end],   color="#E74C3C", lw=1.0, ls="--", alpha=0.7, label="val|test")
    legend_h = [Patch(color=c, label=s) for s, c in COL.items()] + [
        plt.Line2D([0],[0], color="#3498DB", label="A_clean"),
        plt.Line2D([0],[0], color="#E74C3C", label="A_slow_hat")]
    axes[0].legend(handles=legend_h, fontsize=7, ncol=5)
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title(f"Slow v4c (Choro)  |  "
                      f"R²_amp: train={r2a_tr:.3f}  val={r2a_val:.3f}  test={r2a_te:.3f}")
    axes[0].grid(True, alpha=0.25)

    # Row 1: delta
    axes[1].plot(t, y_slow,    lw=0.4, color="#3498DB", alpha=0.5, label="delta true")
    axes[1].plot(t, delta_raw, lw=0.8, color="#E74C3C", alpha=0.7, label="delta raw (ใช้จริง)")
    axes[1].axvline(t[train_end], color="#F39C12", lw=1.0, ls="--", alpha=0.7)
    axes[1].axvline(t[val_end],   color="#E74C3C", lw=1.0, ls="--", alpha=0.7)
    axes[1].axhline(0, color="k", lw=0.5, ls="--")
    axes[1].set_ylabel("log(A_clean/A_phys_ref)")
    axes[1].set_title(f"R²_delta: train={r2d_tr:.3f}  val={r2d_val:.3f}  test={r2d_te:.3f}")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

    # Row 2: Phase overlay
    if "phase_mu30" in df.columns:
        ph_deg = np.degrees(df["phase_mu30"].values)
        ax2b   = axes[2].twinx()
        axes[2].plot(t, ph_deg, lw=1.2, color="#C678DD",
                     label=f"phase_mu30 (°)  range=[{ph_deg.min():.1f}°,{ph_deg.max():.1f}°]")
        ax2b.plot(t, A_clean, lw=0.8, color="#3498DB", alpha=0.4, label="A_clean")
        axes[2].axvline(t[train_end], color="#F39C12", lw=1.0, ls="--", alpha=0.7)
        axes[2].axvline(t[val_end],   color="#E74C3C", lw=1.0, ls="--", alpha=0.7)
        axes[2].set_ylabel("Phase V-I (°)", color="#C678DD")
        ax2b.set_ylabel("A_clean (µm)", color="#3498DB")
        axes[2].set_title("phase_mu30 (absolute — choro: test เจอ phase สูง ถ้า OUT OF RANGE จะมีปัญหา)")
        axes[2].legend(loc="upper left", fontsize=8)
        ax2b.legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.25)

    # Row 3: Fast residual
    for sp, col in COL.items():
        m = {"train": mask_tr, "val": mask_val, "test": mask_te}[sp]
        axes[3].scatter(t[m], fast_res[m], s=0.3, color=col, alpha=0.4)
    axes[3].axhline(0, color="k", lw=0.8, ls="--")
    ma_res = pd.Series(fast_res).rolling(500, center=True, min_periods=1).mean().to_numpy()
    axes[3].plot(t, ma_res, lw=1.5, color="k", alpha=0.7,
                 label=f"500-sample MA  std={fast_res.std():.5f}")
    axes[3].axvline(t[train_end], color="#F39C12", lw=1.0, ls="--", alpha=0.7)
    axes[3].axvline(t[val_end],   color="#E74C3C", lw=1.0, ls="--", alpha=0.7)
    axes[3].set_ylabel("A_clean − A_slow_hat (µm)")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_title("Fast residual — MA ≈ 0 ตลอด = พร้อม Phase 3")
    legend_h2 = [Patch(color=c, label=s) for s, c in COL.items()]
    axes[3].legend(handles=legend_h2 + [plt.Line2D([0],[0], color="k", label="MA")], fontsize=8)
    axes[3].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p1_prediction_full.png"), dpi=150); plt.close()

    # ── Summary ───────────────────────────────────────────────
    print(f"\n{'='*64}")
    print(f"  SUMMARY — v4c Chronological Split")
    print(f"  train={TRAIN_FRAC*100:.0f}%  val={VAL_FRAC*100:.0f}%  test={(1-TRAIN_FRAC-VAL_FRAC)*100:.0f}%")
    print(f"{'='*64}")
    print(f"  R²_amp:   train={r2a_tr:.4f}  val={r2a_val:.4f}  test={r2a_te:.4f}")
    print(f"  R²_delta: train={r2d_tr:.4f}  val={r2d_val:.4f}  test={r2d_te:.4f}")
    print(f"  fast residual std = {fast_res.std():.5f}")
    print()
    print(f"  เทียบกับ v4b (interleaved):")
    print(f"    v4b: R²_amp test=0.8803  R²_delta test=0.8027")
    print(f"    v4c: R²_amp test={r2a_te:.4f}  R²_delta test={r2d_te:.4f}")
    delta_r2 = r2a_te - 0.8803
    arrow = "↑" if delta_r2 > 0 else "↓"
    print(f"    Change: {arrow}{abs(delta_r2):.4f}")
    print()
    if not in_range:
        print(f"  ⚠️  phase_mu30 ของ test อยู่นอก range ของ train")
        print(f"     → ถ้า test แย่กว่า v4b นี่คือสาเหตุ")
    print(f"\n  Outputs: {OUT_DIR}")
    print(f"    slow_model_v4c.pt")
    print(f"    predictions_v4c.csv")
    print(f"    p0_training_curve.png")
    print(f"    p1_prediction_full.png")
    print(f"{'='*64}\n")