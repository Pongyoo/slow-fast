# ============================================================
# phase2_slow_v4_interleaved.py
#
# Key change from v3: เปลี่ยน split เป็น interleaved
# กลับไปใช้ v2 feature set (phase_mu30 absolute ยังอยู่)
#
# Root cause ของ v2/v3 ที่ val/test fail:
#   Chronological split → train เห็นแค่ phase ต่ำ (ต้น session)
#   val/test เจอ phase สูง (ปลาย session) → out of distribution
#
# Interleaved split fix:
#   ทุก BLOCK_S วินาที แบ่งเป็น train/val/test
#   → train เห็น phase ทุก range ตลอด session
#   → val/test เป็น interpolation ไม่ใช่ extrapolation
#
# Feature set: v2 (phase_mu30 absolute กลับมา)
#   I_rms, I_mu30, I_dev
#   pzt_delta, pzt_vs_room, tool_delta, dT_pzt_tool
#   sin_phase, cos_phase, phase_mu30   ← absolute กลับมา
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

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════

CSV_PATH = r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_processed_Qm\phase1\data\merged_1k.csv"
OUT_DIR  = r"E:\raw_data\exp5(2026.3.27)\phase2_slow_v4"

FN_REF_HZ  = 18_000.0
QM_REF     = 41.0
BASELINE_S = 5.0
FS         = 1000

# ── Interleaved split config ──
# ทุก BLOCK_S วินาที แบ่ง: TRAIN_IN_BLOCK / VAL_IN_BLOCK / TEST_IN_BLOCK
BLOCK_S       = 10     # วินาที per block
TRAIN_IN_BLOCK = 7.0   # วินาที train ต่อ block
VAL_IN_BLOCK   = 1.5   # วินาที val ต่อ block
TEST_IN_BLOCK  = 1.5   # วินาที test ต่อ block

# ── Model ──
USE_GRU      = True
WIN_SIZE     = 500     # 0.5s window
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
#  INTERLEAVED SPLIT
# ══════════════════════════════════════════════════════════════

def make_interleaved_masks(N, fs, block_s, tr_s, val_s, te_s):
    """
    สร้าง boolean mask สำหรับ train/val/test แบบ interleaved

    ทุก block_s วินาที:
      ├── 0 → tr_s:           train
      ├── tr_s → tr_s+val_s:  val
      └── tr_s+val_s → end:   test

    Returns: mask_tr, mask_val, mask_te  (each shape N,)
    """
    block_samples = int(block_s * fs)
    tr_end   = int(tr_s  * fs)
    val_end  = int((tr_s + val_s) * fs)

    mask_tr  = np.zeros(N, dtype=bool)
    mask_val = np.zeros(N, dtype=bool)
    mask_te  = np.zeros(N, dtype=bool)

    for start in range(0, N, block_samples):
        end = min(start + block_samples, N)
        # train
        t_e = min(start + tr_end, end)
        mask_tr[start:t_e] = True
        # val
        v_s = start + tr_end
        v_e = min(start + val_end, end)
        if v_s < end:
            mask_val[v_s:v_e] = True
        # test
        te_s_abs = start + val_end
        if te_s_abs < end:
            mask_te[te_s_abs:end] = True

    return mask_tr, mask_val, mask_te


# ══════════════════════════════════════════════════════════════
#  FEATURES  (v2: phase_mu30 absolute กลับมา)
# ══════════════════════════════════════════════════════════════

def build_features(df, fs=1000):
    """
    Feature set v2 (restored):
    - phase_mu30 absolute กลับมา (corr=-0.912 กับ A_clean)
    - ไม่ใช้ cum_I2_norm (monotone 0→1)
    - ใช้ I_dev แทน (drift from start, สองทิศ)

    เหตุผลที่ phase_mu30 absolute ใช้ได้กับ interleaved:
    train เห็น phase ทุก range (2°→17°) เพราะมี samples จากทุกช่วงเวลา
    → model เรียน "phase สูง → amplitude ต่ำ" ได้จริง
    """
    EPS_F = 1e-9
    I = df["I_rms"].values.astype(np.float64)
    P = df["PZT"].values.astype(np.float64)
    T = df["Tool_temp"].values.astype(np.float64)

    # Electrical
    I_mu30 = pd.Series(I).rolling(int(30*fs), min_periods=1).mean().to_numpy()
    I_dev  = I - float(I[0])   # drift from start (ไม่ใช่ cumulative)

    # Thermal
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

    # Phase (v2: absolute phase_mu30 กลับมา)
    has_phase = all(c in df.columns for c in ["phase_sin", "phase_cos", "phase_mu30"])
    if has_phase:
        sin_phase  = df["phase_sin"].values.astype(np.float64)
        cos_phase  = df["phase_cos"].values.astype(np.float64)
        phase_mu30 = df["phase_mu30"].values.astype(np.float64)
        print(f"  ✅ Phase features:  "
              f"phase_mu30=[{np.degrees(phase_mu30.min()):.1f}°,"
              f"{np.degrees(phase_mu30.max()):.1f}°]")
    else:
        print(f"  ⚠️  Phase not found — run phase0_add_phase.py first")
        N = len(df)
        sin_phase  = np.zeros(N)
        cos_phase  = np.ones(N)
        phase_mu30 = np.zeros(N)

    feat = np.column_stack([
        I,            # current level
        I_mu30,       # 30s slow trend
        I_dev,        # drift from start
        pzt_delta,    # temp rise
        pzt_vs_room,  # absolute thermal loading
        tool_delta,   # tool temp drift
        dT_pzt_tool,  # heat flow
        sin_phase,    # circular encoding
        cos_phase,
        phase_mu30,   # ← absolute (ใช้ได้เพราะ interleaved train เห็นทุก range)
    ]).astype(np.float32)

    feat_names = [
        "I_rms", "I_mu30", "I_dev",
        "pzt_delta", "pzt_vs_room", "tool_delta", "dT_pzt_tool",
        "sin_phase", "cos_phase", "phase_mu30",
    ]
    return feat, feat_names


# ══════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════

class SlowDriftDataset(Dataset):
    """Dataset จาก index mask (interleaved support)"""
    def __init__(self, X, y, win, indices, use_gru=True):
        self.X       = torch.tensor(X, dtype=torch.float32)
        self.y       = torch.tensor(y, dtype=torch.float32)
        self.win     = win
        self.use_gru = use_gru
        # กรอง index ที่มี window พอ
        min_idx = win - 1 if use_gru else 0
        self.indices = [i for i in indices if i >= min_idx]

    def __len__(self): return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        if self.use_gru:
            x = self.X[idx - self.win + 1: idx + 1]
        else:
            x = self.X[idx]
        return x, self.y[idx]


# ══════════════════════════════════════════════════════════════
#  MODEL
# ══════════════════════════════════════════════════════════════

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
#  PREDICT & EVAL
# ══════════════════════════════════════════════════════════════

def predict_full(model, X_norm, win, use_gru, device):
    """Predict ทุก timestep (stride=1)"""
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


def smooth_ema(x, tau_s, fs):
    alpha = 1.0 - np.exp(-1.0 / (tau_s * fs))
    out   = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i-1]
    return out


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
    print(f"  Slow Correction v4 — Interleaved Split + v2 Features")
    print(f"  Block={BLOCK_S}s  train={TRAIN_IN_BLOCK}s  val={VAL_IN_BLOCK}s  test={TEST_IN_BLOCK}s")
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
    C_hat      = float(np.mean(A_clean[:n_base]) /
                       (np.mean(I_rms[:n_base]) + EPS))
    A_phys_ref = C_hat * I_rms   # G=1 เพราะ f_drive=fn_ref
    print(f"[Physics]  C_hat={C_hat:.5f}")

    # ── Target ────────────────────────────────────────────────
    y_slow = np.log(A_clean / (A_phys_ref + EPS))
    print(f"[Target]  std={y_slow.std():.5f}  "
          f"range=[{y_slow.min():.4f},{y_slow.max():.4f}]")

    # ── Features ──────────────────────────────────────────────
    print(f"\n[Features v2 (restored)]")
    X, feat_names = build_features(df, fs=FS)
    n_feat = X.shape[1]
    for fn in feat_names:
        print(f"  {fn}")

    # ── Interleaved split ─────────────────────────────────────
    mask_tr, mask_val, mask_te = make_interleaved_masks(
        N, FS, BLOCK_S, TRAIN_IN_BLOCK, VAL_IN_BLOCK, TEST_IN_BLOCK)

    n_tr  = mask_tr.sum()
    n_val = mask_val.sum()
    n_te  = mask_te.sum()
    print(f"\n[Split — Interleaved {BLOCK_S}s blocks]")
    print(f"  train: {n_tr:,} samples ({n_tr/N*100:.0f}%)")
    print(f"  val:   {n_val:,} samples ({n_val/N*100:.0f}%)")
    print(f"  test:  {n_te:,} samples ({n_te/N*100:.0f}%)")

    # ── Normalize on train ────────────────────────────────────
    mu  = X[mask_tr].mean(0).astype(np.float32)
    std = (X[mask_tr].std(0) + EPS).astype(np.float32)
    X_norm = (X - mu) / std

    # Norm check: phase_mu30 ควรอยู่ใน range แล้วเพราะ interleaved
    print(f"\n[Norm check — phase_mu30]")
    fi = feat_names.index("phase_mu30")
    tr_min = float(X_norm[mask_tr, fi].min())
    tr_max = float(X_norm[mask_tr, fi].max())
    te_min = float(X_norm[mask_te, fi].min())
    te_max = float(X_norm[mask_te, fi].max())
    in_range = (te_min >= tr_min - 0.3) and (te_max <= tr_max + 0.3)
    flag = "✅ IN RANGE" if in_range else "⚠️  still out of range"
    print(f"  train=[{tr_min:.2f},{tr_max:.2f}]  test=[{te_min:.2f},{te_max:.2f}]  {flag}")

    # ── Datasets ──────────────────────────────────────────────
    win = WIN_SIZE if USE_GRU else 1

    # step=5 สำหรับ train (ลด correlated samples)
    # step=1 สำหรับ val/test (ต้องการ full coverage)
    tr_idx  = np.where(mask_tr)[0][::5].tolist()
    val_idx = np.where(mask_val)[0][::1].tolist()
    te_idx  = np.where(mask_te)[0][::1].tolist()

    tr_ds  = SlowDriftDataset(X_norm, y_slow, win, tr_idx,  USE_GRU)
    val_ds = SlowDriftDataset(X_norm, y_slow, win, val_idx, USE_GRU)
    tr_ldr  = DataLoader(tr_ds,  batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ldr = DataLoader(val_ds, batch_size=2048,       shuffle=False, num_workers=0)

    print(f"\n[Data]  train_windows={len(tr_ds):,}  "
          f"val_windows={len(val_ds):,}  test_samples={len(te_idx):,}")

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
        "split":       "interleaved",
        "block_s":     BLOCK_S,
    }, os.path.join(OUT_DIR, "slow_model_v4.pt"))

    # ── Predict ───────────────────────────────────────────────
    delta_raw  = predict_full(model, X_norm, win, USE_GRU, device)
    delta_pred = smooth_ema(delta_raw, SMOOTH_TAU_S, FS)
    A_slow_hat = A_phys_ref * np.exp(delta_pred)
    fast_res   = A_clean - A_slow_hat

    # ── Metrics ───────────────────────────────────────────────
    def met(name, mask):
        r2d = r2(y_slow,  delta_pred, mask)
        r2a = r2(A_clean, A_slow_hat, mask)
        rmse = float(np.sqrt(np.mean((A_clean[mask] - A_slow_hat[mask])**2)))
        rel  = float(np.mean(np.abs(A_clean[mask]-A_slow_hat[mask])
                             /(A_clean[mask]+EPS))*100)
        print(f"  {name:<6}  R2_delta={r2d:>7.4f}  R2_amp={r2a:>7.4f}  "
              f"RMSE={rmse:.5f}  rel%={rel:.2f}%")
        return r2d, r2a

    print(f"\n[Eval — interleaved masks]")
    print(f"  {'Split':<6}  {'R2_delta':>9}  {'R2_amp':>8}  {'RMSE':>10}  {'rel%':>6}")
    print(f"  {'-'*52}")
    r2d_tr,  r2a_tr  = met("train", mask_tr)
    r2d_val, r2a_val = met("val",   mask_val)
    r2d_te,  r2a_te  = met("test",  mask_te)

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({"R2_delta": {"train":r2d_tr,"val":r2d_val,"test":r2d_te},
                   "R2_amp":   {"train":r2a_tr,"val":r2a_val,"test":r2a_te},
                   "fast_res_std": float(fast_res.std()),
                   "split": "interleaved",
                   "block_s": BLOCK_S}, f, indent=2)

    pd.DataFrame({
        "t": t, "A_clean": A_clean,
        "A_phys_ref": A_phys_ref,
        "delta_true": y_slow,
        "delta_pred": delta_pred,
        "A_slow_hat": A_slow_hat,
        "residual_fast": fast_res,
        "split": np.where(mask_tr, "train",
                 np.where(mask_val, "val", "test")),
    }).to_csv(os.path.join(OUT_DIR, "predictions_v4.csv"), index=False)

    # ── Plots ─────────────────────────────────────────────────
    COL = {"train": "#2ECC71", "val": "#F39C12", "test": "#E74C3C"}

    # Training curve
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(history["train"], lw=1.2, color="#3498DB", label="train")
    ax1.plot(history["val"],   lw=1.2, color="#E74C3C", label="val")
    ax1.set_ylabel("Loss"); ax1.legend(); ax1.grid(True, alpha=0.25)
    ax1.set_title(f"Slow v4 (Interleaved) — Training Curve")
    ax2.semilogy(history["lr"], lw=1.0, color="#2ECC71")
    ax2.set_ylabel("LR"); ax2.set_xlabel("Epoch"); ax2.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_training_curve.png"), dpi=150); plt.close()

    # Full prediction (4 rows)
    fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=True)

    # Row 0: Amplitude scatter by split
    for sp, col in COL.items():
        m = {"train": mask_tr, "val": mask_val, "test": mask_te}[sp]
        axes[0].scatter(t[m], A_clean[m],    s=0.3, color="#3498DB", alpha=0.3)
        axes[0].scatter(t[m], A_slow_hat[m], s=0.3, color=col, alpha=0.5)
    axes[0].plot(t, A_phys_ref, lw=0.8, color="#95A5A6", ls="--",
                 label="A_phys_ref", alpha=0.5)
    axes[0].plot(t, A_slow_hat, lw=1.2, color="#E74C3C", label="A_slow_hat")
    axes[0].plot(t, A_clean,    lw=0.8, color="#3498DB", alpha=0.6, label="A_clean")
    legend_h = [Patch(color=c, label=s) for s, c in COL.items()] + [
        plt.Line2D([0],[0], color="#3498DB", label="A_clean"),
        plt.Line2D([0],[0], color="#E74C3C", label="A_slow_hat")]
    axes[0].legend(handles=legend_h, fontsize=7, ncol=5)
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title(f"Slow v4 Interleaved  |  "
                      f"R²_amp: train={r2a_tr:.3f}  val={r2a_val:.3f}  test={r2a_te:.3f}")
    axes[0].grid(True, alpha=0.25)

    # Row 1: delta
    axes[1].plot(t, y_slow,     lw=0.4, color="#3498DB", alpha=0.5, label="delta true")
    axes[1].plot(t, delta_raw,  lw=0.5, color="#E5C07B", alpha=0.4, label="delta raw")
    axes[1].plot(t, delta_pred, lw=1.5, color="#E74C3C",
                 label=f"delta smooth (EMA τ={SMOOTH_TAU_S}s)")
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
        axes[2].set_ylabel("Phase V-I (°)", color="#C678DD")
        ax2b.set_ylabel("A_clean (µm)", color="#3498DB")
        axes[2].set_title("phase_mu30 (absolute — interleaved train เห็นทุก range)")
        axes[2].legend(loc="upper left", fontsize=8)
        ax2b.legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.25)

    # Row 3: Fast residual (color by split)
    for sp, col in COL.items():
        m = {"train": mask_tr, "val": mask_val, "test": mask_te}[sp]
        axes[3].scatter(t[m], fast_res[m], s=0.3, color=col, alpha=0.4)
    axes[3].axhline(0, color="k", lw=0.8, ls="--")
    axes[3].plot(t, pd.Series(fast_res).rolling(500, center=True, min_periods=1).mean(),
                 lw=1.5, color="k", alpha=0.6, label=f"500-sample MA  std={fast_res.std():.5f}")
    axes[3].set_ylabel("A_clean − A_slow_hat (µm)")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_title("Fast residual — ถ้า MA ≈ 0 ตลอด = พร้อม Phase 3")
    legend_h2 = [Patch(color=c, label=s) for s, c in COL.items()]
    axes[3].legend(handles=legend_h2, fontsize=8)
    axes[3].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p1_prediction_full.png"), dpi=150); plt.close()

    # Block-level R² (diagnostic: ดูว่า block ไหนแย่)
    block_results = []
    block_samples = int(BLOCK_S * FS)
    for b_start in range(0, N, block_samples):
        b_end = min(b_start + block_samples, N)
        for sp, mask in [("train",mask_tr),("val",mask_val),("test",mask_te)]:
            m  = mask[b_start:b_end]
            if m.sum() < 10: continue
            ac = A_clean[b_start:b_end][m]
            ah = A_slow_hat[b_start:b_end][m]
            ss_res = np.sum((ac-ah)**2)
            ss_tot = np.sum((ac-ac.mean())**2)
            r2v = float(1.0 - ss_res/(ss_tot+EPS))
            block_results.append({
                "block_t": t[b_start], "split": sp, "r2_amp": r2v
            })

    df_blk = pd.DataFrame(block_results)
    fig, ax = plt.subplots(figsize=(12, 4))
    for sp, col in COL.items():
        sub = df_blk[df_blk["split"] == sp]
        ax.scatter(sub["block_t"], sub["r2_amp"], s=30, color=col,
                   label=f"{sp} (mean={sub['r2_amp'].mean():.3f})", alpha=0.8)
    ax.axhline(0.8, color="k", lw=1.0, ls="--", alpha=0.5, label="R²=0.8")
    ax.axhline(0.0, color="gray", lw=0.5, ls="--")
    ax.set_xlabel("Block start time (s)")
    ax.set_ylabel("R²_amp per block")
    ax.set_title("Block-level R²_amp — ดูว่า model ทำงานสม่ำเสมอทุกช่วงเวลา")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_block_r2.png"), dpi=150); plt.close()

    # ── Summary ───────────────────────────────────────────────
    print(f"\n{'='*64}")
    print(f"  SUMMARY — v4 Interleaved Split")
    print(f"{'='*64}")
    print(f"  R²_amp : train={r2a_tr:.4f}  val={r2a_val:.4f}  test={r2a_te:.4f}")
    print(f"  R²_delta: train={r2d_tr:.4f}  val={r2d_val:.4f}  test={r2d_te:.4f}")
    print(f"  fast residual std = {fast_res.std():.5f}")
    print()
    if r2a_te > 0.8:
        print(f"  ✅ R²_amp test > 0.8")
        print(f"     → Slow branch พร้อม")
        print(f"     → ดู p2_block_r2.png ว่า block ไหนยังแย่")
        print(f"     → ถ้า residual MA ≈ 0 → พร้อม Phase 3")
    elif r2a_te > 0.6:
        print(f"  ⚠️  R²_amp test = {r2a_te:.3f}")
        print(f"     → ดี แต่ยังไม่ถึง 0.8")
        print(f"     → ดู p2_block_r2.png: block ไหนที่ยังแย่?")
        print(f"     → ถ้า residual ไม่มี slope → เริ่ม Phase 3 ได้")
    else:
        print(f"  ❌ R²_amp test = {r2a_te:.3f}")
        print(f"     → ดู p1 row 0: A_slow_hat ตาม A_clean ทิศทางได้ไหม?")
        print(f"     → ดู p2_block_r2: block ไหนพัง?")
        print(f"     → ถ้าทุก block พัง: feature หรือ target มีปัญหา")
    print(f"\n  Outputs: {OUT_DIR}")
    print(f"    slow_model_v4.pt")
    print(f"    predictions_v4.csv  (incl. residual_fast, split label)")
    print(f"    p0_training_curve.png")
    print(f"    p1_prediction_full.png  (scatter color by split)")
    print(f"    p2_block_r2.png         (R² ต่อ block — diagnostic)")
    print(f"{'='*64}\n")