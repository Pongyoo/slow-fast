# ============================================================
# phase3_fast_residual.py
#
# Fast residual correction branch
# Input:  predictions_v4.csv จาก phase2_slow_v4_interleaved.py
# Target: residual_fast = A_clean - A_slow_hat
#
# Architecture: MLP เล็ก (point-wise, ไม่ต้องการ temporal memory ยาว)
# เหตุผล: fast residual คือ local/periodic fluctuation
#         ไม่ใช่ long-term drift → MLP ก็พอ ถ้าไม่พอค่อยเปลี่ยนเป็น GRU
#
# Features สำหรับ fast model (short-term, local):
#   I_rms           — current level (fast fluctuation)
#   I_dev_short     — I_rms - I_mu5 (deviation จาก 5s mean)
#   I_std5          — rolling std 5s (local variability)
#   sin_phase       — phase circular encoding
#   cos_phase
#   phase_dev       — phase - phase_mu30 (fast phase deviation)
#
# Final output:
#   A_final = A_slow_hat + delta_fast_pred
#   รายงาน 3 ชั้น: A_phys → A_slow → A_final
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

# ใช้ predictions จาก slow v4 (interleaved)
PRED_CSV = r"E:\raw_data\exp5(2026.3.27)\phase2_slow_v4\predictions_v4.csv"

# CSV ดั้งเดิม (ต้องการ phase features)
ORIG_CSV = r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_processed_Qm\phase1\data\merged_1k.csv"

OUT_DIR  = r"E:\raw_data\exp5(2026.3.27)\phase3_fast"

FS = 1000

# ── Fast model ──
# MLP ก่อน — ถ้าไม่พอค่อยเปลี่ยนเป็น GRU
USE_GRU     = False   # เริ่มด้วย MLP ก่อน
WIN_SIZE    = 200      # ใช้เฉพาะถ้า USE_GRU=True
HIDDEN      = 64
DROPOUT     = 0.20
LR          = 3e-4
WEIGHT_DECAY= 1e-3
EPOCHS      = 200
PATIENCE    = 20
BATCH_SIZE  = 1024

# ── Split: ใช้ split label จาก predictions_v4.csv ──
# train/val/test แบบ interleaved เหมือน slow v4
# เพื่อให้ fast model เห็น residual pattern ทุกช่วงเวลาด้วย

EPS = 1e-9

# ══════════════════════════════════════════════════════════════
#  FEATURES (fast, local, short-term)
# ══════════════════════════════════════════════════════════════

def build_fast_features(df_pred, df_orig, fs=1000):
    """
    Fast features: local deviation จาก slow trend
    ไม่ใช้ I_mu30 หรือ phase_mu30 (slow features)
    ใช้ deviation ออกจาก slow baseline แทน

    เหตุผล:
    Fast residual เกิดจาก local fluctuation ที่ slow branch จับไม่ได้
    Feature ควรบอก "ตอนนี้ต่างจาก slow baseline ยังไง"
    ไม่ใช่บอก absolute level ของ slow trend
    """
    EPS_F = 1e-9
    N   = len(df_pred)
    I   = df_orig["I_rms"].values.astype(np.float64)[:N]

    # ── Electrical fast features ──────────────────────────────
    # Short rolling mean (5s) — local electrical baseline
    I_mu5   = pd.Series(I).rolling(int(5*fs), min_periods=1).mean().to_numpy()
    I_mu30  = pd.Series(I).rolling(int(30*fs), min_periods=1).mean().to_numpy()

    # Fast deviation จาก short baseline
    I_dev_short = I - I_mu5        # deviation จาก 5s mean (fast)
    I_dev_slow  = I_mu5 - I_mu30   # medium-term deviation

    # Rolling std (local variability indicator)
    I_std5  = pd.Series(I).rolling(int(5*fs),  min_periods=1).std(ddof=0).fillna(0).to_numpy()
    I_std1  = pd.Series(I).rolling(int(1*fs),  min_periods=1).std(ddof=0).fillna(0).to_numpy()

    # ── Phase fast features ───────────────────────────────────
    has_phase = all(c in df_orig.columns for c in ["phase_sin", "phase_cos",
                                                     "phase_VI", "phase_mu30"])
    if has_phase:
        sin_phase  = df_orig["phase_sin"].values.astype(np.float64)[:N]
        cos_phase  = df_orig["phase_cos"].values.astype(np.float64)[:N]
        phase_raw  = df_orig["phase_VI"].values.astype(np.float64)[:N]
        phase_mu30 = df_orig["phase_mu30"].values.astype(np.float64)[:N]

        # Fast phase deviation = instantaneous phase - slow trend
        phase_dev = phase_raw - phase_mu30

        print(f"  ✅ Phase features loaded")
        print(f"     phase_dev range: [{np.degrees(phase_dev.min()):.1f}°,"
              f"{np.degrees(phase_dev.max()):.1f}°]")
    else:
        print(f"  ⚠️  Phase not found — using zeros for phase features")
        sin_phase  = np.zeros(N)
        cos_phase  = np.ones(N)
        phase_dev  = np.zeros(N)

    # ── Delta slow (เป็น input hint ว่า slow branch predict เท่าไหร่) ──
    delta_slow_pred = df_pred["delta_pred"].values.astype(np.float64)[:N]

    feat = np.column_stack([
        I,              # absolute current level
        I_dev_short,    # fast electrical deviation (I - I_mu5)
        I_dev_slow,     # medium deviation (I_mu5 - I_mu30)
        I_std5,         # local variability 5s
        I_std1,         # local variability 1s (เร็วกว่า)
        sin_phase,      # phase circular encoding
        cos_phase,
        phase_dev,      # fast phase deviation จาก slow trend
        delta_slow_pred,# slow prediction (เป็น conditioning ว่าตอนนี้อยู่จุดไหน)
    ]).astype(np.float32)

    feat_names = [
        "I_rms", "I_dev_short", "I_dev_slow",
        "I_std5", "I_std1",
        "sin_phase", "cos_phase", "phase_dev",
        "delta_slow_pred",
    ]
    return feat, feat_names

# ══════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════

class FastDS(Dataset):
    """Point-wise dataset (MLP) หรือ sliding window (GRU)"""
    def __init__(self, X, y, win, indices, use_gru=False):
        self.X       = torch.tensor(X, dtype=torch.float32)
        self.y       = torch.tensor(y, dtype=torch.float32)
        self.win     = win
        self.use_gru = use_gru
        min_idx      = win - 1 if use_gru else 0
        self.idx     = [i for i in indices if i >= min_idx]

    def __len__(self): return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        if self.use_gru:
            x = self.X[j - self.win + 1: j + 1]
        else:
            x = self.X[j]
        return x, self.y[j]

# ══════════════════════════════════════════════════════════════
#  MODELS
# ══════════════════════════════════════════════════════════════

class FastMLP(nn.Module):
    """MLP สำหรับ fast residual — simple and fast"""
    def __init__(self, n_feat, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_feat, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class FastGRU(nn.Module):
    """GRU สำหรับ fast residual — ถ้า MLP ไม่พอ"""
    def __init__(self, n_feat, hidden, dropout):
        super().__init__()
        self.gru = nn.GRU(n_feat, hidden, num_layers=1,
                          batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        if x.dim() == 2:   # MLP-style input
            x = x.unsqueeze(1)
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)

# ══════════════════════════════════════════════════════════════
#  TRAIN
# ══════════════════════════════════════════════════════════════

def train_model(model, tr_ldr, val_ldr, device):
    opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="min", factor=0.5, patience=8, min_lr=1e-5)
    mse   = nn.MSELoss()
    best_val, best_state, wait = float("inf"), None, 0
    history = {"train": [], "val": [], "lr": []}

    for ep in range(1, EPOCHS + 1):
        model.train()
        ep_loss, n = 0.0, 0
        for xb, yb in tr_ldr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = mse(model(xb), yb)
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

# ══════════════════════════════════════════════════════════════
#  PREDICT
# ══════════════════════════════════════════════════════════════

def predict_all(model, X_norm, win, use_gru, device):
    N   = len(X_norm)
    ds  = FastDS(X_norm, np.zeros(N), win, list(range(N)), use_gru)
    ldr = DataLoader(ds, batch_size=4096, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for xb, _ in ldr:
            preds.append(model(xb.to(device)).cpu().numpy())
    y_pred = np.full(N, np.nan)
    offset = win - 1 if use_gru else 0
    y_pred[offset:] = np.concatenate(preds)
    if offset > 0:
        y_pred[:offset] = y_pred[offset]
    return y_pred


def r2(yt, yp, mask=None):
    if mask is not None:
        yt, yp = yt[mask], yp[mask]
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
    print(f"  Phase 3 — Fast Residual Model")
    print(f"  Model: {'GRU' if USE_GRU else 'MLP'}  hidden={HIDDEN}")
    print(f"  Device: {device}")
    print(f"{'='*64}")

    # ── Load slow predictions ──────────────────────────────────
    df_pred = pd.read_csv(PRED_CSV)
    df_orig = pd.read_csv(ORIG_CSV)

    N           = len(df_pred)
    t           = df_pred["t"].values.astype(np.float64)
    A_clean     = df_pred["A_clean"].values.astype(np.float64)
    A_phys_ref  = df_pred["A_phys_ref"].values.astype(np.float64)
    A_slow_hat  = df_pred["A_slow_hat"].values.astype(np.float64)
    residual    = df_pred["residual_fast"].values.astype(np.float64)
    split_label = df_pred["split"].values if "split" in df_pred.columns \
                  else np.array(["train"]*N)

    print(f"\n[Load]  N={N:,}  duration={t[-1]:.1f}s")
    print(f"  residual: mean={residual.mean():.5f}  std={residual.std():.5f}")
    print(f"  R²_amp (slow only): {r2(A_clean, A_slow_hat):.4f}")

    # ── Build masks from slow v4 split ────────────────────────
    mask_tr  = split_label == "train"
    mask_val = split_label == "val"
    mask_te  = split_label == "test"
    print(f"  Split: train={mask_tr.sum():,}  val={mask_val.sum():,}  "
          f"test={mask_te.sum():,}")

    # ── Fast target ────────────────────────────────────────────
    # ใช้ residual linear (A space) ไม่ใช่ log
    # เพราะ fast fluctuation เป็น additive ใน amplitude space
    y_fast = residual.copy()
    print(f"\n[Fast target]  std={y_fast.std():.5f}  "
          f"range=[{y_fast.min():.4f},{y_fast.max():.4f}]")

    # ── Features ──────────────────────────────────────────────
    print(f"\n[Features]")
    X, feat_names = build_fast_features(df_pred, df_orig, fs=FS)
    n_feat = X.shape[1]
    for fn in feat_names:
        print(f"  {fn}")

    # ── Normalize on train ────────────────────────────────────
    mu  = X[mask_tr].mean(0).astype(np.float32)
    std = (X[mask_tr].std(0) + EPS).astype(np.float32)
    X_norm = (X - mu) / std

    # ── Datasets ──────────────────────────────────────────────
    win    = WIN_SIZE if USE_GRU else 1
    tr_idx  = np.where(mask_tr)[0][::3].tolist()   # step=3 ลด correlation
    val_idx = np.where(mask_val)[0].tolist()
    te_idx  = np.where(mask_te)[0].tolist()

    tr_ds  = FastDS(X_norm, y_fast, win, tr_idx,  USE_GRU)
    val_ds = FastDS(X_norm, y_fast, win, val_idx, USE_GRU)
    tr_ldr  = DataLoader(tr_ds,  batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ldr = DataLoader(val_ds, batch_size=4096,       shuffle=False, num_workers=0)

    print(f"\n[Data]  train={len(tr_ds):,}  val={len(val_ds):,}  test={len(te_idx):,}")

    # ── Model ─────────────────────────────────────────────────
    if USE_GRU:
        model = FastGRU(n_feat, HIDDEN, DROPOUT).to(device)
    else:
        model = FastMLP(n_feat, HIDDEN, DROPOUT).to(device)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"[Model]  {'GRU' if USE_GRU else 'MLP'}  params={n_p}")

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
        "model_type":  "GRU" if USE_GRU else "MLP",
    }, os.path.join(OUT_DIR, "fast_model.pt"))

    # ── Predict ───────────────────────────────────────────────
    fast_pred = predict_all(model, X_norm, win, USE_GRU, device)

    # Final: A_final = A_slow_hat + fast_pred
    A_final = A_slow_hat + fast_pred

    # ── Metrics — 3 levels ────────────────────────────────────
    def met3(name, mask):
        # Level 1: Physics only
        r2_phys  = r2(A_clean[mask], A_phys_ref[mask])
        # Level 2: Slow branch
        r2_slow  = r2(A_clean[mask], A_slow_hat[mask])
        # Level 3: Final (slow + fast)
        r2_final = r2(A_clean[mask], A_final[mask])
        # Fast residual R²
        r2_fast  = r2(y_fast[mask],  fast_pred[mask])

        rmse_final = float(np.sqrt(np.mean((A_clean[mask]-A_final[mask])**2)))
        rel_final  = float(np.mean(np.abs(A_clean[mask]-A_final[mask])
                                   /(A_clean[mask]+EPS))*100)

        print(f"  {name:<6}  phys={r2_phys:>6.3f}  slow={r2_slow:>6.3f}  "
              f"fast={r2_fast:>6.3f}  final={r2_final:>6.3f}  "
              f"RMSE={rmse_final:.5f}  rel%={rel_final:.2f}%")
        return r2_phys, r2_slow, r2_fast, r2_final

    print(f"\n[Eval — 3 levels]")
    print(f"  {'Split':<6}  {'phys':>7}  {'slow':>7}  {'fast':>7}  "
          f"{'final':>7}  {'RMSE':>10}  {'rel%':>6}")
    print(f"  {'-'*62}")
    r2p_tr, r2s_tr, r2f_tr, r2fn_tr   = met3("train", mask_tr)
    r2p_val,r2s_val,r2f_val,r2fn_val  = met3("val",   mask_val)
    r2p_te, r2s_te, r2f_te, r2fn_te   = met3("test",  mask_te)

    # Save
    pd.DataFrame({
        "t":           t,
        "A_clean":     A_clean,
        "A_phys_ref":  A_phys_ref,
        "A_slow_hat":  A_slow_hat,
        "fast_pred":   fast_pred,
        "A_final":     A_final,
        "split":       split_label,
    }).to_csv(os.path.join(OUT_DIR, "predictions_final.csv"), index=False)

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({
            "model": "GRU" if USE_GRU else "MLP",
            "R2_physics": {"train":r2p_tr,"val":r2p_val,"test":r2p_te},
            "R2_slow":    {"train":r2s_tr,"val":r2s_val,"test":r2s_te},
            "R2_fast":    {"train":r2f_tr,"val":r2f_val,"test":r2f_te},
            "R2_final":   {"train":r2fn_tr,"val":r2fn_val,"test":r2fn_te},
        }, f, indent=2)

    # ══════════════════════════════════════════════════════════
    #  PLOTS
    # ══════════════════════════════════════════════════════════
    COL = {"train":"#2ECC71","val":"#F39C12","test":"#E74C3C"}

    # Training curve
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(history["train"], lw=1.2, color="#3498DB", label="train")
    ax1.plot(history["val"],   lw=1.2, color="#E74C3C", label="val")
    ax1.set_ylabel("MSE"); ax1.legend(); ax1.grid(True, alpha=0.25)
    ax1.set_title(f"Fast Model ({'GRU' if USE_GRU else 'MLP'}) — Training Curve")
    ax2.semilogy(history["lr"], lw=1.0, color="#2ECC71")
    ax2.set_ylabel("LR"); ax2.set_xlabel("Epoch"); ax2.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_training_curve.png"), dpi=150); plt.close()

    # Main: 3-level comparison (4 rows)
    fig, axes = plt.subplots(4, 1, figsize=(14, 14), sharex=True)

    # Row 0: ทั้ง 3 ระดับ + A_clean
    axes[0].plot(t, A_clean,    lw=0.7, color="#3498DB", alpha=0.8, label="A_clean (target)")
    axes[0].plot(t, A_phys_ref, lw=0.8, color="#95A5A6", ls=":",    label="A_phys_ref (physics)", alpha=0.7)
    axes[0].plot(t, A_slow_hat, lw=1.0, color="#F39C12", ls="--",   label="A_slow_hat (slow branch)")
    axes[0].plot(t, A_final,    lw=1.5, color="#E74C3C",             label="A_final (slow + fast)")
    for nm, col in COL.items():
        m = {"train":mask_tr,"val":mask_val,"test":mask_te}[nm]
        axes[0].scatter(t[m], A_clean[m], s=0.2, color=col, alpha=0.2)
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title(
        f"3-level hybrid model  |  "
        f"R²: phys={r2p_te:.3f} → slow={r2s_te:.3f} → final={r2fn_te:.3f}  "
        f"[test]")
    axes[0].legend(fontsize=8, ncol=2); axes[0].grid(True, alpha=0.25)

    # Row 1: Fast residual prediction
    axes[1].plot(t, y_fast,    lw=0.5, color="#3498DB", alpha=0.5, label="residual true")
    axes[1].plot(t, fast_pred, lw=1.2, color="#E74C3C",             label="residual pred (fast model)")
    axes[1].axhline(0, color="k", lw=0.5, ls="--")
    axes[1].set_ylabel("Fast residual (µm)")
    axes[1].set_title(f"Fast model prediction  |  "
                      f"R²_fast: train={r2f_tr:.3f}  val={r2f_val:.3f}  test={r2f_te:.3f}")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

    # Row 2: Final error (A_clean - A_final)
    err_final = A_clean - A_final
    err_slow  = A_clean - A_slow_hat
    axes[2].plot(t, err_slow,  lw=0.5, color="#F39C12", alpha=0.6,
                 label=f"error (slow only)  std={err_slow.std():.5f}")
    axes[2].plot(t, err_final, lw=0.8, color="#E74C3C", alpha=0.8,
                 label=f"error (final)  std={err_final.std():.5f}")
    axes[2].axhline(0, color="k", lw=0.5, ls="--")
    axes[2].set_ylabel("Error (µm)")
    axes[2].set_title("Prediction error comparison: slow vs final")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25)

    # Row 3: R² improvement bar chart per split
    splits   = ["train", "val", "test"]
    r2_phys  = [r2p_tr,  r2p_val,  r2p_te]
    r2_slow  = [r2s_tr,  r2s_val,  r2s_te]
    r2_final = [r2fn_tr, r2fn_val, r2fn_te]

    x  = np.arange(len(splits))
    bw = 0.25
    axes[3].bar(x - bw, r2_phys,  bw, label="Physics",    color="#95A5A6", alpha=0.8)
    axes[3].bar(x,      r2_slow,  bw, label="Slow branch", color="#F39C12", alpha=0.8)
    axes[3].bar(x + bw, r2_final, bw, label="Final",       color="#E74C3C", alpha=0.8)
    axes[3].axhline(0.8, color="green", lw=1.0, ls="--", alpha=0.7, label="R²=0.8")
    axes[3].axhline(0.0, color="k",     lw=0.5, ls="--")
    axes[3].set_xticks(x); axes[3].set_xticklabels(splits)
    axes[3].set_ylabel("R²_amp")
    axes[3].set_xlabel("Split")
    axes[3].set_title("R² improvement: Physics → Slow → Final")
    axes[3].legend(fontsize=8); axes[3].grid(True, alpha=0.25, axis="y")
    axes[3].set_ylim(min(-0.5, min(r2_phys+r2_slow+r2_final)-0.1), 1.05)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p1_3level_comparison.png"), dpi=150); plt.close()

    # Per-split zoom: A_final vs A_clean
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    for ax, (nm, col) in zip(axes, COL.items()):
        m    = {"train":mask_tr,"val":mask_val,"test":mask_te}[nm]
        t_m  = t[m]
        r2v  = {"train":r2fn_tr,"val":r2fn_val,"test":r2fn_te}[nm]
        ax.plot(t_m, A_clean[m],    lw=0.8, color="#3498DB", label="A_clean")
        ax.plot(t_m, A_slow_hat[m], lw=1.0, color="#F39C12", ls="--",
                label="A_slow", alpha=0.7)
        ax.plot(t_m, A_final[m],    lw=1.3, color=col, label="A_final")
        ax.set_title(f"{nm.upper()}  R²_final={r2v:.3f}")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (µm)")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.25)
    plt.suptitle("A_final vs A_clean per split", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_split_zoom.png"), dpi=150); plt.close()

    # ── Summary ───────────────────────────────────────────────
    print(f"\n{'='*64}")
    print(f"  SUMMARY — Phase 3 Fast Residual Model")
    print(f"{'='*64}")
    print(f"  Model: {'GRU' if USE_GRU else 'MLP'}  hidden={HIDDEN}  params={n_p}")
    print()
    print(f"  {'Split':<6}  {'Physics':>8}  {'Slow':>8}  {'Final':>8}  {'Δ(slow→final)':>14}")
    print(f"  {'-'*50}")
    for nm, rp, rs, rf in zip(["train","val","test"],
                               [r2p_tr,r2p_val,r2p_te],
                               [r2s_tr,r2s_val,r2s_te],
                               [r2fn_tr,r2fn_val,r2fn_te]):
        delta = rf - rs
        arrow = "↑" if delta > 0 else "↓"
        print(f"  {nm:<6}  {rp:>8.3f}  {rs:>8.3f}  {rf:>8.3f}  "
              f"{arrow}{abs(delta):>12.3f}")
    print()

    if r2fn_te > 0.8:
        print(f"  ✅ R²_final test > 0.8 — hybrid model สำเร็จ!")
        print(f"     'Physics-informed hybrid slow+fast model achieves")
        print(f"      R²={r2fn_te:.3f} on unseen test data'")
    elif r2fn_te > 0.6:
        print(f"  ⚠️  R²_final test = {r2fn_te:.3f}")
        print(f"     Fast model ช่วยดีขึ้นไหม? ดู Δ(slow→final)")
        if r2fn_te > r2s_te:
            print(f"     ✅ Fast branch ช่วย: {r2s_te:.3f} → {r2fn_te:.3f}")
            print(f"     → เพิ่ม hidden size หรือลอง USE_GRU=True")
        else:
            print(f"     ⚠️  Fast branch ไม่ช่วย — ดู p1 row 1: fast pred ตาม residual ไหม?")
    else:
        print(f"  ❌ R²_final test = {r2fn_te:.3f}")
        print(f"     ดู p1 row 1: fast_pred ตาม y_fast ได้ไหม?")
        print(f"     ถ้าไม่ตาม: feature ไม่พอ หรือ residual ยังมี slow wave ใหญ่")
        print(f"     ลอง: USE_GRU=True หรือเพิ่ม WIN_SIZE")

    print(f"\n  Outputs: {OUT_DIR}")
    print(f"    fast_model.pt")
    print(f"    predictions_final.csv  (A_phys, A_slow, A_final)")
    print(f"    p0_training_curve.png")
    print(f"    p1_3level_comparison.png  ← main result plot")
    print(f"    p2_split_zoom.png")
    print(f"{'='*64}\n")
    print(f"  [Next]")
    print(f"  ถ้า MLP R² ไม่พอ: เปลี่ยน USE_GRU=True แล้วรันใหม่")
    print(f"  ถ้า fast ช่วยแต่ยังไม่ถึง 0.8: เพิ่ม HIDDEN=128")
    print(f"  ถ้า fast ไม่ช่วยเลย: residual มี slow wave → กลับแก้ slow model")