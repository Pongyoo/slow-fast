# ============================================================
# phase2_slow_v6_enhanced_features.py
#
# Key changes from v4:
#   Feature เพิ่ม:
#     phase_dev = phase_VI - phase_mu30  (distance from resonance)
#     I × phase_dev                      (coupling: physics-motivated)
#     I_dev × phase_dev                  (coupling: deviation × detuning)
#     phase_norm = phase_mu30 - phase0   (relative phase, ลด dist shift)
#
#   Dual split:
#     A) Interleaved (10s blocks 70/15/15) — PoC
#     B) Chronological (70/15/15)          — future prediction validation
#
#   ทั้งสอง train model แยกกัน evaluate แยกกัน
#   plot เปรียบเทียบ side-by-side
#
# Physics rationale ของ phase_dev:
#   A ∝ I_rms × G_res(φ)
#   G_res(φ) = 1/sqrt((r-1/r)²Qm² + 1)
#   phase_dev = φ_inst - φ_slow = fast detuning component
#   → ถ้า phase_dev สูง → G_res ต่ำ → amplitude ลด
#   → นี่คือ reason ของ drop artifact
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
OUT_DIR  = r"E:\raw_data\exp5(2026.3.27)\phase2_slow_v6"

FN_REF_HZ  = 18_000.0
QM_REF     = 41.0
BASELINE_S = 5.0
FS         = 1000

# Interleaved config
BLOCK_S         = 10
TRAIN_IN_BLOCK  = 7.0
VAL_IN_BLOCK    = 1.5
TEST_IN_BLOCK   = 1.5

# Chronological config
TRAIN_FRAC_C = 0.70
VAL_FRAC_C   = 0.15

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


def make_interleaved_masks(N, fs, block_s, tr_s, val_s, te_s):
    block_n = int(block_s * fs)
    tr_end  = int(tr_s * fs)
    val_end = int((tr_s + val_s) * fs)
    mask_tr  = np.zeros(N, bool)
    mask_val = np.zeros(N, bool)
    mask_te  = np.zeros(N, bool)
    for start in range(0, N, block_n):
        end = min(start + block_n, N)
        mask_tr[start: min(start + tr_end, end)]  = True
        v_s = start + tr_end
        if v_s < end:
            mask_val[v_s: min(start + val_end, end)] = True
        te_s_abs = start + val_end
        if te_s_abs < end:
            mask_te[te_s_abs: end] = True
    return mask_tr, mask_val, mask_te

# ══════════════════════════════════════════════════════════════
#  FEATURES v6
# ══════════════════════════════════════════════════════════════

def build_features_v6(df, fs=1000):
    """
    Feature set v6: เพิ่ม phase_dev + coupling features

    ใหม่:
      phase_dev  = phase_VI - phase_mu30
                   → distance from resonance ณ ขณะนั้น
                   → corr กับ drop artifact โดยตรง

      I×phase_dev = current × detuning
                   → physics-based coupling: A ∝ I × G(φ)
                   → ที่ phase_dev สูง+I สูง → drop หนัก

      Idev×phase_dev = I deviation × fast detuning
                   → บอก "กระแสกำลังเปลี่ยน และหลุด resonance ด้วย"

      phase_norm = phase_mu30 - phase_mu30[0]
                   → relative phase (ลด distribution shift ข้ามช่วง)
    """
    EPS_F = 1e-9
    N = len(df)
    I = df["I_rms"].values.astype(np.float64)
    P = df["PZT"].values.astype(np.float64)
    T = df["Tool_temp"].values.astype(np.float64)

    # Electrical
    I_mu30 = pd.Series(I).rolling(int(30*fs), min_periods=1).mean().to_numpy()
    I_dev  = I - float(I[0])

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

    # Phase
    has_phase = all(c in df.columns for c in
                    ["phase_sin", "phase_cos", "phase_VI", "phase_mu30"])
    if has_phase:
        sin_phase  = df["phase_sin"].values.astype(np.float64)
        cos_phase  = df["phase_cos"].values.astype(np.float64)
        phase_raw  = df["phase_VI"].values.astype(np.float64)
        phase_mu30 = df["phase_mu30"].values.astype(np.float64)

        # ── NEW features ──────────────────────────────────────
        # Distance from resonance ณ ขณะนั้น
        phase_dev  = phase_raw - phase_mu30

        # Relative phase (ลด distribution shift)
        phase_norm = phase_mu30 - float(phase_mu30[0])

        # Coupling: I × detuning (physics-motivated)
        # A ∝ I_rms × G_res(φ) → G_res ลด เมื่อ phase_dev สูง
        I_norm       = (I - float(I[0])) / (float(np.mean(I[:int(5*fs)])) + EPS_F)
        I_x_phdev    = I_norm * phase_dev
        Idev_x_phdev = I_dev  * phase_dev

        print(f"  ✅ Phase v6 features:")
        print(f"     phase_mu30=[{np.degrees(phase_mu30.min()):.1f}°,"
              f"{np.degrees(phase_mu30.max()):.1f}°]")
        print(f"     phase_dev=[{np.degrees(phase_dev.min()):.2f}°,"
              f"{np.degrees(phase_dev.max()):.2f}°]  "
              f"std={np.degrees(phase_dev.std()):.3f}°")
        print(f"     phase_norm=[{np.degrees(phase_norm.min()):.1f}°,"
              f"{np.degrees(phase_norm.max()):.1f}°]")
        corr_dev = float(np.corrcoef(phase_dev, np.gradient(
            df["A_clean"].values[:N] if "A_clean" in df.columns
            else np.zeros(N)))[0,1])
        print(f"     corr(phase_dev, dA/dt) = {corr_dev:.3f}")
    else:
        print(f"  ⚠️  Phase not found — run phase0_add_phase.py first")
        sin_phase    = np.zeros(N)
        cos_phase    = np.ones(N)
        phase_dev    = np.zeros(N)
        phase_norm   = np.zeros(N)
        I_x_phdev    = np.zeros(N)
        Idev_x_phdev = np.zeros(N)

    feat = np.column_stack([
        # Electrical (3)
        I,
        I_mu30,
        I_dev,
        # Thermal (4)
        pzt_delta,
        pzt_vs_room,
        tool_delta,
        dT_pzt_tool,
        # Phase base (3) — เหมือน v4
        sin_phase,
        cos_phase,
        phase_mu30,
        # Phase enhanced (4) — ← NEW
        phase_dev,        # distance from resonance
        phase_norm,       # relative phase (less dist shift)
        I_x_phdev,        # coupling I × detuning
        Idev_x_phdev,     # coupling Idev × detuning
    ]).astype(np.float32)

    feat_names = [
        "I_rms", "I_mu30", "I_dev",
        "pzt_delta", "pzt_vs_room", "tool_delta", "dT_pzt_tool",
        "sin_phase", "cos_phase", "phase_mu30",
        "phase_dev",        # ← NEW
        "phase_norm",       # ← NEW
        "I_x_phase_dev",    # ← NEW
        "Idev_x_phase_dev", # ← NEW
    ]
    return feat, feat_names

# ══════════════════════════════════════════════════════════════
#  DATASET / MODEL / TRAIN
# ══════════════════════════════════════════════════════════════

class SlowDS(Dataset):
    def __init__(self, X, y, win, indices):
        self.X   = torch.tensor(X, dtype=torch.float32)
        self.y   = torch.tensor(y, dtype=torch.float32)
        self.win = win
        self.idx = [i for i in indices if i >= win - 1]

    def __len__(self): return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return self.X[j - self.win + 1: j + 1], self.y[j]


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


def smoothness_loss(pred):
    return torch.mean((pred[1:] - pred[:-1])**2) if len(pred) > 1 \
           else torch.tensor(0.0, device=pred.device)


def run_training(model, tr_ldr, val_ldr, device, label=""):
    opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, "min", 0.5, patience=10, min_lr=1e-5)
    mse   = nn.MSELoss()
    best_val, best_state, wait = float("inf"), None, 0
    history = {"train": [], "val": []}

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
        history["train"].append(ep_loss)
        history["val"].append(vl)

        if vl < best_val:
            best_val   = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"    [{label}] Early stop @ ep={ep}  best_val={best_val:.6f}")
                break
        if ep % 30 == 0:
            print(f"    [{label}] ep={ep:>4}  train={ep_loss:.6f}  val={vl:.6f}")

    model.load_state_dict(best_state)
    return history


def predict_full(model, X_norm, win, device):
    N  = len(X_norm)
    ds = SlowDS(X_norm, np.zeros(N), win, list(range(N)))
    ld = DataLoader(ds, batch_size=2048, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for xb, _ in ld:
            preds.append(model(xb.to(device)).cpu().numpy())
    y_pred = np.full(N, np.nan)
    y_pred[win-1:] = np.concatenate(preds)
    y_pred[:win-1] = y_pred[win-1]
    return y_pred


def r2(yt, yp, mask=None):
    if mask is not None: yt, yp = yt[mask], yp[mask]
    v = ~np.isnan(yp)
    yt, yp = yt[v], yp[v]
    return float(1.0 - np.sum((yt-yp)**2) / (np.sum((yt-yt.mean())**2)+EPS))


def norm_check(X_norm, feat_names, mask_tr, mask_te, label=""):
    """Print norm check: feature ของ test อยู่ใน train range ไหม"""
    new_feats = ["phase_dev","phase_norm","I_x_phase_dev","Idev_x_phase_dev"]
    print(f"  [{label} Norm check — new features]")
    for fn in new_feats:
        if fn not in feat_names: continue
        fi     = feat_names.index(fn)
        tr_min = float(X_norm[mask_tr, fi].min())
        tr_max = float(X_norm[mask_tr, fi].max())
        te_min = float(X_norm[mask_te, fi].min())
        te_max = float(X_norm[mask_te, fi].max())
        in_rng = (te_min >= tr_min - 0.5) and (te_max <= tr_max + 0.5)
        flag   = "✅" if in_rng else "⚠️  extrapolation"
        print(f"    {fn:<22} train=[{tr_min:.2f},{tr_max:.2f}]  "
              f"test=[{te_min:.2f},{te_max:.2f}]  {flag}")

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*66}")
    print(f"  Slow v6 — Enhanced Phase Features + Dual Split")
    print(f"  Device: {device}")
    print(f"{'='*66}")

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
    print(f"[Target]  std={y_slow.std():.5f}  "
          f"range=[{y_slow.min():.4f},{y_slow.max():.4f}]")

    # ── Features v6 ───────────────────────────────────────────
    print(f"\n[Features v6]")
    X, feat_names = build_features_v6(df, fs=FS)
    n_feat = X.shape[1]
    print(f"  Total: {n_feat} features")
    for fn in feat_names:
        tag = " ← NEW" if fn in ["phase_dev","phase_norm",
                                  "I_x_phase_dev","Idev_x_phase_dev"] else ""
        print(f"  {fn}{tag}")

    # ══════════════════════════════════════════════════════════
    #  A) INTERLEAVED SPLIT
    # ══════════════════════════════════════════════════════════
    print(f"\n{'─'*66}")
    print(f"  A) INTERLEAVED SPLIT  ({BLOCK_S}s blocks  "
          f"{TRAIN_IN_BLOCK}/{VAL_IN_BLOCK}/{TEST_IN_BLOCK})")
    print(f"{'─'*66}")

    mask_tr_i, mask_val_i, mask_te_i = make_interleaved_masks(
        N, FS, BLOCK_S, TRAIN_IN_BLOCK, VAL_IN_BLOCK, TEST_IN_BLOCK)
    print(f"  train={mask_tr_i.sum():,}  val={mask_val_i.sum():,}  "
          f"test={mask_te_i.sum():,}")

    mu_i  = X[mask_tr_i].mean(0).astype(np.float32)
    std_i = (X[mask_tr_i].std(0) + EPS).astype(np.float32)
    Xn_i  = (X - mu_i) / std_i
    norm_check(Xn_i, feat_names, mask_tr_i, mask_te_i, "Interleaved")

    tr_idx_i  = np.where(mask_tr_i)[0][::5].tolist()
    val_idx_i = np.where(mask_val_i)[0].tolist()
    tr_ds_i   = SlowDS(Xn_i, y_slow, WIN_SIZE, tr_idx_i)
    val_ds_i  = SlowDS(Xn_i, y_slow, WIN_SIZE, val_idx_i)
    tr_ldr_i  = DataLoader(tr_ds_i,  BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ldr_i = DataLoader(val_ds_i, 2048,        shuffle=False, num_workers=0)

    model_i = SlowGRU(n_feat, HIDDEN, N_LAYERS, DROPOUT).to(device)
    print(f"\n[Train — Interleaved]")
    hist_i = run_training(model_i, tr_ldr_i, val_ldr_i, device, "Interleaved")

    delta_i    = ema_smooth(predict_full(model_i, Xn_i, WIN_SIZE, device), SMOOTH_TAU_S, FS)
    A_slow_i   = A_phys_ref * np.exp(delta_i)
    fast_res_i = A_clean - A_slow_i

    r2d_tr_i  = r2(y_slow,  delta_i,  mask_tr_i)
    r2a_tr_i  = r2(A_clean, A_slow_i, mask_tr_i)
    r2d_val_i = r2(y_slow,  delta_i,  mask_val_i)
    r2a_val_i = r2(A_clean, A_slow_i, mask_val_i)
    r2d_te_i  = r2(y_slow,  delta_i,  mask_te_i)
    r2a_te_i  = r2(A_clean, A_slow_i, mask_te_i)

    print(f"\n[Eval — Interleaved]")
    print(f"  {'Split':<6}  {'R²_delta':>9}  {'R²_amp':>8}")
    print(f"  train   {r2d_tr_i:>9.4f}  {r2a_tr_i:>8.4f}")
    print(f"  val     {r2d_val_i:>9.4f}  {r2a_val_i:>8.4f}")
    print(f"  test    {r2d_te_i:>9.4f}  {r2a_te_i:>8.4f}")

    torch.save({
        "model_state": model_i.state_dict(), "feat_names": feat_names,
        "feat_mu": mu_i.tolist(), "feat_std": std_i.tolist(),
        "win_size": WIN_SIZE, "C_hat": C_hat, "split": "interleaved",
    }, os.path.join(OUT_DIR, "slow_model_v6_interleaved.pt"))

    pd.DataFrame({
        "t": t, "A_clean": A_clean, "A_phys_ref": A_phys_ref,
        "delta_true": y_slow, "delta_pred": delta_i,
        "A_slow_hat": A_slow_i, "residual_fast": fast_res_i,
        "split": np.where(mask_tr_i,"train",np.where(mask_val_i,"val","test")),
    }).to_csv(os.path.join(OUT_DIR, "predictions_v6_interleaved.csv"), index=False)

    # ══════════════════════════════════════════════════════════
    #  B) CHRONOLOGICAL SPLIT
    # ══════════════════════════════════════════════════════════
    print(f"\n{'─'*66}")
    print(f"  B) CHRONOLOGICAL SPLIT  ({TRAIN_FRAC_C*100:.0f}/"
          f"{VAL_FRAC_C*100:.0f}/"
          f"{(1-TRAIN_FRAC_C-VAL_FRAC_C)*100:.0f})")
    print(f"{'─'*66}")

    n_train_c = int(N * TRAIN_FRAC_C)
    n_val_c   = int(N * VAL_FRAC_C)
    n_test_c  = N - n_train_c - n_val_c
    sl_tr_c   = slice(0, n_train_c)
    sl_val_c  = slice(n_train_c, n_train_c + n_val_c)
    sl_te_c   = slice(n_train_c + n_val_c, N)
    mask_tr_c  = np.zeros(N, bool); mask_tr_c[sl_tr_c]   = True
    mask_val_c = np.zeros(N, bool); mask_val_c[sl_val_c] = True
    mask_te_c  = np.zeros(N, bool); mask_te_c[sl_te_c]  = True

    print(f"  train: 0→{t[n_train_c-1]:.1f}s  ({n_train_c:,})")
    print(f"  val:   {t[n_train_c]:.1f}→{t[n_train_c+n_val_c-1]:.1f}s")
    print(f"  test:  {t[n_train_c+n_val_c]:.1f}→{t[-1]:.1f}s  ({n_test_c:,})")

    mu_c  = X[sl_tr_c].mean(0).astype(np.float32)
    std_c = (X[sl_tr_c].std(0) + EPS).astype(np.float32)
    Xn_c  = (X - mu_c) / std_c
    norm_check(Xn_c, feat_names, mask_tr_c, mask_te_c, "Chrono")

    tr_idx_c   = list(range(0, n_train_c, 5))
    val_idx_c  = list(range(0, n_val_c))
    tr_ds_c    = SlowDS(Xn_c[sl_tr_c],  y_slow[sl_tr_c],  WIN_SIZE, tr_idx_c)
    val_ds_c   = SlowDS(Xn_c[sl_val_c], y_slow[sl_val_c], WIN_SIZE, val_idx_c)
    tr_ldr_c   = DataLoader(tr_ds_c,  BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ldr_c  = DataLoader(val_ds_c, 2048,        shuffle=False, num_workers=0)

    model_c = SlowGRU(n_feat, HIDDEN, N_LAYERS, DROPOUT).to(device)
    print(f"\n[Train — Chronological]")
    hist_c = run_training(model_c, tr_ldr_c, val_ldr_c, device, "Chrono")

    delta_c    = ema_smooth(predict_full(model_c, Xn_c, WIN_SIZE, device), SMOOTH_TAU_S, FS)
    A_slow_c   = A_phys_ref * np.exp(delta_c)
    fast_res_c = A_clean - A_slow_c

    r2d_tr_c  = r2(y_slow,  delta_c,  mask_tr_c)
    r2a_tr_c  = r2(A_clean, A_slow_c, mask_tr_c)
    r2d_val_c = r2(y_slow,  delta_c,  mask_val_c)
    r2a_val_c = r2(A_clean, A_slow_c, mask_val_c)
    r2d_te_c  = r2(y_slow,  delta_c,  mask_te_c)
    r2a_te_c  = r2(A_clean, A_slow_c, mask_te_c)

    print(f"\n[Eval — Chronological]")
    print(f"  {'Split':<6}  {'R²_delta':>9}  {'R²_amp':>8}")
    print(f"  train   {r2d_tr_c:>9.4f}  {r2a_tr_c:>8.4f}")
    print(f"  val     {r2d_val_c:>9.4f}  {r2a_val_c:>8.4f}")
    print(f"  test    {r2d_te_c:>9.4f}  {r2a_te_c:>8.4f}")

    torch.save({
        "model_state": model_c.state_dict(), "feat_names": feat_names,
        "feat_mu": mu_c.tolist(), "feat_std": std_c.tolist(),
        "win_size": WIN_SIZE, "C_hat": C_hat, "split": "chronological",
    }, os.path.join(OUT_DIR, "slow_model_v6_chrono.pt"))

    pd.DataFrame({
        "t": t, "A_clean": A_clean, "A_phys_ref": A_phys_ref,
        "delta_true": y_slow, "delta_pred": delta_c,
        "A_slow_hat": A_slow_c, "residual_fast": fast_res_c,
        "split": np.where(mask_tr_c,"train",np.where(mask_val_c,"val","test")),
    }).to_csv(os.path.join(OUT_DIR, "predictions_v6_chrono.csv"), index=False)

    # ══════════════════════════════════════════════════════════
    #  PLOTS
    # ══════════════════════════════════════════════════════════
    COL_I = {"train":"#2ECC71","val":"#F39C12","test":"#E74C3C"}
    COL_C = {"train":"#3498DB","val":"#9B59B6","test":"#E74C3C"}

    # Training curves side by side
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, hist, label in [(axes[0], hist_i, "Interleaved"),
                             (axes[1], hist_c, "Chronological")]:
        ax.plot(hist["train"], lw=1.2, color="#3498DB", label="train")
        ax.plot(hist["val"],   lw=1.2, color="#E74C3C", label="val")
        ax.set_title(f"Slow v6 — {label} Training Curve")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.legend(); ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_training_curves.png"), dpi=150); plt.close()

    # Main comparison: 4 rows, 2 columns
    fig, axes = plt.subplots(4, 2, figsize=(16, 16), sharex=True)

    for col, (A_slow, delta_pred, fast_res, masks, label, hist, col_dict,
              r2a_tr, r2a_val, r2a_te, r2d_tr, r2d_val, r2d_te) in enumerate([
        (A_slow_i, delta_i, fast_res_i,
         (mask_tr_i, mask_val_i, mask_te_i), "Interleaved", hist_i, COL_I,
         r2a_tr_i, r2a_val_i, r2a_te_i, r2d_tr_i, r2d_val_i, r2d_te_i),
        (A_slow_c, delta_c, fast_res_c,
         (mask_tr_c, mask_val_c, mask_te_c), "Chronological", hist_c, COL_C,
         r2a_tr_c, r2a_val_c, r2a_te_c, r2d_tr_c, r2d_val_c, r2d_te_c),
    ]):
        mask_tr, mask_val, mask_te = masks

        # Row 0: Amplitude
        axes[0, col].plot(t, A_clean,    lw=0.7, color="#3498DB", alpha=0.7, label="A_clean")
        axes[0, col].plot(t, A_phys_ref, lw=0.8, color="#95A5A6", ls="--",  label="A_phys_ref", alpha=0.5)
        axes[0, col].plot(t, A_slow,     lw=1.5, color="#E74C3C",            label="A_slow_hat")
        for nm, col_c in col_dict.items():
            m = {"train":mask_tr,"val":mask_val,"test":mask_te}[nm]
            axes[0, col].scatter(t[m], A_clean[m], s=0.2, color=col_c, alpha=0.15)
        axes[0, col].set_title(
            f"{label}  |  R²_amp: tr={r2a_tr:.3f} val={r2a_val:.3f} te={r2a_te:.3f}")
        axes[0, col].legend(fontsize=7); axes[0, col].grid(True, alpha=0.25)
        axes[0, col].set_ylabel("Amplitude (µm)")

        # Row 1: delta
        axes[1, col].plot(t, y_slow,      lw=0.5, color="#3498DB", alpha=0.5, label="delta true")
        axes[1, col].plot(t, delta_pred,  lw=1.5, color="#E74C3C",             label="delta pred")
        axes[1, col].axhline(0, color="k", lw=0.5, ls="--")
        axes[1, col].set_title(f"R²_delta: tr={r2d_tr:.3f} val={r2d_val:.3f} te={r2d_te:.3f}")
        axes[1, col].legend(fontsize=7); axes[1, col].grid(True, alpha=0.25)
        axes[1, col].set_ylabel("log(A/A_phys)")

        # Row 2: phase_dev (new feature)
        if "phase_VI" in df.columns and "phase_mu30" in df.columns:
            ph_dev = df["phase_VI"].values - df["phase_mu30"].values
            axes[2, col].plot(t, np.degrees(ph_dev), lw=0.4, color="#C678DD",
                              alpha=0.6, label="phase_dev (°)")
            axes[2, col].axhline(0, color="k", lw=0.5, ls="--")
            axes[2, col].set_title("phase_dev = φ_inst - φ_slow (NEW feature)")
            axes[2, col].legend(fontsize=7); axes[2, col].grid(True, alpha=0.25)
            axes[2, col].set_ylabel("phase_dev (°)")

        # Row 3: Fast residual
        ma = pd.Series(fast_res).rolling(1000, center=True, min_periods=1).mean()
        axes[3, col].plot(t, fast_res, lw=0.4, color="#9B59B6", alpha=0.4,
                          label=f"residual  std={fast_res.std():.5f}")
        axes[3, col].plot(t, ma,       lw=1.5, color="k", alpha=0.7, label="1s MA")
        axes[3, col].axhline(0, color="gray", lw=0.5, ls="--")
        axes[3, col].set_xlabel("Time (s)")
        axes[3, col].set_ylabel("Residual (µm)")
        axes[3, col].set_title("Fast residual — MA ≈ 0 = slow branch ทำหน้าที่ครบ")
        axes[3, col].legend(fontsize=7); axes[3, col].grid(True, alpha=0.25)

    plt.suptitle("Slow v6 (Enhanced Phase) — Interleaved vs Chronological", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p1_dual_split_comparison.png"), dpi=150); plt.close()

    # R² comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    splits = ["train", "val", "test"]
    x = np.arange(3); bw = 0.35

    # Interleaved
    axes[0].bar(x-bw/2, [r2a_tr_i, r2a_val_i, r2a_te_i], bw,
                label="v6 Interleaved", color="#E74C3C", alpha=0.8)
    axes[0].bar(x+bw/2, [0.707, 0.235, 0.551], bw,
                label="v4 Interleaved (baseline)", color="#95A5A6", alpha=0.7)
    axes[0].axhline(0.8, color="green", lw=1.0, ls="--", alpha=0.7, label="R²=0.8")
    axes[0].set_xticks(x); axes[0].set_xticklabels(splits)
    axes[0].set_title("Interleaved: v6 vs v4")
    axes[0].set_ylabel("R²_amp"); axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25, axis="y")

    # Chronological
    axes[1].bar(x, [r2a_tr_c, r2a_val_c, r2a_te_c], bw*1.5,
                label="v6 Chronological", color="#3498DB", alpha=0.8)
    axes[1].axhline(0.0, color="k",     lw=0.5, ls="--")
    axes[1].axhline(0.8, color="green", lw=1.0, ls="--", alpha=0.7, label="R²=0.8")
    axes[1].set_xticks(x); axes[1].set_xticklabels(splits)
    axes[1].set_title("Chronological R²_amp")
    axes[1].set_ylabel("R²_amp"); axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25, axis="y")
    axes[1].set_ylim(min(-0.3, r2a_te_c - 0.2), 1.05)

    plt.suptitle("Slow v6 — R² Comparison", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_r2_comparison.png"), dpi=150); plt.close()

    # ── Summary ───────────────────────────────────────────────
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({
            "interleaved": {
                "R2_delta": {"train":r2d_tr_i,"val":r2d_val_i,"test":r2d_te_i},
                "R2_amp":   {"train":r2a_tr_i,"val":r2a_val_i,"test":r2a_te_i},
            },
            "chronological": {
                "R2_delta": {"train":r2d_tr_c,"val":r2d_val_c,"test":r2d_te_c},
                "R2_amp":   {"train":r2a_tr_c,"val":r2a_val_c,"test":r2a_te_c},
            },
            "v4_baseline_interleaved": {
                "R2_amp": {"train":0.707,"val":0.235,"test":0.551}
            },
        }, f, indent=2)

    print(f"\n{'='*66}")
    print(f"  SUMMARY — Slow v6 Enhanced Phase Features")
    print(f"{'='*66}")
    print(f"\n  New features: phase_dev, phase_norm, I×phase_dev, Idev×phase_dev")
    print(f"\n  {'Split':<8}  {'Interleaved':>14}  {'Chrono':>10}  {'v4 baseline':>12}")
    print(f"  {'-'*50}")
    for nm, r2i, r2c, r2b in zip(
        ["train","val","test"],
        [r2a_tr_i,r2a_val_i,r2a_te_i],
        [r2a_tr_c,r2a_val_c,r2a_te_c],
        [0.707, 0.235, 0.551],
    ):
        di = r2i - r2b
        arrow = "↑" if di > 0 else "↓"
        print(f"  {nm:<8}  {r2i:>14.4f}  {r2c:>10.4f}  "
              f"{r2b:>12.4f}  ({arrow}{abs(di):.3f} vs v4)")
    print()
    print(f"  Key question — phase_dev ช่วยไหม?")
    if r2a_te_i > 0.551:
        print(f"  ✅ Interleaved test {r2a_te_i:.3f} > v4 baseline 0.551")
        print(f"     phase_dev + coupling features ช่วยจริง")
    else:
        print(f"  ⚠️  Interleaved test {r2a_te_i:.3f} ≤ v4 baseline 0.551")
        print(f"     อาจต้องปรับ coupling scaling")
    print()
    if r2a_te_c > 0.5:
        print(f"  ✅ Chrono test {r2a_te_c:.3f} — future prediction บางส่วนสำเร็จ")
    elif r2a_te_c > 0.0:
        print(f"  ⚠️  Chrono test {r2a_te_c:.3f} — ดีกว่า physics แต่ยังไม่แข็งพอ")
        print(f"     ดู norm check: feature ยังนอก range อยู่ไหม?")
    else:
        print(f"  ❌ Chrono test {r2a_te_c:.3f} — test state ยังนอก distribution")
        print(f"     ต้องเก็บหลาย run ให้ train เห็น thermal state ครบ")
    print()
    print(f"  Outputs: {OUT_DIR}")
    print(f"    slow_model_v6_interleaved.pt / chrono.pt")
    print(f"    predictions_v6_interleaved.csv / chrono.csv")
    print(f"    p0_training_curves.png")
    print(f"    p1_dual_split_comparison.png  ← main diagnostic")
    print(f"    p2_r2_comparison.png")
    print(f"{'='*66}\n")