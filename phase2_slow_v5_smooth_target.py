# ============================================================
# phase2_slow_v5_smooth_target.py
#
# Key changes from v4:
#   1. Target เปลี่ยนเป็น A_clean_slow (EMA smoothed)
#      แทน A_clean raw
#      → slow model เรียน slow trend ล้วนๆ
#      → ไม่โดน drop artifact รบกวน
#
#   2. Validation เปลี่ยนเป็น rolling-block (expanding window)
#      แทน interleaved
#      → มีน้ำหนักกว่า: เป็น future prediction จริง
#      → ไม่ดูเหมือน "ง่ายเกินไป"
#
#   3. Features ใช้ slow features เท่านั้น
#      (ไม่มี I_rms raw / noise features)
#
# Rolling-block validation:
#   Round 1: train 0–45s → test 45–55s
#   Round 2: train 0–55s → test 55–65s
#   Round 3: train 0–65s → test 65–75s
#   Round 4: train 0–75s → test 75–90s
#   วัด R² ต่อ round แล้ว average
#
# Final model: train บน 80% แรก → test บน 20% สุดท้าย
# (chronological — มีน้ำหนักที่สุด)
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
OUT_DIR  = r"E:\raw_data\exp5(2026.3.27)\phase2_slow_v5"

FN_REF_HZ  = 18_000.0
QM_REF     = 41.0
BASELINE_S = 5.0
FS         = 1000

# ── Smooth target: EMA time constant ──
# ใหญ่พอให้ smooth drop (~6s period)
# เล็กพอให้ยังจับ slow thermal trend
SMOOTH_TARGET_TAU = 4.0   # วินาที

# ── Model ──
USE_GRU      = True
WIN_SIZE     = 1000    # 1s window — ใหญ่ขึ้นเพราะ target smooth แล้ว
HIDDEN       = 32
N_LAYERS     = 1
DROPOUT      = 0.20
LR           = 3e-4
WEIGHT_DECAY = 1e-3
EPOCHS       = 300
PATIENCE     = 30
BATCH_SIZE   = 512

LAMBDA_SLOW  = 1.0
LAMBDA_SM    = 0.05
SMOOTH_OUT_TAU = 2.0   # smooth output ก่อน evaluate

# ── Rolling-block validation config ──
# เริ่ม train จาก t=0 ถึง ROLLSTART_S แล้ว expand
ROLLSTART_S  = 45.0   # ใช้ข้อมูลแรก 45s เป็น initial train
ROLL_STEP_S  = 10.0   # ขยาย train ทีละ 10s
ROLL_TEST_S  = 10.0   # test block ขนาด 10s

# ── Final model: chronological split ──
TRAIN_FRAC   = 0.80
# test = 20% สุดท้าย

EPS = 1e-9

# ══════════════════════════════════════════════════════════════
#  SMOOTH TARGET
# ══════════════════════════════════════════════════════════════

def ema_smooth(x, tau_s, fs):
    """EMA smoother"""
    alpha = 1.0 - np.exp(-1.0 / (tau_s * fs))
    out   = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i-1]
    return out

# ══════════════════════════════════════════════════════════════
#  FEATURES  (slow features เท่านั้น)
# ══════════════════════════════════════════════════════════════

def build_features(df, fs=1000):
    """
    Slow features เท่านั้น:
    - I_mu30: 30s rolling mean (slow electrical trend)
    - phase_mu30: slow phase trend (corr=-0.912 กับ A_clean)
    - sin/cos phase: circular encoding
    - thermal features: ทั้งหมดเป็น slow/relative

    ไม่ใช้:
    - I_rms raw (noisy, fast component)
    - cum features (monotone, distribution shift)
    - dI_dt (pure noise)
    """
    EPS_F = 1e-9
    I = df["I_rms"].values.astype(np.float64)
    P = df["PZT"].values.astype(np.float64)
    T = df["Tool_temp"].values.astype(np.float64)

    # Slow electrical
    I_mu30  = pd.Series(I).rolling(int(30*fs), min_periods=1).mean().to_numpy()
    I_mu10  = pd.Series(I).rolling(int(10*fs), min_periods=1).mean().to_numpy()
    I_dev   = I_mu30 - float(I_mu30[0])   # slow drift จาก slow baseline

    # Thermal (slow, relative)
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

    # Phase (slow trend — key feature)
    has_phase = all(c in df.columns for c in ["phase_sin", "phase_cos", "phase_mu30"])
    if has_phase:
        sin_phase  = df["phase_sin"].values.astype(np.float64)
        cos_phase  = df["phase_cos"].values.astype(np.float64)
        phase_mu30 = df["phase_mu30"].values.astype(np.float64)
        print(f"  ✅ Phase: [{np.degrees(phase_mu30.min()):.1f}°,"
              f"{np.degrees(phase_mu30.max()):.1f}°]")
    else:
        print(f"  ⚠️  Phase not found — run phase0_add_phase.py first")
        N = len(df)
        sin_phase  = np.zeros(N)
        cos_phase  = np.ones(N)
        phase_mu30 = np.zeros(N)

    feat = np.column_stack([
        I_mu30,       # slow electrical trend (not raw I_rms)
        I_mu10,       # medium-term trend
        I_dev,        # slow electrical drift
        pzt_delta,    # PZT temperature rise
        pzt_vs_room,  # absolute thermal loading
        tool_delta,   # tool temperature drift
        dT_pzt_tool,  # heat flow
        sin_phase,    # phase circular encoding
        cos_phase,
        phase_mu30,   # slow phase trend (corr=-0.912)
    ]).astype(np.float32)

    feat_names = [
        "I_mu30", "I_mu10", "I_dev",
        "pzt_delta", "pzt_vs_room", "tool_delta", "dT_pzt_tool",
        "sin_phase", "cos_phase", "phase_mu30",
    ]
    return feat, feat_names

# ══════════════════════════════════════════════════════════════
#  DATASET / MODEL / TRAIN
# ══════════════════════════════════════════════════════════════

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


def train_one(model, tr_ldr, val_ldr, device, patience=None):
    pat = patience or PATIENCE
    opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="min", factor=0.5, patience=10, min_lr=1e-5)
    mse   = nn.MSELoss()
    best_val, best_state, wait = float("inf"), None, 0
    hist = {"train": [], "val": []}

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
        hist["train"].append(ep_loss)
        hist["val"].append(vl)

        if vl < best_val:
            best_val   = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= pat:
                break

    model.load_state_dict(best_state)
    return hist


def predict_seq(model, X_norm, win, device):
    """Predict ทุก timestep stride=1"""
    N = len(X_norm)
    dummy_y = np.zeros(N)
    ds  = SlowDS(X_norm, dummy_y, win, list(range(N)))
    ldr = DataLoader(ds, batch_size=2048, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for xb, _ in ldr:
            preds.append(model(xb.to(device)).cpu().numpy())
    y_pred = np.full(N, np.nan)
    y_pred[win - 1:] = np.concatenate(preds)
    y_pred[:win - 1] = y_pred[win - 1]
    return y_pred


def r2_score(yt, yp):
    v = ~np.isnan(yp)
    yt, yp = yt[v], yp[v]
    return float(1.0 - np.sum((yt-yp)**2) / (np.sum((yt-yt.mean())**2) + EPS))

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*64}")
    print(f"  Slow Correction v5 — Smooth Target + Rolling-block Val")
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

    # ── SMOOTH TARGET ─────────────────────────────────────────
    A_clean_slow = ema_smooth(A_clean, SMOOTH_TARGET_TAU, FS)
    y_slow = np.log(A_clean_slow / (A_phys_ref + EPS))

    # Compare: raw vs smooth target std
    y_raw  = np.log(A_clean / (A_phys_ref + EPS))
    print(f"\n[Target comparison]")
    print(f"  y_raw  (A_clean):       std={y_raw.std():.5f}  (มี drop artifact)")
    print(f"  y_slow (A_clean_slow):  std={y_slow.std():.5f}  (smooth τ={SMOOTH_TARGET_TAU}s)")
    print(f"  noise removed: {(y_raw.std()-y_slow.std())/y_raw.std()*100:.1f}%")

    # ── Features ──────────────────────────────────────────────
    print(f"\n[Features — slow only]")
    X, feat_names = build_features(df, fs=FS)
    n_feat = X.shape[1]
    for fn in feat_names:
        print(f"  {fn}")

    # ── ROLLING-BLOCK VALIDATION ──────────────────────────────
    print(f"\n{'─'*64}")
    print(f"  ROLLING-BLOCK VALIDATION")
    print(f"  Start={ROLLSTART_S}s  Step={ROLL_STEP_S}s  TestBlock={ROLL_TEST_S}s")
    print(f"{'─'*64}")

    # สร้าง rolling windows
    roll_configs = []
    tr_end = ROLLSTART_S
    while tr_end + ROLL_TEST_S <= t[-1]:
        te_start = tr_end
        te_end   = min(tr_end + ROLL_TEST_S, t[-1])
        roll_configs.append((0, tr_end, te_start, te_end))
        tr_end += ROLL_STEP_S

    print(f"  Rounds: {len(roll_configs)}")
    for i, (ts, te, tss, tse) in enumerate(roll_configs):
        print(f"    Round {i+1}: train 0→{te:.0f}s  test {tss:.0f}→{tse:.0f}s")

    roll_r2_slow = []
    roll_r2_amp  = []
    roll_preds   = {}   # เก็บ prediction ของแต่ละ round สำหรับ plot

    for rnd, (tr_s, tr_e, te_s, te_e) in enumerate(roll_configs):
        tr_n  = int(tr_e * FS)
        te_s_n = int(te_s * FS)
        te_e_n = min(int(te_e * FS), N)

        tr_idx = list(range(0, tr_n, 5))   # step=5 ลด correlated samples
        val_n  = int(tr_n * 0.15)          # 15% สุดท้ายของ train เป็น val
        val_idx = list(range(tr_n - val_n, tr_n, 1))
        te_idx  = list(range(te_s_n, te_e_n, 1))

        # Normalize บน train ของ round นี้
        mu_r  = X[:tr_n].mean(0).astype(np.float32)
        std_r = (X[:tr_n].std(0) + EPS).astype(np.float32)
        Xn_r  = (X - mu_r) / std_r

        # Train
        tr_ds  = SlowDS(Xn_r, y_slow, WIN_SIZE, tr_idx)
        val_ds = SlowDS(Xn_r, y_slow, WIN_SIZE, val_idx)
        tr_ldr  = DataLoader(tr_ds,  batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
        val_ldr = DataLoader(val_ds, batch_size=2048,       shuffle=False, num_workers=0)

        model_r = SlowGRU(n_feat, HIDDEN, N_LAYERS, DROPOUT).to(device)
        train_one(model_r, tr_ldr, val_ldr, device, patience=20)

        # Predict on test block
        delta_r = predict_seq(model_r, Xn_r, WIN_SIZE, device)
        delta_r = ema_smooth(delta_r, SMOOTH_OUT_TAU, FS)
        A_hat_r = A_phys_ref * np.exp(delta_r)

        r2d = r2_score(y_slow[te_s_n:te_e_n], delta_r[te_s_n:te_e_n])
        r2a = r2_score(A_clean[te_s_n:te_e_n], A_hat_r[te_s_n:te_e_n])
        rmse = float(np.sqrt(np.mean((A_clean[te_s_n:te_e_n] - A_hat_r[te_s_n:te_e_n])**2)))

        print(f"  Round {rnd+1}: R²_delta={r2d:.3f}  R²_amp={r2a:.3f}  RMSE={rmse:.5f}")
        roll_r2_slow.append(r2d)
        roll_r2_amp.append(r2a)
        roll_preds[rnd] = {
            "te_s_n": te_s_n, "te_e_n": te_e_n,
            "A_hat": A_hat_r[te_s_n:te_e_n],
            "r2a": r2a,
        }

    mean_r2_slow = float(np.mean(roll_r2_slow))
    mean_r2_amp  = float(np.mean(roll_r2_amp))
    print(f"\n  Rolling mean R²_delta = {mean_r2_slow:.4f}")
    print(f"  Rolling mean R²_amp   = {mean_r2_amp:.4f}")

    # ── FINAL MODEL (chronological 80/20) ─────────────────────
    print(f"\n{'─'*64}")
    print(f"  FINAL MODEL — Chronological 80/20 split")
    print(f"{'─'*64}")

    n_train = int(N * TRAIN_FRAC)
    n_val   = int(n_train * 0.15)

    tr_idx_f  = list(range(0, n_train, 5))
    val_idx_f = list(range(n_train - n_val, n_train, 1))
    te_idx_f  = list(range(n_train, N, 1))

    mu_f  = X[:n_train].mean(0).astype(np.float32)
    std_f = (X[:n_train].std(0) + EPS).astype(np.float32)
    Xn_f  = (X - mu_f) / std_f

    tr_ds_f  = SlowDS(Xn_f, y_slow, WIN_SIZE, tr_idx_f)
    val_ds_f = SlowDS(Xn_f, y_slow, WIN_SIZE, val_idx_f)
    tr_ldr_f  = DataLoader(tr_ds_f,  batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ldr_f = DataLoader(val_ds_f, batch_size=2048,       shuffle=False, num_workers=0)

    model_f = SlowGRU(n_feat, HIDDEN, N_LAYERS, DROPOUT).to(device)
    print(f"[Train final model]")
    hist_f = train_one(model_f, tr_ldr_f, val_ldr_f, device)

    torch.save({
        "model_state": model_f.state_dict(),
        "feat_names":  feat_names,
        "feat_mu":     mu_f.tolist(),
        "feat_std":    std_f.tolist(),
        "win_size":    WIN_SIZE,
        "C_hat":       C_hat,
        "fn_ref":      FN_REF_HZ,
        "smooth_target_tau": SMOOTH_TARGET_TAU,
    }, os.path.join(OUT_DIR, "slow_model_v5.pt"))

    # Final predict
    delta_f    = predict_seq(model_f, Xn_f, WIN_SIZE, device)
    delta_f    = ema_smooth(delta_f, SMOOTH_OUT_TAU, FS)
    A_slow_hat = A_phys_ref * np.exp(delta_f)
    fast_res   = A_clean - A_slow_hat
    fast_res_slow = A_clean_slow - A_slow_hat   # clean residual

    # Metrics per split
    mask_tr = np.zeros(N, bool); mask_tr[:n_train] = True
    mask_te = np.zeros(N, bool); mask_te[n_train:] = True

    def met(name, mask):
        r2d  = r2_score(y_slow[mask],  delta_f[mask])
        r2a  = r2_score(A_clean[mask], A_slow_hat[mask])
        r2as = r2_score(A_clean_slow[mask], A_slow_hat[mask])
        rmse = float(np.sqrt(np.mean((A_clean[mask]-A_slow_hat[mask])**2)))
        print(f"  {name:<6}  R²_delta={r2d:.4f}  R²_amp(raw)={r2a:.4f}  "
              f"R²_amp(slow_target)={r2as:.4f}  RMSE={rmse:.5f}")
        return r2d, r2a, r2as

    print(f"\n[Final model eval — chronological 80/20]")
    print(f"  {'Split':<6}  {'R²_delta':>9}  {'R²_amp(raw)':>12}  "
          f"{'R²_amp(smooth)':>15}  {'RMSE':>10}")
    print(f"  {'-'*60}")
    r2d_tr, r2a_tr, r2as_tr = met("train", mask_tr)
    r2d_te, r2a_te, r2as_te = met("test",  mask_te)

    # Save
    pd.DataFrame({
        "t": t, "A_clean": A_clean,
        "A_clean_slow": A_clean_slow,
        "A_phys_ref":   A_phys_ref,
        "delta_true_smooth": y_slow,
        "delta_pred":   delta_f,
        "A_slow_hat":   A_slow_hat,
        "residual_fast":      fast_res,
        "residual_fast_slow": fast_res_slow,
    }).to_csv(os.path.join(OUT_DIR, "predictions_v5.csv"), index=False)

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({
            "rolling_block": {
                "mean_R2_delta": mean_r2_slow,
                "mean_R2_amp":   mean_r2_amp,
                "per_round":     [{"R2_delta": d, "R2_amp": a}
                                  for d,a in zip(roll_r2_slow, roll_r2_amp)],
            },
            "final_chronological": {
                "R2_delta": {"train":r2d_tr,"test":r2d_te},
                "R2_amp_raw":    {"train":r2a_tr,"test":r2a_te},
                "R2_amp_smooth": {"train":r2as_tr,"test":r2as_te},
            },
            "fast_res_std": float(fast_res.std()),
            "fast_res_slow_std": float(fast_res_slow.std()),
        }, f, indent=2)

    # ══════════════════════════════════════════════════════════
    #  PLOTS
    # ══════════════════════════════════════════════════════════

    # Training curve (final model)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    ax1.plot(hist_f["train"], lw=1.2, color="#3498DB", label="train")
    ax1.plot(hist_f["val"],   lw=1.2, color="#E74C3C", label="val")
    ax1.set_ylabel("Loss"); ax1.legend(); ax1.grid(True, alpha=0.25)
    ax1.set_title("Slow v5 — Training Curve (final model)")
    ax2.plot(range(len(hist_f["train"])),
             [3e-4]*len(hist_f["train"]), lw=0, alpha=0)   # dummy for scale
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_training_curve.png"), dpi=150); plt.close()

    # Main prediction plot (5 rows)
    fig, axes = plt.subplots(5, 1, figsize=(14, 16), sharex=True)

    # Row 0: A_clean vs A_clean_slow vs A_phys_ref
    axes[0].plot(t, A_clean,      lw=0.5, color="#3498DB", alpha=0.5, label="A_clean (raw)")
    axes[0].plot(t, A_clean_slow, lw=1.5, color="#3498DB",            label=f"A_clean_slow (τ={SMOOTH_TARGET_TAU}s)")
    axes[0].plot(t, A_phys_ref,   lw=0.8, color="#95A5A6", ls="--",   label="A_phys_ref", alpha=0.6)
    axes[0].axvline(t[n_train], color="#E74C3C", lw=1.2, ls="--", label="train/test split")
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title(f"Target smoothing τ={SMOOTH_TARGET_TAU}s — noise reduced "
                      f"{(y_raw.std()-y_slow.std())/y_raw.std()*100:.1f}%")
    axes[0].legend(fontsize=8, ncol=2); axes[0].grid(True, alpha=0.25)

    # Row 1: Final model prediction
    axes[1].plot(t, A_clean,      lw=0.5, color="#3498DB", alpha=0.4, label="A_clean")
    axes[1].plot(t, A_clean_slow, lw=1.0, color="#3498DB",            label="A_clean_slow (target)")
    axes[1].plot(t, A_slow_hat,   lw=1.5, color="#E74C3C",            label="A_slow_hat")
    axes[1].axvspan(t[n_train], t[-1], alpha=0.08, color="#E74C3C", label="test region")
    axes[1].axvline(t[n_train], color="#E74C3C", lw=1.2, ls="--")
    axes[1].set_ylabel("Amplitude (µm)")
    axes[1].set_title(f"Final Model (80/20 chronological)  |  "
                      f"R²_amp: train={r2a_tr:.3f}  test={r2a_te:.3f}  "
                      f"| smooth target: train={r2as_tr:.3f}  test={r2as_te:.3f}")
    axes[1].legend(fontsize=8, ncol=2); axes[1].grid(True, alpha=0.25)

    # Row 2: Rolling-block results
    colors_roll = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(roll_configs)))
    for rnd, cfg in enumerate(roll_configs):
        tr_s, tr_e, te_s, te_e = cfg
        info = roll_preds[rnd]
        t_blk = t[info["te_s_n"]:info["te_e_n"]]
        axes[2].plot(t_blk, A_clean[info["te_s_n"]:info["te_e_n"]],
                     lw=0.5, color="#3498DB", alpha=0.3)
        axes[2].plot(t_blk, info["A_hat"],
                     lw=1.5, color=colors_roll[rnd],
                     label=f"R{rnd+1} R²={info['r2a']:.2f}")
    axes[2].plot(t, A_clean, lw=0.5, color="#3498DB", alpha=0.2)
    axes[2].set_ylabel("Amplitude (µm)")
    axes[2].set_title(f"Rolling-block validation  |  "
                      f"Mean R²_amp = {mean_r2_amp:.3f} over {len(roll_configs)} rounds")
    axes[2].legend(fontsize=7, ncol=len(roll_configs)); axes[2].grid(True, alpha=0.25)

    # Row 3: delta (log correction)
    axes[3].plot(t, y_slow,   lw=0.8, color="#3498DB", alpha=0.7, label="delta_true (smooth)")
    axes[3].plot(t, delta_f,  lw=1.5, color="#E74C3C",            label="delta_pred")
    axes[3].axhline(0, color="k", lw=0.5, ls="--")
    axes[3].axvline(t[n_train], color="#E74C3C", lw=1.2, ls="--")
    axes[3].set_ylabel("log(A_slow / A_phys_ref)")
    axes[3].set_title(f"R²_delta: train={r2d_tr:.3f}  test={r2d_te:.3f}")
    axes[3].legend(fontsize=8); axes[3].grid(True, alpha=0.25)

    # Row 4: Fast residual
    axes[4].plot(t, fast_res,       lw=0.4, color="#9B59B6", alpha=0.4,
                 label=f"fast residual raw  std={fast_res.std():.5f}")
    axes[4].plot(t, fast_res_slow,  lw=0.8, color="#C678DD", alpha=0.7,
                 label=f"fast residual (from smooth target)  std={fast_res_slow.std():.5f}")
    ma = pd.Series(fast_res).rolling(1000, center=True, min_periods=1).mean()
    axes[4].plot(t, ma, lw=1.5, color="k", alpha=0.7, label="1s MA")
    axes[4].axhline(0, color="k", lw=0.5, ls="--")
    axes[4].axvline(t[n_train], color="#E74C3C", lw=1.2, ls="--")
    axes[4].set_ylabel("A_clean − A_slow_hat (µm)")
    axes[4].set_xlabel("Time (s)")
    axes[4].set_title("Fast residual — ถ้า MA ≈ 0 ตลอด = พร้อม Phase 3")
    axes[4].legend(fontsize=8); axes[4].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p1_prediction_full.png"), dpi=150); plt.close()

    # Rolling R² summary
    fig, ax = plt.subplots(figsize=(10, 4))
    rounds = list(range(1, len(roll_configs)+1))
    ax.bar(rounds, roll_r2_amp, color=[
        "#2ECC71" if r > 0.7 else "#F39C12" if r > 0.4 else "#E74C3C"
        for r in roll_r2_amp], alpha=0.8, edgecolor="white")
    ax.axhline(mean_r2_amp, color="k", lw=1.5, ls="--",
               label=f"mean R²={mean_r2_amp:.3f}")
    ax.axhline(0.8, color="green", lw=1.0, ls=":", alpha=0.7, label="R²=0.8")
    ax.set_xlabel("Rolling round")
    ax.set_ylabel("R²_amp (test block)")
    ax.set_title("Rolling-block validation R²_amp per round")
    ax.set_xticks(rounds)
    ax.set_xticklabels([f"R{i}\n{roll_configs[i-1][1]:.0f}→{roll_configs[i-1][2]:.0f}s"
                         for i in rounds], fontsize=8)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.25, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_rolling_r2.png"), dpi=150); plt.close()

    # ── Summary ───────────────────────────────────────────────
    print(f"\n{'='*64}")
    print(f"  SUMMARY — v5 Smooth Target + Rolling Validation")
    print(f"{'='*64}")
    print(f"  Target: A_clean_slow (EMA τ={SMOOTH_TARGET_TAU}s)")
    print(f"  Noise reduced: {(y_raw.std()-y_slow.std())/y_raw.std()*100:.1f}%")
    print()
    print(f"  Rolling-block (future prediction, {len(roll_configs)} rounds):")
    print(f"    Mean R²_delta = {mean_r2_slow:.4f}")
    print(f"    Mean R²_amp   = {mean_r2_amp:.4f}")
    print()
    print(f"  Final (chronological 80/20):")
    print(f"    R²_amp  train={r2a_tr:.4f}  test={r2a_te:.4f}")
    print(f"    R²_delta train={r2d_tr:.4f}  test={r2d_te:.4f}")
    print()
    print(f"  fast residual std = {fast_res.std():.5f}")
    print()
    if r2a_te > 0.7 or mean_r2_amp > 0.6:
        print(f"  ✅ Slow branch พร้อม → proceed to Phase 3 fast model")
        print(f"     Use: predictions_v5.csv → 'residual_fast' column")
    else:
        print(f"  ⚠️  Check p1 row 4: fast residual มี slow trend เหลือไหม?")
        print(f"     ถ้า MA ≈ 0 ตลอด → เริ่ม Phase 3 ได้แม้ R² ยังไม่ถึง 0.8")
        print(f"     ถ้า MA มี slope → ลอง เพิ่ม SMOOTH_TARGET_TAU")
    print(f"\n  Outputs: {OUT_DIR}")
    print(f"    slow_model_v5.pt")
    print(f"    predictions_v5.csv")
    print(f"    p0_training_curve.png")
    print(f"    p1_prediction_full.png  (5 rows)")
    print(f"    p2_rolling_r2.png       (per-round bar chart)")
    print(f"{'='*64}\n")