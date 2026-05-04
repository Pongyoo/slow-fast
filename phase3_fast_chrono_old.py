# ============================================================
# phase3_fast_chrono.py
#
# Fast residual model — Chronological split
# เปลี่ยนจาก interleaved → chrono เพื่อ validate ว่า
# fast model ทำนาย "future residual" ได้จริงไหม
#
# Slow baseline: v4 interleaved (R²_slow_test=0.551)
# Fast split: chronological 70/15/15
#
# ถ้า final R²_test ยังดี → แปลว่า feature set มี info จริง
# ถ้า final R²_test ต่ำ → residual ต้องการ context ที่ train ไม่เห็น
#   → ต้องเก็บข้อมูลเพิ่ม / เพิ่ม state features
#
# เพิ่ม state features ใหม่:
#   phase0         — phase ตอนต้น session (initial state)
#   delta_phase_from_start — phase drift จาก baseline
#   delta_I_from_start     — I drift จาก baseline
#   log_time       — log(1+t) proxy สำหรับ thermal accumulation
#   phase_rate     — rate of phase change (detuning speed)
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

PRED_CSV = r"E:\raw_data\exp5(2026.3.27)\phase2_slow_v4\predictions_v4.csv"
ORIG_CSV = r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_processed_Qm\phase1\data\merged_1k.csv"
OUT_DIR  = r"E:\raw_data\exp5(2026.3.27)\phase3_fast_chrono"

FS = 1000

# ── Chronological split ──
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
# TEST_FRAC  = 0.15

# ── Model ──
USE_GRU      = False
WIN_SIZE     = 200
HIDDEN       = 64
DROPOUT      = 0.20
LR           = 3e-4
WEIGHT_DECAY = 1e-3
EPOCHS       = 200
PATIENCE     = 20
BATCH_SIZE   = 1024

EPS = 1e-9

# ══════════════════════════════════════════════════════════════
#  FEATURES (fast + state features)
# ══════════════════════════════════════════════════════════════

def build_fast_features(df_pred, df_orig, fs=1000):
    """
    v2: เพิ่ม state features เพื่อช่วย chrono split
    
    State features บอก "session อยู่ที่ state ไหน"
    ทำให้โมเดลรู้ว่า test (ปลาย session) มี context ต่างจาก train (ต้น session)
    
    ใหม่:
      phase0           — initial phase (ต้น session, constant ต่อ session)
      delta_phase      — phase drift จาก initial
      delta_I_from_start — I drift จาก initial
      log_time         — log(1+t): thermal accumulation proxy ที่ไม่ monotone เร็วเกิน
      phase_rate       — d(phase_mu30)/dt: speed of detuning
    """
    N   = len(df_pred)
    t   = df_pred["t"].values.astype(np.float64)[:N]
    I   = df_orig["I_rms"].values.astype(np.float64)[:N]

    # ── Electrical ────────────────────────────────────────────
    I_mu5  = pd.Series(I).rolling(int(5*fs),  min_periods=1).mean().to_numpy()
    I_mu30 = pd.Series(I).rolling(int(30*fs), min_periods=1).mean().to_numpy()

    I_dev_short  = I      - I_mu5     # fast electrical deviation
    I_dev_slow   = I_mu5  - I_mu30    # medium-term
    I_std5       = pd.Series(I).rolling(int(5*fs),  min_periods=1).std(ddof=0).fillna(0).to_numpy()
    I_std1       = pd.Series(I).rolling(int(1*fs),  min_periods=1).std(ddof=0).fillna(0).to_numpy()

    # State: I drift from session start
    I0             = float(I_mu30[0])
    delta_I_start  = I_mu30 - I0   # slow I drift จาก baseline

    # ── Phase ─────────────────────────────────────────────────
    has_phase = all(c in df_orig.columns for c in
                    ["phase_sin", "phase_cos", "phase_VI", "phase_mu30"])
    if has_phase:
        sin_phase  = df_orig["phase_sin"].values.astype(np.float64)[:N]
        cos_phase  = df_orig["phase_cos"].values.astype(np.float64)[:N]
        phase_raw  = df_orig["phase_VI"].values.astype(np.float64)[:N]
        phase_mu30 = df_orig["phase_mu30"].values.astype(np.float64)[:N]

        phase_dev  = phase_raw - phase_mu30   # fast phase deviation

        # State features
        phase0           = float(phase_mu30[0])           # initial phase (constant)
        delta_phase_start= phase_mu30 - phase0            # total phase drift จาก start
        phase0_arr       = np.full(N, phase0)             # broadcast เป็น array

        # Phase rate: speed of detuning (เปลี่ยนช้า)
        phase_rate = np.gradient(phase_mu30, 1.0/fs)
        phase_rate = pd.Series(phase_rate).rolling(int(10*fs), min_periods=1).mean().to_numpy()

        print(f"  ✅ Phase loaded")
        print(f"     phase0={np.degrees(phase0):.2f}°")
        print(f"     delta_phase_start range: "
              f"[{np.degrees(delta_phase_start.min()):.1f}°,"
              f"{np.degrees(delta_phase_start.max()):.1f}°]")
    else:
        print(f"  ⚠️  Phase not found")
        sin_phase         = np.zeros(N)
        cos_phase         = np.ones(N)
        phase_dev         = np.zeros(N)
        delta_phase_start = np.zeros(N)
        phase0_arr        = np.zeros(N)
        phase_rate        = np.zeros(N)

    # ── Time / Thermal accumulation ────────────────────────────
    log_time = np.log1p(t)   # log(1+t): บอก thermal accumulation แบบ diminishing

    # ── Slow prediction hint ───────────────────────────────────
    delta_slow_pred = df_pred["delta_pred"].values.astype(np.float64)[:N]

    # ── Stack ─────────────────────────────────────────────────
    feat = np.column_stack([
        # Fast electrical (5)
        I,
        I_dev_short,
        I_dev_slow,
        I_std5,
        I_std1,
        # Phase fast (3)
        sin_phase,
        cos_phase,
        phase_dev,
        # State features — ใหม่ (5)
        phase0_arr,         # initial phase (constant ต่อ session)
        delta_phase_start,  # total phase drift จาก start
        phase_rate,         # detuning speed
        delta_I_start,      # total I drift จาก start
        log_time,           # thermal accumulation proxy
        # Slow hint (1)
        delta_slow_pred,
    ]).astype(np.float32)

    feat_names = [
        "I_rms", "I_dev_short", "I_dev_slow", "I_std5", "I_std1",
        "sin_phase", "cos_phase", "phase_dev",
        "phase0",              # ← NEW: initial state
        "delta_phase_start",   # ← NEW: total phase drift
        "phase_rate",          # ← NEW: detuning speed
        "delta_I_start",       # ← NEW: I drift from start
        "log_time",            # ← NEW: thermal accumulation
        "delta_slow_pred",
    ]
    return feat, feat_names

# ══════════════════════════════════════════════════════════════
#  DATASET / MODEL / TRAIN / PREDICT  (เหมือน v1)
# ══════════════════════════════════════════════════════════════

class FastDS(Dataset):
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
        x = self.X[j - self.win + 1: j + 1] if self.use_gru else self.X[j]
        return x, self.y[j]


class FastMLP(nn.Module):
    def __init__(self, n_feat, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_feat, hidden),      nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden),      nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class FastGRU(nn.Module):
    def __init__(self, n_feat, hidden, dropout):
        super().__init__()
        self.gru  = nn.GRU(n_feat, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        if x.dim() == 2: x = x.unsqueeze(1)
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def train_model(model, tr_ldr, val_ldr, device):
    opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", 0.5, 8, min_lr=1e-5)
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
        history["train"].append(ep_loss); history["val"].append(vl); history["lr"].append(lr_now)

        if vl < best_val:
            best_val   = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"    Early stop @ ep={ep}  best_val={best_val:.6f}"); break
        if ep % 20 == 0:
            print(f"    ep={ep:>4}  train={ep_loss:.6f}  val={vl:.6f}  lr={lr_now:.2e}")

    model.load_state_dict(best_state)
    return history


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
    if offset > 0: y_pred[:offset] = y_pred[offset]
    return y_pred


def r2(yt, yp, mask=None):
    if mask is not None: yt, yp = yt[mask], yp[mask]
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
    print(f"  Phase 3 Fast — Chronological Split (v2 features + state)")
    print(f"  Split: {TRAIN_FRAC*100:.0f}/{VAL_FRAC*100:.0f}/{(1-TRAIN_FRAC-VAL_FRAC)*100:.0f}")
    print(f"  Device: {device}")
    print(f"{'='*64}")

    # ── Load ──────────────────────────────────────────────────
    df_pred = pd.read_csv(PRED_CSV)
    df_orig = pd.read_csv(ORIG_CSV)
    N           = len(df_pred)
    t           = df_pred["t"].values.astype(np.float64)
    A_clean     = df_pred["A_clean"].values.astype(np.float64)
    A_phys_ref  = df_pred["A_phys_ref"].values.astype(np.float64)
    A_slow_hat  = df_pred["A_slow_hat"].values.astype(np.float64)
    residual    = df_pred["residual_fast"].values.astype(np.float64)

    print(f"\n[Load]  N={N:,}  duration={t[-1]:.1f}s")
    print(f"  R²_slow (v4 interleaved): {r2(A_clean, A_slow_hat):.4f}")
    print(f"  residual std: {residual.std():.5f}")

    # ── Chronological split ───────────────────────────────────
    n_train = int(N * TRAIN_FRAC)
    n_val   = int(N * VAL_FRAC)
    n_test  = N - n_train - n_val

    idx_tr  = slice(0,       n_train)
    idx_val = slice(n_train, n_train + n_val)
    idx_te  = slice(n_train + n_val, N)

    mask_tr  = np.zeros(N, bool); mask_tr[idx_tr]  = True
    mask_val = np.zeros(N, bool); mask_val[idx_val] = True
    mask_te  = np.zeros(N, bool); mask_te[idx_te]  = True

    print(f"\n[Split — Chronological]")
    print(f"  train: 0 → {t[n_train-1]:.1f}s  ({n_train:,} samples)")
    print(f"  val:   {t[n_train]:.1f}s → {t[n_train+n_val-1]:.1f}s  ({n_val:,} samples)")
    print(f"  test:  {t[n_train+n_val]:.1f}s → {t[-1]:.1f}s  ({n_test:,} samples)")
    print(f"         ← future prediction: model ไม่เคยเห็น test region มาก่อน")

    # ── Features ──────────────────────────────────────────────
    print(f"\n[Features v2 + state]")
    X, feat_names = build_fast_features(df_pred, df_orig, fs=FS)
    n_feat = X.shape[1]
    for fn in feat_names:
        tag = " ← NEW" if fn in ["phase0","delta_phase_start","phase_rate",
                                  "delta_I_start","log_time"] else ""
        print(f"  {fn}{tag}")

    # ── Normalize on TRAIN ONLY ────────────────────────────────
    mu  = X[idx_tr].mean(0).astype(np.float32)
    std = (X[idx_tr].std(0) + EPS).astype(np.float32)
    X_norm = (X - mu) / std

    # Norm check: state features ใน test อยู่ใน train range ไหม
    print(f"\n[Norm check — state features]")
    for fn in ["delta_phase_start", "log_time", "delta_I_start", "phase_rate"]:
        if fn not in feat_names: continue
        fi     = feat_names.index(fn)
        tr_min = float(X_norm[idx_tr, fi].min())
        tr_max = float(X_norm[idx_tr, fi].max())
        te_min = float(X_norm[idx_te, fi].min())
        te_max = float(X_norm[idx_te, fi].max())
        in_rng = (te_min >= tr_min - 0.5) and (te_max <= tr_max + 0.5)
        flag   = "✅" if in_rng else "⚠️  extrapolation"
        print(f"  {fn:<22} train=[{tr_min:.2f},{tr_max:.2f}]  "
              f"test=[{te_min:.2f},{te_max:.2f}]  {flag}")

    # ── Datasets ──────────────────────────────────────────────
    win    = WIN_SIZE if USE_GRU else 1
    tr_idx  = list(range(0, n_train, 3))
    val_idx = list(range(n_train, n_train + n_val))
    tr_ds  = FastDS(X_norm[idx_tr],  residual[idx_tr],  win, tr_idx,  USE_GRU)
    val_ds = FastDS(X_norm[idx_val], residual[idx_val], win,
                    list(range(0, n_val)), USE_GRU)
    tr_ldr  = DataLoader(tr_ds,  batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ldr = DataLoader(val_ds, batch_size=4096,       shuffle=False, num_workers=0)

    print(f"\n[Data]  train={len(tr_ds):,}  val={len(val_ds):,}  test={n_test:,}")

    # ── Model ─────────────────────────────────────────────────
    if USE_GRU:
        model = FastGRU(n_feat, HIDDEN, DROPOUT).to(device)
    else:
        model = FastMLP(n_feat, HIDDEN, DROPOUT).to(device)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"[Model]  {'GRU' if USE_GRU else 'MLP'}  hidden={HIDDEN}  params={n_p}")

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
        "split":       "chronological",
    }, os.path.join(OUT_DIR, "fast_model_chrono.pt"))

    # ── Predict (ต้อง predict ทีละ split เพราะ X slice ต่างกัน) ──
    # predict บน X_norm เต็ม แล้วแบ่ง mask
    # Note: X_norm normalize ด้วย train stats ทั้งหมด
    fast_pred_full = predict_all(model, X_norm, win, USE_GRU, device)
    A_final = A_slow_hat + fast_pred_full

    # ── Metrics 3 levels ──────────────────────────────────────
    def met3(name, mask):
        r2_phys  = r2(A_clean[mask], A_phys_ref[mask])
        r2_slow  = r2(A_clean[mask], A_slow_hat[mask])
        r2_fast  = r2(residual[mask], fast_pred_full[mask])
        r2_final = r2(A_clean[mask], A_final[mask])
        rmse     = float(np.sqrt(np.mean((A_clean[mask]-A_final[mask])**2)))
        rel      = float(np.mean(np.abs(A_clean[mask]-A_final[mask])
                                 /(A_clean[mask]+EPS))*100)
        print(f"  {name:<6}  phys={r2_phys:>6.3f}  slow={r2_slow:>6.3f}  "
              f"fast={r2_fast:>6.3f}  final={r2_final:>6.3f}  "
              f"RMSE={rmse:.5f}  rel%={rel:.2f}%")
        return r2_phys, r2_slow, r2_fast, r2_final

    print(f"\n[Eval — Chronological 3 levels]")
    print(f"  {'Split':<6}  {'phys':>7}  {'slow':>7}  {'fast':>7}  "
          f"{'final':>7}  {'RMSE':>10}  {'rel%':>6}")
    print(f"  {'-'*62}")
    r2p_tr,  r2s_tr,  r2f_tr,  r2fn_tr  = met3("train", mask_tr)
    r2p_val, r2s_val, r2f_val, r2fn_val = met3("val",   mask_val)
    r2p_te,  r2s_te,  r2f_te,  r2fn_te  = met3("test",  mask_te)

    # Compare vs interleaved fast
    print(f"\n[Comparison: Interleaved vs Chronological]")
    print(f"  {'':20}  {'Interleaved':>12}  {'Chrono (this)':>14}")
    print(f"  {'fast R²_test':20}  {'0.549':>12}  {r2f_te:>14.3f}")
    print(f"  {'final R²_test':20}  {'0.800':>12}  {r2fn_te:>14.3f}")
    print(f"  ↑ ถ้า chrono ใกล้เคียง interleaved = feature set ดีจริง")
    print(f"    ถ้า chrono ต่ำกว่ามาก = โมเดลต้องเห็น late-session state")

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({
            "split": "chronological",
            "model": "GRU" if USE_GRU else "MLP",
            "R2_physics": {"train":r2p_tr,"val":r2p_val,"test":r2p_te},
            "R2_slow":    {"train":r2s_tr,"val":r2s_val,"test":r2s_te},
            "R2_fast":    {"train":r2f_tr,"val":r2f_val,"test":r2f_te},
            "R2_final":   {"train":r2fn_tr,"val":r2fn_val,"test":r2fn_te},
            "interleaved_baseline": {
                "R2_fast_test": 0.549,
                "R2_final_test": 0.800,
            },
        }, f, indent=2)

    pd.DataFrame({
        "t": t, "A_clean": A_clean,
        "A_phys_ref": A_phys_ref, "A_slow_hat": A_slow_hat,
        "fast_pred": fast_pred_full, "A_final": A_final,
        "split": np.where(mask_tr,"train",np.where(mask_val,"val","test")),
    }).to_csv(os.path.join(OUT_DIR, "predictions_chrono.csv"), index=False)

    # ══════════════════════════════════════════════════════════
    #  PLOTS
    # ══════════════════════════════════════════════════════════
    COL = {"train":"#2ECC71","val":"#F39C12","test":"#E74C3C"}

    # Training curve
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(history["train"], lw=1.2, color="#3498DB", label="train")
    ax1.plot(history["val"],   lw=1.2, color="#E74C3C", label="val")
    ax1.set_ylabel("MSE"); ax1.legend(); ax1.grid(True, alpha=0.25)
    ax1.set_title("Fast Model (Chronological) — Training Curve")
    ax2.semilogy(history["lr"], lw=1.0, color="#2ECC71")
    ax2.set_ylabel("LR"); ax2.set_xlabel("Epoch"); ax2.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_training_curve.png"), dpi=150); plt.close()

    # Main: 3-level
    fig, axes = plt.subplots(4, 1, figsize=(14, 14), sharex=True)

    axes[0].plot(t, A_clean,    lw=0.7, color="#3498DB", alpha=0.8, label="A_clean")
    axes[0].plot(t, A_phys_ref, lw=0.8, color="#95A5A6", ls=":",    label="A_phys_ref", alpha=0.7)
    axes[0].plot(t, A_slow_hat, lw=1.0, color="#F39C12", ls="--",   label="A_slow (v4)")
    axes[0].plot(t, A_final,    lw=1.5, color="#E74C3C",             label="A_final")
    # shade splits
    for nm, col in COL.items():
        m = {"train":mask_tr,"val":mask_val,"test":mask_te}[nm]
        axes[0].axvspan(t[m][0], t[m][-1], alpha=0.08, color=col, label=nm)
    axes[0].axvline(t[n_train],         color="#F39C12", lw=1.2, ls="--", alpha=0.7)
    axes[0].axvline(t[n_train+n_val],   color="#E74C3C", lw=1.2, ls="--", alpha=0.7)
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title(
        f"Chronological Split  |  "
        f"R²: phys={r2p_te:.3f} → slow={r2s_te:.3f} → final={r2fn_te:.3f}  [test]")
    axes[0].legend(fontsize=7, ncol=3); axes[0].grid(True, alpha=0.25)

    axes[1].plot(t, residual,       lw=0.5, color="#3498DB", alpha=0.5, label="residual true")
    axes[1].plot(t, fast_pred_full, lw=1.2, color="#E74C3C",             label="fast pred")
    axes[1].axhline(0, color="k", lw=0.5, ls="--")
    axes[1].axvline(t[n_train],       color="#F39C12", lw=1.2, ls="--", alpha=0.7)
    axes[1].axvline(t[n_train+n_val], color="#E74C3C", lw=1.2, ls="--", alpha=0.7)
    axes[1].set_ylabel("Fast residual (µm)")
    axes[1].set_title(f"Fast pred  |  R²_fast: train={r2f_tr:.3f}  "
                      f"val={r2f_val:.3f}  test={r2f_te:.3f}")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

    # Error comparison
    err_slow  = A_clean - A_slow_hat
    err_final = A_clean - A_final
    axes[2].plot(t, err_slow,  lw=0.5, color="#F39C12", alpha=0.7,
                 label=f"slow error  std={err_slow.std():.5f}")
    axes[2].plot(t, err_final, lw=0.8, color="#E74C3C", alpha=0.8,
                 label=f"final error  std={err_final.std():.5f}")
    axes[2].axhline(0, color="k", lw=0.5, ls="--")
    axes[2].axvline(t[n_train],       color="#F39C12", lw=1.2, ls="--", alpha=0.7)
    axes[2].axvline(t[n_train+n_val], color="#E74C3C", lw=1.2, ls="--", alpha=0.7)
    axes[2].set_ylabel("Error (µm)")
    axes[2].set_title("Error: slow vs final  (test region ที่ขวาเส้นแดง)")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25)

    # R² bar chart
    splits   = ["train", "val", "test"]
    r2_phys  = [r2p_tr,  r2p_val,  r2p_te]
    r2_slow  = [r2s_tr,  r2s_val,  r2s_te]
    r2_final = [r2fn_tr, r2fn_val, r2fn_te]
    x  = np.arange(len(splits)); bw = 0.25
    axes[3].bar(x-bw, r2_phys,  bw, label="Physics",     color="#95A5A6", alpha=0.8)
    axes[3].bar(x,    r2_slow,  bw, label="Slow (v4)",   color="#F39C12", alpha=0.8)
    axes[3].bar(x+bw, r2_final, bw, label="Final (chrono)", color="#E74C3C", alpha=0.8)
    axes[3].axhline(0.8, color="green", lw=1.0, ls="--", alpha=0.7, label="R²=0.8")
    axes[3].axhline(0.0, color="k",     lw=0.5, ls="--")
    axes[3].set_xticks(x); axes[3].set_xticklabels(splits)
    axes[3].set_ylabel("R²_amp"); axes[3].set_xlabel("Split")
    axes[3].set_title("R² improvement: Physics → Slow → Final (Chronological)")
    axes[3].legend(fontsize=8); axes[3].grid(True, alpha=0.25, axis="y")
    axes[3].set_ylim(min(-0.5, min(r2_phys+r2_slow+r2_final)-0.1), 1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p1_3level_chrono.png"), dpi=150); plt.close()

    # Per-split zoom
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    for ax, (nm, col) in zip(axes, COL.items()):
        m   = {"train":mask_tr,"val":mask_val,"test":mask_te}[nm]
        r2v = {"train":r2fn_tr,"val":r2fn_val,"test":r2fn_te}[nm]
        ax.plot(t[m], A_clean[m],    lw=0.8, color="#3498DB", label="A_clean")
        ax.plot(t[m], A_slow_hat[m], lw=1.0, color="#F39C12", ls="--", label="A_slow")
        ax.plot(t[m], A_final[m],    lw=1.3, color=col, label="A_final")
        ax.set_title(f"{nm.upper()}  R²_final={r2v:.3f}")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (µm)")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.25)
    plt.suptitle("Chronological Split — A_final per split", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_split_zoom.png"), dpi=150); plt.close()

    # ── Summary ───────────────────────────────────────────────
    print(f"\n{'='*64}")
    print(f"  SUMMARY — Fast Chrono + State Features")
    print(f"{'='*64}")
    print(f"  {'Split':<6}  {'Physics':>8}  {'Slow':>8}  {'Final':>8}  {'Δ':>8}")
    print(f"  {'-'*44}")
    for nm, rp, rs, rf in zip(["train","val","test"],
                               [r2p_tr,r2p_val,r2p_te],
                               [r2s_tr,r2s_val,r2s_te],
                               [r2fn_tr,r2fn_val,r2fn_te]):
        d = rf-rs; arrow = "↑" if d > 0 else "↓"
        print(f"  {nm:<6}  {rp:>8.3f}  {rs:>8.3f}  {rf:>8.3f}  {arrow}{abs(d):>6.3f}")
    print()

    # Interpret
    if r2fn_te > 0.75:
        print(f"  ✅ R²_final test={r2fn_te:.3f} — chronological validation แข็งแรง")
        print(f"     → พูดได้ว่า: model predicts future amplitude within session")
    elif r2fn_te > 0.5:
        print(f"  ⚠️  R²_final test={r2fn_te:.3f} — บางส่วน")
        if r2fn_te > r2s_te:
            print(f"     ✅ Fast branch ช่วย: {r2s_te:.3f} → {r2fn_te:.3f}")
            print(f"     → state features ช่วยบางส่วน")
            print(f"     → เก็บหลาย run จะทำให้ chrono แข็งขึ้นอีก")
        else:
            print(f"     ⚠️  Fast ไม่ช่วย — test region นอก distribution เกินไป")
            print(f"     → feature ยังไม่พอบอก thermal state ปลาย session")
    else:
        print(f"  ❌ R²_final test={r2fn_te:.3f}")
        print(f"     → test region (ปลาย session) นอก distribution ของ train")
        print(f"     → state features ยังไม่เพียงพอ")
        print(f"     → ต้องเก็บข้อมูลหลาย run ให้ train เห็น state ครบ")

    print(f"\n  Outputs: {OUT_DIR}")
    print(f"    fast_model_chrono.pt")
    print(f"    predictions_chrono.csv")
    print(f"    p0_training_curve.png")
    print(f"    p1_3level_chrono.png  ← main diagnostic")
    print(f"    p2_split_zoom.png")
    print(f"{'='*64}\n")
    print(f"  Next:")
    print(f"  ถ้า test ดีขึ้น   → chrono validation แข็ง → เริ่ม cross-session")
    print(f"  ถ้า test ยังต่ำ  → ต้องเก็บหลาย run ให้ครอบ thermal state ครบ")