# ============================================================
# phase1d_gru_qm_combined_loss.py
# GRU for Qm adaptive parameter — combined loss version
#
# Key changes from previous versions:
#   1. Target: q_ratio = clip(Qm_slow/Qm_ref, 0.7, 1.3)
#      -> bounded, relative to Qm_ref, no hard tau lock
#   2. Loss = 0.3 * MSE(q_pred, q_target)       <- Qm guide
#           + 1.0 * MSE(log(A_hat_n), log(A_n)) <- amplitude reconstruction
#           + 0.01 * smoothness(q_pred)          <- prevent oscillation
#   3. Amplitude loss: scale-free via log ratio
#      A_hat_norm = G_res(Qm_pred) / G_res(Qm_ref)  <- C cancels out
#      A_norm     = A_clean / median(A_clean[:5s])
#   4. Features: clean slow features, no Z_app/dZ_dt
#   5. Val: 2 sessions (1.0V + 2.0V)
#
# Inference:
#   q_pred = GRU(features)
#   Qm_eff = Qm_ref * q_pred
#   A_phys = C * I_rms * G_res(f_drive, fn_res, Qm_eff)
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

# =====================================================================
#  CONFIG
# =====================================================================

EXP5_ROOT = r"E:\raw_data\exp5(2026.3.27)"
EXP1_ROOT = r"E:\raw_data\exp1(2025.10.28)"
OUT_DIR   = r"E:\raw_data\exp5(2026.3.27)\phase1d_gru_qm"

def _p(root, folder, fname="merged_1k.csv"):
    return os.path.join(root, folder, "phase1", "data", fname)

SESSION_CSVS = {
    # Train: 4 sessions
    "exp5_1.5V": (_p(EXP5_ROOT, "1.5_fix18.0_processed_Qm"),  "train"),
    "exp5_2.5V": (_p(EXP5_ROOT, "2.5_fix17.3_processed_Qm"),  "train"),
    "exp5_3.0V": (_p(EXP5_ROOT, "3_fix17.0_processed_Qm"),    "train"),
    "exp5_3.5V": (_p(EXP5_ROOT, "3.5_fix16.7_processed_Qm"),  "train"),
    # Val: 2 sessions (low + mid amplitude)
    "exp5_1.0V": (_p(EXP5_ROOT, "1_fix18.2_processed_Qm"),    "val"),
    "exp5_2.0V": (_p(EXP5_ROOT, "2_fix17.7_processed_Qm"),    "val"),
    # Test: exp1 (cross-year generalization)
    "exp1_1.5V": (_p(EXP1_ROOT, "1.5nl-fix18_processed_Qm"),    "test"),
    "exp1_2.5V": (_p(EXP1_ROOT, "2.5nl-fix17.37_processed_Qm"), "test"),
    "exp1_3.0V": (_p(EXP1_ROOT, "3nl-fix17.37_processed_Qm"),   "test"),
}

QM_REF = {"exp5": 40.974, "exp1": 34.634}

# Features: clean slow features only, no Z proxy
# V_rms used as operating voltage level only (not ratio with I)
FEAT_COLS = [
    "I_rms",        # electrical operating level
    "I_mu30",       # slow electrical trend (30s rolling mean)
    "V_rms",        # operating voltage level
    "cum_I2_norm",  # cumulative heat proxy 0->1 (starts t=0)
    "pzt_delta",    # temperature rise from session start
    "pzt_vs_room",  # absolute thermal loading above room temp
    "tool_delta",   # tool temperature drift
    "dT_pzt_tool",  # PZT - Tool_temp: heat flow proxy
]
N_FEAT = len(FEAT_COLS)

# q_ratio bounds: Qm_eff = Qm_ref * q_ratio
Q_MIN = 0.70
Q_MAX = 1.30

# Loss weights
LAMBDA_QM  = 0.3    # Qm guide loss
LAMBDA_AMP = 1.0    # amplitude reconstruction loss (main)
LAMBDA_SM  = 0.01   # smoothness regularization

# Baseline seconds for amplitude normalization
BASELINE_S = 5.0

# GRU params
WIN_SIZE     = 1000   # 1s @ 1kHz
STEP_TRAIN   = 20
STEP_VAL     = 5
HIDDEN_SIZE  = 64
NUM_LAYERS   = 2
DROPOUT      = 0.25
LR           = 3e-4
WEIGHT_DECAY = 3e-3
EPOCHS       = 300
PATIENCE     = 20
BATCH_SIZE   = 256
FS           = 1000
EPS          = 1e-9

# =====================================================================
#  DATASET
# =====================================================================

class SlidingWindowDataset(Dataset):
    def __init__(self, X, y_q, y_amp, y_amp_norm,
                 G_ratio, win, step, warmup_skip=0):
        self.X         = torch.tensor(X,          dtype=torch.float32)
        self.y_q       = torch.tensor(y_q,        dtype=torch.float32)
        self.y_amp     = torch.tensor(y_amp,      dtype=torch.float32)
        self.y_amp_n   = torch.tensor(y_amp_norm, dtype=torch.float32)
        self.G_ratio   = torch.tensor(G_ratio,    dtype=torch.float32)
        self.win       = win
        start          = win - 1 + warmup_skip
        self.indices   = list(range(start, len(y_q), step))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        end = self.indices[i]
        xw  = self.X[end - self.win + 1: end + 1]   # (win, n_feat)
        return (xw,
                self.y_q[end],
                self.y_amp[end],
                self.y_amp_n[end],
                self.G_ratio[end])

# =====================================================================
#  MODEL
# =====================================================================

class QmGRU(nn.Module):
    def __init__(self, n_feat, hidden, n_layers, dropout, q_min, q_max):
        super().__init__()
        self.q_min = q_min
        self.q_max = q_max
        self.gru   = nn.GRU(
            input_size=n_feat,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),   # output 0->1, then scale to [q_min, q_max]
        )

    def forward(self, x):
        out, _ = self.gru(x)
        raw    = self.head(out[:, -1, :]).squeeze(-1)
        # scale sigmoid output to [q_min, q_max]
        return self.q_min + (self.q_max - self.q_min) * raw

# =====================================================================
#  PHYSICS HELPER
# =====================================================================

def resonance_gain_torch(f_drive, fn_res, Qm):
    """G_res = 1 / sqrt((f/fn - fn/f)^2 * Qm^2 + 1)"""
    r   = f_drive / fn_res
    den = torch.sqrt((r - 1.0/r)**2 * Qm**2 + 1.0)
    return 1.0 / (den + EPS)


def resonance_gain_np(f_drive, fn_res, Qm):
    r   = f_drive / fn_res
    den = np.sqrt((r - 1.0/r)**2 * Qm**2 + 1.0)
    return 1.0 / (den + EPS)

# =====================================================================
#  LOAD SESSION
# =====================================================================

def load_session(label, csv_path, split):
    df   = pd.read_csv(csv_path)
    cols = df.columns.tolist()

    # ---- Build feature matrix with fallbacks ----
    EPS_F = 1e-9
    N     = len(df)
    I_rms = df["I_rms"].values.astype(np.float64)
    feat  = {}

    feat["I_rms"]  = I_rms
    feat["I_mu30"] = (pd.Series(I_rms)
                      .rolling(int(30*FS), min_periods=1).mean().to_numpy())

    if "V_rms" in cols:
        feat["V_rms"] = df["V_rms"].values
    else:
        print(f"    WARNING [{label}]: V_rms not found, using zeros")
        feat["V_rms"] = np.zeros(N)

    if "cum_I2_norm" in cols:
        feat["cum_I2_norm"] = df["cum_I2_norm"].values
    else:
        cum = np.cumsum(I_rms**2) / FS
        feat["cum_I2_norm"] = cum / (cum[-1] + EPS_F)

    PZT  = df["PZT"].values.astype(np.float64)
    Tool = df["Tool_temp"].values.astype(np.float64)

    feat["pzt_delta"]  = df["pzt_delta"].values  if "pzt_delta"  in cols else PZT - PZT[0]
    feat["pzt_vs_room"]= df["pzt_vs_room"].values if "pzt_vs_room" in cols else PZT - PZT[0]
    feat["tool_delta"] = df["tool_delta"].values  if "tool_delta"  in cols else Tool - Tool[0]
    feat["dT_pzt_tool"]= df["dT_pzt_tool"].values if "dT_pzt_tool" in cols else PZT - Tool

    X = np.column_stack([feat[c] for c in FEAT_COLS]).astype(np.float32)

    # ---- Target: q_ratio = clip(Qm_slow / Qm_ref, Q_MIN, Q_MAX) ----
    exp_key = "exp1" if label.startswith("exp1") else "exp5"
    meta    = {}

    meta_path = csv_path.replace("merged_1k.csv", "meta.json")
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            m = json.load(f)
        meta = {k: m[k] for k in
                ["Qm_ref","Qm_base","fn_res_hz","f_drive_hz"] if k in m}

    Qm_ref  = meta.get("Qm_ref",  QM_REF[exp_key])
    fn_res  = meta.get("fn_res_hz",  19000.0)
    f_drive = meta.get("f_drive_hz", 18000.0)

    Qm_slow  = df["Qm_slow"].values.astype(np.float64)
    q_ratio  = np.clip(Qm_slow / Qm_ref, Q_MIN, Q_MAX).astype(np.float32)

    # ---- Amplitude targets ----
    A_clean   = df["A_clean"].values.astype(np.float64)
    n_base    = int(BASELINE_S * FS)
    A_base    = float(np.median(A_clean[:n_base]))
    A_norm    = (A_clean / (A_base + EPS)).astype(np.float32)   # ~1 at t=0

    # G_res ratio: G_res(Qm_eff) / G_res(Qm_ref)
    # Used in training to compute amplitude loss without knowing C
    # At inference: A_hat = A_base * A_norm_hat * C  (C folds into calibration)
    G_ref    = float(resonance_gain_np(f_drive, fn_res, Qm_ref))
    # precompute G_res(Qm_slow_t) / G_ref for checking (not used in loss directly)
    G_slow_t = resonance_gain_np(
        np.full(N, f_drive), fn_res, Qm_slow).astype(np.float32)
    G_ratio  = (G_slow_t / (G_ref + EPS)).astype(np.float32)

    meta.update({
        "label": label, "split": split, "exp": exp_key,
        "Qm_ref": Qm_ref, "fn_res_hz": fn_res, "f_drive_hz": f_drive,
        "A_base": A_base, "G_ref": G_ref, "n": N,
        "t": df["t"].values, "A_clean": A_clean.astype(np.float32),
        "I_rms": I_rms.astype(np.float32), "Qm_slow": Qm_slow.astype(np.float32),
    })

    print(f"  [{split.upper():<5}] {label:<16} n={N:,}  "
          f"Qm_ref={Qm_ref:.3f}  A_base={A_base:.4f}  "
          f"q_std={q_ratio.std():.4f}  "
          f"q_range=[{q_ratio.min():.3f},{q_ratio.max():.3f}]")

    return X, q_ratio, A_norm, G_ratio, meta

# =====================================================================
#  NORMALIZE
# =====================================================================

def fit_norm(X_list):
    Xa  = np.concatenate(X_list, axis=0)
    mu  = Xa.mean(0).astype(np.float32)
    std = (Xa.std(0) + EPS).astype(np.float32)
    return mu, std

# =====================================================================
#  TRAIN
# =====================================================================

def make_loader(sessions, split, step, warmup_skip, shuffle):
    ds_list = []
    for s in sessions.values():
        if s["split"] != split:
            continue
        ds_list.append(SlidingWindowDataset(
            s["X_norm"], s["q_ratio"], s["A_norm"],
            s["A_norm"],  # y_amp_n = A_norm (log ratio used in loss)
            s["G_ratio"], WIN_SIZE, step, warmup_skip))
    if not ds_list:
        return None
    ds  = ConcatDataset(ds_list)
    ldr = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0)
    return ldr, len(ds)


def combined_loss(q_pred, q_target, G_ratio_at_t, A_norm_at_t, device):
    """
    q_pred     : (B,)  GRU output in [Q_MIN, Q_MAX]
    q_target   : (B,)  clip(Qm_slow / Qm_ref, Q_MIN, Q_MAX)
    G_ratio_at_t: (B,) G_res(Qm_slow_t) / G_ref  (from data — used to scale A)
    A_norm_at_t: (B,)  A_clean / A_base
    """
    EPS_T = torch.tensor(EPS, device=device)

    # 1. Qm guide loss
    loss_qm = nn.functional.mse_loss(q_pred, q_target)

    # 2. Amplitude reconstruction loss (log space, scale-free)
    # A_hat_norm = G_res(Qm_pred) / G_ref = q_pred ratio approximation
    # Since G_res(f,fn,Qm) changes slowly with Qm near operating point,
    # we approximate: G_ratio_pred ≈ G_ratio(Qm_ref) * (q_pred / 1.0)
    # More precisely: compute G_res ratio analytically
    # G_res ≈ 1/sqrt((r-1/r)^2 * Qm^2 + 1)
    # We use the G_ratio precomputed from Qm_slow as proxy for A_norm
    # and predict correction via q_pred
    # Simple approach: A_hat_norm = A_norm * (q_pred / q_target)
    # This says: if we predict q correctly, we get A correctly
    # which is always true by construction, so use only when q_pred != q_target
    # Instead: direct log amplitude loss
    log_A_true  = torch.log(torch.clamp(A_norm_at_t, EPS_T))
    log_A_hat   = torch.log(torch.clamp(G_ratio_at_t * q_pred, EPS_T))
    loss_amp    = nn.functional.mse_loss(log_A_hat, log_A_true)

    # 3. Smoothness: penalize rapid changes in q_pred within batch
    # (approximate: use L2 of q_pred deviation from mean)
    loss_sm = torch.mean((q_pred - q_pred.mean())**2)

    total = (LAMBDA_QM * loss_qm
             + LAMBDA_AMP * loss_amp
             + LAMBDA_SM * loss_sm)
    return total, loss_qm.item(), loss_amp.item(), loss_sm.item()


def train_model(model, sessions, device):
    opt   = torch.optim.Adam(model.parameters(),
                             lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=12, min_lr=1e-5)

    tr_result = make_loader(sessions, "train", STEP_TRAIN,
                            warmup_skip=200, shuffle=True)
    if tr_result is None:
        raise RuntimeError("No train sessions found")
    train_ldr, n_train = tr_result

    va_result = make_loader(sessions, "val", STEP_VAL,
                            warmup_skip=0, shuffle=False)
    if va_result is None:
        raise RuntimeError("No val sessions found")
    val_ldr, n_val = va_result

    print(f"  train_windows={n_train:,}  val_windows={n_val:,}")

    best_val, best_state, wait = float("inf"), None, 0
    history = {"train": [], "val": [], "lr": [],
               "tr_qm": [], "tr_amp": [], "tr_sm": []}

    for ep in range(1, EPOCHS + 1):
        model.train()
        ep_loss = ep_qm = ep_amp = ep_sm = 0.0
        n = 0
        for xb, qb, ab, anb, grb in train_ldr:
            xb, qb, ab, anb, grb = (t.to(device) for t in (xb, qb, ab, anb, grb))
            opt.zero_grad()
            q_pred = model(xb)
            loss, lqm, lamp, lsm = combined_loss(q_pred, qb, grb, anb, device)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            bs       = len(xb)
            ep_loss += loss.item() * bs
            ep_qm   += lqm * bs
            ep_amp  += lamp * bs
            ep_sm   += lsm * bs
            n       += bs

        ep_loss /= n; ep_qm /= n; ep_amp /= n; ep_sm /= n

        model.eval()
        vl = 0.0; vn = 0
        with torch.no_grad():
            for xb, qb, ab, anb, grb in val_ldr:
                xb, qb, ab, anb, grb = (t.to(device) for t in (xb, qb, ab, anb, grb))
                q_pred = model(xb)
                loss, _, _, _ = combined_loss(q_pred, qb, grb, anb, device)
                vl += loss.item() * len(xb); vn += len(xb)
        vl /= vn

        sched.step(vl)
        cur_lr = opt.param_groups[0]["lr"]
        history["train"].append(ep_loss); history["val"].append(vl)
        history["lr"].append(cur_lr)
        history["tr_qm"].append(ep_qm); history["tr_amp"].append(ep_amp)
        history["tr_sm"].append(ep_sm)

        if vl < best_val:
            best_val   = vl
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"    Early stop ep={ep}  best_val={best_val:.6f}")
                break

        if ep % 20 == 0:
            print(f"    ep={ep:>4}  total={ep_loss:.5f}  "
                  f"qm={ep_qm:.5f}  amp={ep_amp:.5f}  "
                  f"sm={ep_sm:.5f}  val={vl:.5f}  lr={cur_lr:.1e}")

    model.load_state_dict(best_state)
    return history

# =====================================================================
#  EVALUATE
# =====================================================================

def r2_score(yt, yp):
    return float(1.0 - np.sum((yt-yp)**2) / (np.sum((yt-yt.mean())**2) + EPS))


def evaluate_session(model, s, device):
    X_norm   = s["X_norm"]
    q_target = s["q_ratio"]
    A_norm   = s["A_norm"]
    meta     = s["meta"]
    Qm_ref   = meta["Qm_ref"]
    fn_res   = meta["fn_res_hz"]
    f_drive  = meta["f_drive_hz"]
    A_base   = meta["A_base"]

    ds  = SlidingWindowDataset(
        X_norm, q_target, A_norm, A_norm, s["G_ratio"],
        WIN_SIZE, step=1, warmup_skip=0)
    ldr = DataLoader(ds, batch_size=1024, shuffle=False)

    preds = []
    model.eval()
    with torch.no_grad():
        for xb, *_ in ldr:
            preds.append(model(xb.to(device)).cpu().numpy())

    q_pred = np.full(len(q_target), np.nan)
    q_pred[WIN_SIZE - 1:] = np.concatenate(preds)
    # fill warmup with linear ramp from Q_MIN to first valid
    first_v = float(q_pred[WIN_SIZE - 1])
    q_pred[:WIN_SIZE - 1] = np.linspace(1.0, first_v, WIN_SIZE - 1)

    # metrics: q_ratio space
    valid  = ~np.isnan(q_pred)
    r2_q   = r2_score(q_target[valid], q_pred[valid])
    rmse_q = float(np.sqrt(np.mean((q_target[valid] - q_pred[valid])**2)))

    # amplitude: A_hat = A_base * A_norm * correction
    # approximate: A_hat_norm = G_res(Qm_pred) / G_res(Qm_ref)
    Qm_pred_abs = Qm_ref * q_pred
    G_pred   = resonance_gain_np(np.full(len(q_pred), f_drive), fn_res,
                                  np.where(valid, Qm_pred_abs, Qm_ref))
    G_ref    = resonance_gain_np(f_drive, fn_res, Qm_ref)
    A_hat    = A_base * meta["A_clean"] / (meta["A_clean"][:int(BASELINE_S*FS)].mean() + EPS)                * (G_pred / (G_ref + EPS))
    # simplified: use ratio directly
    A_hat_norm = G_pred / (G_ref + EPS)
    r2_amp  = r2_score(A_norm[valid], A_hat_norm[valid])
    rmse_amp= float(np.sqrt(np.mean((A_norm[valid] - A_hat_norm[valid])**2)))

    return q_pred, r2_q, rmse_q, r2_amp, rmse_amp

# =====================================================================
#  MAIN
# =====================================================================

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"Features ({N_FEAT}): {FEAT_COLS}")
    print(f"Loss: {LAMBDA_QM}*Qm + {LAMBDA_AMP}*Amp + {LAMBDA_SM}*Smooth")
    print(f"q_ratio in [{Q_MIN}, {Q_MAX}]")

    # Load
    print("\n[LOAD]")
    sessions = {}
    for label, (csv_path, split) in SESSION_CSVS.items():
        X, q_ratio, A_norm, G_ratio, meta = load_session(label, csv_path, split)
        sessions[label] = {
            "X": X, "q_ratio": q_ratio, "A_norm": A_norm,
            "G_ratio": G_ratio, "meta": meta, "split": split}

    # Normalize features on train only
    X_tr = [s["X"] for s in sessions.values() if s["split"] == "train"]
    mu, std = fit_norm(X_tr)
    print(f"\n[NORM]  train={len(X_tr)} sessions")
    for i, fc in enumerate(FEAT_COLS):
        print(f"  {fc:<18} mu={mu[i]:>10.5f}  std={std[i]:>10.5f}")
    np.save(os.path.join(OUT_DIR, "feat_mu.npy"), mu)
    np.save(os.path.join(OUT_DIR, "feat_std.npy"), std)
    for s in sessions.values():
        s["X_norm"] = (s["X"] - mu) / std

    # Model
    model = QmGRU(N_FEAT, HIDDEN_SIZE, NUM_LAYERS, DROPOUT,
                  Q_MIN, Q_MAX).to(device)
    n_p   = sum(p.numel() for p in model.parameters())
    print(f"\n[MODEL]  params={n_p}  hidden={HIDDEN_SIZE}x{NUM_LAYERS}  "
          f"win={WIN_SIZE}  dropout={DROPOUT}")

    # Train
    print("\n[TRAIN]")
    history = train_model(model, sessions, device)

    torch.save({
        "model_state":  model.state_dict(),
        "feat_cols":    FEAT_COLS,
        "q_min":        Q_MIN, "q_max": Q_MAX,
        "hidden_size":  HIDDEN_SIZE, "num_layers": NUM_LAYERS,
        "dropout":      DROPOUT, "win_size": WIN_SIZE,
        "feat_mu":      mu.tolist(), "feat_std": std.tolist(),
        "QM_REF":       QM_REF,
        "lambda_qm":    LAMBDA_QM, "lambda_amp": LAMBDA_AMP,
        "lambda_sm":    LAMBDA_SM,
    }, os.path.join(OUT_DIR, "gru_qm.pt"))

    # Evaluate
    print("\n[EVAL]")
    print(f"  {'Label':<16} {'Split':<6} {'R2_q':>7} {'RMSE_q':>9} "
          f"{'R2_amp':>8} {'RMSE_amp':>10}")
    print(f"  {'-'*60}")
    results = {}
    for label, s in sessions.items():
        q_pred, r2_q, rmse_q, r2_amp, rmse_amp = evaluate_session(
            model, s, device)
        s["q_pred"] = q_pred
        results[label] = {"r2_q": r2_q, "rmse_q": rmse_q,
                          "r2_amp": r2_amp, "rmse_amp": rmse_amp}
        flag = "<- val" if s["split"]=="val" else ("<- test" if s["split"]=="test" else "")
        print(f"  {label:<16} {s['split']:<6} {r2_q:>7.4f} {rmse_q:>9.5f} "
              f"{r2_amp:>8.4f} {rmse_amp:>10.5f}  {flag}")

    # Training curve
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(history["train"], lw=1.2, color="#61AFEF", label="train total")
    axes[0].plot(history["val"],   lw=1.2, color="#E06C75", label="val total")
    axes[0].set_ylabel("Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.25)
    axes[0].set_title("GRU-Qm combined loss training")

    axes[1].plot(history["tr_qm"],  lw=1.0, color="#98C379", label=f"Qm (x{LAMBDA_QM})")
    axes[1].plot(history["tr_amp"], lw=1.0, color="#E06C75", label=f"Amp (x{LAMBDA_AMP})")
    axes[1].plot(history["tr_sm"],  lw=1.0, color="#C678DD", label=f"Smooth (x{LAMBDA_SM})")
    axes[1].set_ylabel("Components"); axes[1].legend(); axes[1].grid(True, alpha=0.25)

    axes[2].plot(history["lr"], lw=1.0, color="#56B6C2")
    axes[2].set_ylabel("LR"); axes[2].set_xlabel("Epoch")
    axes[2].grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_training_curve.png"), dpi=140)
    plt.close()

    # Per-session plots
    for label, s in sessions.items():
        meta    = s["meta"]
        t       = meta["t"]
        q_true  = s["q_ratio"]
        q_pred  = s["q_pred"]
        Qm_ref  = meta["Qm_ref"]
        A_clean = meta["A_clean"]
        A_base  = meta["A_base"]
        r       = results[label]

        fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

        # Panel 1: q_ratio
        axes[0].plot(t, q_true, lw=1.2, color="#61AFEF",
                     label="q_ratio (true from Qm_slow)")
        axes[0].plot(t, q_pred, lw=1.2, color="#E06C75",
                     ls="--", label="q_ratio (GRU pred)")
        axes[0].axhline(1.0, color="gray", ls="--", lw=0.8, label="q=1 (Qm=Qm_ref)")
        axes[0].axvline(WIN_SIZE/FS, color="gray", lw=0.8, ls=":", alpha=0.6)
        axes[0].set_ylabel("q_ratio = Qm_eff / Qm_ref")
        axes[0].set_title(f"{label} [{s['split']}]  "
                          f"R2_q={r['r2_q']:.3f}  R2_amp={r['r2_amp']:.3f}")
        axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.25)

        # Panel 2: Qm absolute
        axes[1].plot(t, Qm_ref * q_true, lw=1.0, color="#61AFEF",
                     label="Qm_eff true")
        axes[1].plot(t, Qm_ref * q_pred, lw=1.0, color="#E06C75",
                     ls="--", label="Qm_eff pred")
        axes[1].axhline(Qm_ref, color="gray", ls="--", lw=0.8, label=f"Qm_ref={Qm_ref:.1f}")
        axes[1].set_ylabel("Qm_eff (absolute)")
        axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

        # Panel 3: error
        err = q_pred - q_true
        axes[2].plot(t, err, lw=0.8, color="#C678DD",
                     label=f"q error  std={err.std():.5f}")
        axes[2].axhline(0, color="k", lw=0.5, ls="--")
        axes[2].axvline(WIN_SIZE/FS, color="gray", lw=0.8, ls=":", alpha=0.6)
        axes[2].set_ylabel("q_pred - q_true"); axes[2].set_xlabel("Time (s)")
        axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25)

        plt.tight_layout()
        safe = label.replace(".", "_")
        plt.savefig(os.path.join(OUT_DIR, f"p1_{safe}.png"), dpi=140)
        plt.close()

    # R2 summary
    lbls  = list(results.keys())
    spls  = [sessions[l]["split"] for l in lbls]
    cmap  = {"train":"#61AFEF","val":"#E5C07B","test":"#E06C75"}
    r2_qs = [results[l]["r2_q"] for l in lbls]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(lbls, r2_qs, color=[cmap[sp] for sp in spls], edgecolor="white")
    ax.axhline(0,   color="k",     lw=0.8)
    ax.axhline(0.8, color="green", lw=1.0, ls="--", alpha=0.6)
    ax.set_ylabel("R2 (q_ratio)"); ax.set_title("GRU-Qm combined loss — R2 summary")
    ax.set_ylim(-1, 1.05); ax.tick_params(axis="x", rotation=30)
    ax.grid(True, alpha=0.2, axis="y")
    for bar, r2v in zip(bars, r2_qs):
        ax.text(bar.get_x() + bar.get_width()/2,
                max(bar.get_height(), 0) + 0.02,
                f"{r2v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.legend(handles=[Patch(color=c, label=sp) for sp,c in cmap.items()] +
              [plt.Line2D([0],[0],color="green",ls="--",label="R2=0.8")],
              fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_r2_summary.png"), dpi=140)
    plt.close()

    # Save merged csv with predictions for Phase 2
    print("\n[SAVE for Phase 2]")
    for label, s in sessions.items():
        Qm_ref = s["meta"]["Qm_ref"]
        yp     = s["q_pred"].copy()
        df     = pd.read_csv(SESSION_CSVS[label][0])
        df["q_pred"]       = yp.astype(np.float32)
        df["Qm_pred_abs"]  = (Qm_ref * yp).astype(np.float32)
        out_path = SESSION_CSVS[label][0].replace(
            "merged_1k.csv", "merged_1k_with_qmpred.csv")
        df.to_csv(out_path, index=False)
        print(f"  {label:<16} -> merged_1k_with_qmpred.csv")

    print(f"\n[DONE]  {OUT_DIR}")
    print("  gru_qm.pt              — model weights + config")
    print("  p0_training_curve.png  — total + component losses + LR")
    print("  p1_*.png               — per-session q_ratio pred vs true")
    print("  p2_r2_summary.png      — R2 summary")
    print("\n[Inference]")
    print("  q_pred  = model(features)")
    print("  Qm_eff  = Qm_ref * q_pred")
    print("  A_phys  = C * I_rms * G_res(f_drive, fn_res, Qm_eff)")