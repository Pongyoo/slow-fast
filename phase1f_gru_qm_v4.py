# ============================================================
# phase1f_gru_qm_v4.py
#
# GRU slow branch — Adaptive Qm via Amplitude Reconstruction
#
# KEY CHANGE from v3:
#   ❌ v3: supervised Qm_target (from inversion) → model collapse
#   ✅ v4: amplitude reconstruction loss (no Qm_target needed)
#          GRU finds Qm_eff that minimizes log(A_slow_hat) vs log(A_clean)
#
# Physics insight (DeAngelis 2016 + Discussion note):
#   - Qm is NOT constant — drifts with thermal state (slow, smooth)
#   - effective Qm ≠ measured Qm, but must be bounded + smooth
#   - C (scale factor) varies per session/voltage → estimated per-session
#
# Pipeline:
#   features → GRU → h(t) → q_ratio → Qm_eff(t)
#   C_hat (per-session) × I_rms × G_res(Qm_eff) → A_slow_hat
#   Loss = MSE(log(A_slow_hat), log(A_clean)) + λ·smooth(q)
#
# Output (for fast residual branch):
#   residual_target = A_clean - A_slow_hat
#   saved as merged_1k_v4.csv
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

# ══════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════

EXP5_ROOT = r"E:\raw_data\exp5(2026.3.27)"
EXP1_ROOT = r"E:\raw_data\exp1(2025.10.28)"
OUT_DIR   = r"E:\raw_data\exp5(2026.3.27)\phase1f_gru_qm_v4"

def _p(root, folder):
    return os.path.join(root, folder, "phase1", "data", "merged_1k.csv")

SESSION_CSVS = {
    "exp5_1.5V": (_p(EXP5_ROOT, "1.5_fix18.0_processed_Qm"),  "train"),
    "exp5_2.5V": (_p(EXP5_ROOT, "2.5_fix17.3_processed_Qm"),  "train"),
    "exp5_3.0V": (_p(EXP5_ROOT, "3_fix17.0_processed_Qm"),    "train"),
    "exp5_3.5V": (_p(EXP5_ROOT, "3.5_fix16.7_processed_Qm"),  "train"),
    "exp5_1.0V": (_p(EXP5_ROOT, "1_fix18.2_processed_Qm"),    "val"),
    "exp5_2.0V": (_p(EXP5_ROOT, "2_fix17.7_processed_Qm"),    "val"),
    "exp1_1.5V": (_p(EXP1_ROOT, "1.5nl-fix18_processed_Qm"),    "test"),
    "exp1_2.5V": (_p(EXP1_ROOT, "2.5nl-fix17.37_processed_Qm"), "test"),
    "exp1_3.0V": (_p(EXP1_ROOT, "3nl-fix17.37_processed_Qm"),   "test"),
}

QM_REF = {"exp5": 40.974, "exp1": 34.634}

# Features: correlation-validated, V_rms removed
FEAT_COLS = [
    "I_rms",        # |r| 0.26–0.98
    "I_mu30",       # |r| 0.10–0.99
    "cum_I2_norm",  # |r| 0.51–1.00  ← top
    "cum_I_norm",   # |r| 0.58–1.00  ← top
    "pzt_delta",    # |r| 0.50–0.99
    "pzt_vs_room",  # |r| 0.35–1.00
    "tool_delta",   # |r| 0.28–0.99
    "dT_pzt_tool",  # |r| 0.44–0.99
]
N_FEAT = len(FEAT_COLS)

# Qm_eff bounds: from data q_ratio ≈ 0.94–1.11 across sessions
# keep loose [0.7, 1.3] so model isn't constrained early in training
Q_SCALE = 0.30   # q = 1.0 + Q_SCALE * tanh(head) → [0.70, 1.30]

# C estimation: use first BASELINE_S seconds (before significant drift)
BASELINE_S = 5.0
FS = 1000

# Hyperparams
WIN_SIZE     = 2000   # 2s window — longer for slow drift context
STEP_TRAIN   = 50     # stride (larger = faster training)
HIDDEN_SIZE  = 64
NUM_LAYERS   = 2
DROPOUT      = 0.20
LR           = 3e-4
WEIGHT_DECAY = 1e-3
EPOCHS       = 300
PATIENCE     = 25
BATCH_SIZE   = 256

# Loss weights
LAMBDA_AMP    = 1.0   # amplitude reconstruction (main)
LAMBDA_SMOOTH = 0.10  # smoothness of q_ratio (no hard tau)

EPS = 1e-9

# ══════════════════════════════════════════════════════════════════
#  PHYSICS MODEL
# ══════════════════════════════════════════════════════════════════

def resonance_gain(f_drive, fn_res, Qm):
    """G_res = 1 / sqrt((r - 1/r)^2 * Qm^2 + 1)"""
    r   = f_drive / (fn_res + EPS)
    den = torch.sqrt((r - 1.0 / r) ** 2 * Qm ** 2 + 1.0)
    return 1.0 / (den + EPS)


def resonance_gain_np(f_drive, fn_res, Qm):
    r   = f_drive / (fn_res + EPS)
    den = np.sqrt((r - 1.0 / r) ** 2 * Qm ** 2 + 1.0)
    return 1.0 / (den + EPS)


def estimate_C_hat(A_clean, I_rms, f_drive, fn_res, Qm_ref, baseline_s=5.0):
    """
    Per-session C estimate using baseline period.
    C_hat = median(A_clean / (I_rms * G_res(Qm_ref)))
    At baseline Qm_eff ≈ Qm_ref so G_res ≈ G_ref.
    """
    n = int(baseline_s * FS)
    G_ref = resonance_gain_np(f_drive, fn_res, Qm_ref)  # scalar
    ratio = A_clean[:n] / (I_rms[:n] * G_ref + EPS)
    # use median to be robust to early transients
    return float(np.median(ratio))


# ══════════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════════

class SessionDataset(Dataset):
    """
    Sliding window dataset for one session.
    Returns (X_window, A_clean_at_t, I_rms_at_t, f_drive_at_t, fn_res, C_hat, Qm_ref_t)
    """
    def __init__(self, X_norm, A_clean, I_rms, f_drive, fn_res, C_hat, Qm_ref,
                 win, step=1):
        self.X       = torch.tensor(X_norm,  dtype=torch.float32)
        self.A_clean = torch.tensor(A_clean, dtype=torch.float32)
        self.I_rms   = torch.tensor(I_rms,   dtype=torch.float32)
        # scalar physics params
        self.fn_res  = float(fn_res)
        self.C_hat   = float(C_hat)
        self.Qm_ref  = float(Qm_ref)
        # f_drive per timestep (some sessions vary slightly)
        self.f_drive = torch.tensor(f_drive, dtype=torch.float32)

        self.win     = win
        self.indices = list(range(win - 1, len(A_clean), step))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        t = self.indices[i]
        x_win    = self.X[t - self.win + 1: t + 1]   # (win, n_feat)
        a_clean  = self.A_clean[t]
        i_rms    = self.I_rms[t]
        f_d      = self.f_drive[t]
        return x_win, a_clean, i_rms, f_d, self.fn_res, self.C_hat, self.Qm_ref


def collate_fn(batch):
    x_wins   = torch.stack([b[0] for b in batch])
    a_cleans = torch.stack([b[1] for b in batch])
    i_rmss   = torch.stack([b[2] for b in batch])
    f_drives = torch.stack([b[3] for b in batch])
    fn_ress  = torch.tensor([b[4] for b in batch], dtype=torch.float32)
    c_hats   = torch.tensor([b[5] for b in batch], dtype=torch.float32)
    qm_refs  = torch.tensor([b[6] for b in batch], dtype=torch.float32)
    return x_wins, a_cleans, i_rmss, f_drives, fn_ress, c_hats, qm_refs


# ══════════════════════════════════════════════════════════════════
#  MODEL
# ══════════════════════════════════════════════════════════════════

class QmGRU(nn.Module):
    """
    GRU → q_ratio = 1.0 + Q_SCALE * tanh(head)
    Qm_eff = Qm_ref * q_ratio  (in training loop, not inside model)
    """
    def __init__(self, n_feat, hidden, n_layers, dropout):
        super().__init__()
        self.gru = nn.GRU(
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
        )
        # init near-zero → q starts at 1.0
        nn.init.uniform_(self.head[-1].weight, -0.01, 0.01)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        out, _ = self.gru(x)
        raw    = self.head(out[:, -1, :]).squeeze(-1)
        return 1.0 + Q_SCALE * torch.tanh(raw)   # q_ratio ∈ [0.70, 1.30]


# ══════════════════════════════════════════════════════════════════
#  FEATURE BUILDING
# ══════════════════════════════════════════════════════════════════

def build_features(df):
    EPS_F = 1e-9
    cols  = set(df.columns)
    feat  = {}
    I_rms = df["I_rms"].values.astype(np.float64)
    feat["I_rms"] = I_rms

    feat["I_mu30"] = (df["I_mu30"].values if "I_mu30" in cols else
                      pd.Series(I_rms).rolling(30_000, min_periods=1).mean().to_numpy())

    if "cum_I2_norm" in cols:
        feat["cum_I2_norm"] = df["cum_I2_norm"].values
    else:
        c = np.cumsum(I_rms ** 2) / FS
        feat["cum_I2_norm"] = c / (c[-1] + EPS_F)

    if "cum_I_norm" in cols:
        feat["cum_I_norm"] = df["cum_I_norm"].values
    else:
        c = np.cumsum(I_rms) / FS
        feat["cum_I_norm"] = c / (c[-1] + EPS_F)

    PZT  = df["PZT"].values.astype(np.float64)
    Tool = df["Tool_temp"].values.astype(np.float64)

    feat["pzt_delta"]  = (df["pzt_delta"].values  if "pzt_delta"  in cols else PZT - PZT[0])
    feat["pzt_vs_room"] = (df["pzt_vs_room"].values if "pzt_vs_room" in cols else
                           PZT - float(np.nanmean(df["Room_temp"].values[:5000]))
                           if "Room_temp" in cols else PZT - PZT[0])
    feat["tool_delta"] = (df["tool_delta"].values  if "tool_delta" in cols else Tool - Tool[0])
    feat["dT_pzt_tool"] = (df["dT_pzt_tool"].values if "dT_pzt_tool" in cols else PZT - Tool)

    return np.column_stack([feat[c] for c in FEAT_COLS]).astype(np.float32)


def load_session(label, csv_path, split):
    df      = pd.read_csv(csv_path)
    X       = build_features(df)
    exp_key = "exp1" if label.startswith("exp1") else "exp5"
    Qm_ref  = QM_REF[exp_key]

    # load physics params
    meta_path = csv_path.replace("merged_1k.csv", "meta.json")
    fn_res, f_drive_scalar = float(df["f_drive"].iloc[0]), float(df["f_drive"].iloc[0])
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            m = json.load(f)
        fn_res = float(m.get("fn_res_hz", f_drive_scalar))

    A_clean = df["A_clean"].values.astype(np.float64)
    I_rms   = df["I_rms"].values.astype(np.float64)
    f_drive = df["f_drive"].values.astype(np.float64)

    # per-session C estimate (no ML needed, pure physics)
    C_hat = estimate_C_hat(A_clean, I_rms, f_drive_scalar, fn_res, Qm_ref, BASELINE_S)

    meta = {
        "label": label, "split": split,
        "Qm_ref": Qm_ref, "fn_res": fn_res, "C_hat": C_hat,
        "t": df["t"].values,
        "A_clean": A_clean,
        "I_rms": I_rms,
        "f_drive": f_drive,
        "Qm_slow": df["Qm_slow"].values,
    }

    # sanity check
    G_ref   = resonance_gain_np(f_drive_scalar, fn_res, Qm_ref)
    A_check = C_hat * I_rms[:int(BASELINE_S * FS)] * G_ref
    err_pct = float(np.abs(A_check.mean() - A_clean[:int(BASELINE_S * FS)].mean()) /
                    (A_clean[:int(BASELINE_S * FS)].mean() + EPS) * 100)
    print(f"  [{split.upper():<5}] {label:<16}  n={len(df):>6,}  "
          f"Qm_ref={Qm_ref:.1f}  fn_res={fn_res:.0f}  "
          f"C_hat={C_hat:.4f}  baseline_err={err_pct:.1f}%")
    return X, meta


# ══════════════════════════════════════════════════════════════════
#  TRAINING
# ══════════════════════════════════════════════════════════════════

def physics_A_hat(q_ratio, i_rms, f_drive, fn_res, c_hat, qm_ref):
    """Compute A_slow_hat from predicted q_ratio (all tensors)."""
    Qm_eff = qm_ref * q_ratio                         # (B,)
    r      = f_drive / (fn_res + EPS)                 # (B,)
    G_eff  = 1.0 / (torch.sqrt((r - 1.0/r)**2 * Qm_eff**2 + 1.0) + EPS)
    return c_hat * i_rms * G_eff                      # (B,)


def train(model, train_ldr, val_ldr, device):
    opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="min", factor=0.5, patience=10,
                min_lr=5e-6, verbose=False)

    best_val, best_state, wait = float("inf"), None, 0
    history = {"train_amp": [], "train_sm": [], "val_amp": [], "lr": []}

    for ep in range(1, EPOCHS + 1):
        model.train()
        ep_amp, ep_sm, n = 0.0, 0.0, 0

        for xb, a_c, i_r, f_d, fn_r, c_h, qm_r in train_ldr:
            xb  = xb.to(device)
            a_c = a_c.to(device)
            i_r = i_r.to(device)
            f_d = f_d.to(device)
            fn_r = fn_r.to(device)
            c_h  = c_h.to(device)
            qm_r = qm_r.to(device)

            opt.zero_grad()
            q_pred  = model(xb)                                      # (B,)
            a_hat   = physics_A_hat(q_pred, i_r, f_d, fn_r, c_h, qm_r)

            # amplitude reconstruction in log space (scale-invariant)
            log_a_hat   = torch.log(torch.clamp(a_hat, min=1e-6))
            log_a_clean = torch.log(torch.clamp(a_c,  min=1e-6))
            loss_amp = torch.mean((log_a_hat - log_a_clean) ** 2)

            # smoothness: penalize fast changes in q_ratio within batch
            loss_sm = (torch.mean((q_pred[1:] - q_pred[:-1]) ** 2)
                       if len(q_pred) > 1 else torch.tensor(0.0, device=device))

            loss = LAMBDA_AMP * loss_amp + LAMBDA_SMOOTH * loss_sm
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_amp += loss_amp.item() * len(xb)
            ep_sm  += loss_sm.item()  * len(xb)
            n      += len(xb)

        ep_amp /= n
        ep_sm  /= n

        # val
        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for xb, a_c, i_r, f_d, fn_r, c_h, qm_r in val_ldr:
                xb   = xb.to(device)
                a_c  = a_c.to(device)
                i_r  = i_r.to(device)
                f_d  = f_d.to(device)
                fn_r = fn_r.to(device)
                c_h  = c_h.to(device)
                qm_r = qm_r.to(device)
                q_p  = model(xb)
                a_h  = physics_A_hat(q_p, i_r, f_d, fn_r, c_h, qm_r)
                vl  += torch.mean((torch.log(torch.clamp(a_h, 1e-6)) -
                                   torch.log(torch.clamp(a_c, 1e-6))) ** 2).item() * len(xb)
                vn  += len(xb)
        vl = vl / vn if vn > 0 else float("inf")

        sched.step(vl)
        cur_lr = opt.param_groups[0]["lr"]
        history["train_amp"].append(ep_amp)
        history["train_sm"].append(ep_sm)
        history["val_amp"].append(vl)
        history["lr"].append(cur_lr)

        if vl < best_val:
            best_val   = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"    Early stop  ep={ep}  best_val_amp={best_val:.6f}")
                break

        if ep % 20 == 0:
            print(f"    ep={ep:>4}  amp={ep_amp:.5f}  sm={ep_sm:.5f}  "
                  f"val={vl:.5f}  lr={cur_lr:.2e}")

    model.load_state_dict(best_state)
    return history


# ══════════════════════════════════════════════════════════════════
#  EVALUATION
# ══════════════════════════════════════════════════════════════════

def r2(yt, yp):
    return float(1.0 - np.sum((yt - yp)**2) /
                 (np.sum((yt - yt.mean())**2) + EPS))


def evaluate_session(model, X_norm, meta, device):
    """Full-length prediction (stride=1) + warmup linear fill."""
    A_clean = meta["A_clean"].astype(np.float32)
    I_rms   = meta["I_rms"].astype(np.float32)
    f_drive = meta["f_drive"].astype(np.float32)
    fn_res  = float(meta["fn_res"])
    C_hat   = float(meta["C_hat"])
    Qm_ref  = float(meta["Qm_ref"])

    ds  = SessionDataset(X_norm, A_clean, I_rms, f_drive,
                         fn_res, C_hat, Qm_ref, WIN_SIZE, step=1)
    ldr = DataLoader(ds, batch_size=1024, shuffle=False,
                     collate_fn=collate_fn)

    q_preds, a_hats = [], []
    model.eval()
    with torch.no_grad():
        for xb, a_c, i_r, f_d, fn_r, c_h, qm_r in ldr:
            xb   = xb.to(device)
            i_r  = i_r.to(device)
            f_d  = f_d.to(device)
            fn_r = fn_r.to(device)
            c_h  = c_h.to(device)
            qm_r = qm_r.to(device)
            q_p  = model(xb)
            a_h  = physics_A_hat(q_p, i_r, f_d, fn_r, c_h, qm_r)
            q_preds.append(q_p.cpu().numpy())
            a_hats.append(a_h.cpu().numpy())

    N = len(A_clean)
    q_pred_full = np.full(N, np.nan, dtype=np.float32)
    a_hat_full  = np.full(N, np.nan, dtype=np.float32)

    q_arr = np.concatenate(q_preds)
    a_arr = np.concatenate(a_hats)
    q_pred_full[WIN_SIZE - 1:] = q_arr
    a_hat_full[WIN_SIZE - 1:]  = a_arr

    # warmup: linear ramp
    q_pred_full[:WIN_SIZE - 1] = np.linspace(1.0, float(q_arr[0]), WIN_SIZE - 1)
    a_hat_full[:WIN_SIZE - 1]  = np.linspace(
        float(A_clean[0]), float(a_arr[0]), WIN_SIZE - 1)

    valid = ~np.isnan(a_hat_full)
    rmse_amp = float(np.sqrt(np.mean((A_clean[valid] - a_hat_full[valid])**2)))
    r2_amp   = r2(A_clean[valid], a_hat_full[valid])

    q_ref  = np.clip(meta["Qm_slow"] / Qm_ref, 0.7, 1.3)
    rmse_q = float(np.sqrt(np.mean((q_ref[valid] - q_pred_full[valid])**2)))
    r2_q   = r2(q_ref[valid], q_pred_full[valid])

    return q_pred_full, a_hat_full, rmse_amp, r2_amp, rmse_q, r2_q


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nDevice : {device}")
    print(f"Features ({N_FEAT}): {FEAT_COLS}")
    print(f"WIN={WIN_SIZE}  STEP={STEP_TRAIN}  GRU {HIDDEN_SIZE}×{NUM_LAYERS}")
    print(f"Loss: {LAMBDA_AMP}×log_amp_MSE + {LAMBDA_SMOOTH}×smooth")
    print(f"q_ratio = 1.0 + {Q_SCALE}×tanh  → [{1-Q_SCALE:.2f},{1+Q_SCALE:.2f}]\n")

    # ── Load ─────────────────────────────────────────────────────
    print("[LOAD]")
    sessions = {}
    for label, (csv_path, split) in SESSION_CSVS.items():
        X, meta = load_session(label, csv_path, split)
        sessions[label] = {"X": X, "meta": meta, "split": split}

    # ── Normalize on train only ───────────────────────────────────
    X_tr = np.concatenate([s["X"] for s in sessions.values()
                            if s["split"] == "train"])
    mu  = X_tr.mean(0).astype(np.float32)
    std = (X_tr.std(0) + EPS).astype(np.float32)

    print("\n[NORM]")
    for i, fc in enumerate(FEAT_COLS):
        print(f"  {fc:<20}  mu={mu[i]:>10.4f}  std={std[i]:>10.5f}")

    np.save(os.path.join(OUT_DIR, "feat_mu.npy"),  mu)
    np.save(os.path.join(OUT_DIR, "feat_std.npy"), std)

    for s in sessions.values():
        s["X_norm"] = (s["X"] - mu) / std

    # ── DataLoaders ───────────────────────────────────────────────
    train_ds = ConcatDataset([
        SessionDataset(
            s["X_norm"],
            s["meta"]["A_clean"].astype(np.float32),
            s["meta"]["I_rms"].astype(np.float32),
            s["meta"]["f_drive"].astype(np.float32),
            s["meta"]["fn_res"],
            s["meta"]["C_hat"],
            s["meta"]["Qm_ref"],
            WIN_SIZE, STEP_TRAIN,
        )
        for s in sessions.values() if s["split"] == "train"
    ])
    train_ldr = DataLoader(train_ds, batch_size=BATCH_SIZE,
                           shuffle=True, num_workers=0,
                           collate_fn=collate_fn)

    val_ds = ConcatDataset([
        SessionDataset(
            s["X_norm"],
            s["meta"]["A_clean"].astype(np.float32),
            s["meta"]["I_rms"].astype(np.float32),
            s["meta"]["f_drive"].astype(np.float32),
            s["meta"]["fn_res"],
            s["meta"]["C_hat"],
            s["meta"]["Qm_ref"],
            WIN_SIZE, step=10,
        )
        for s in sessions.values() if s["split"] == "val"
    ])
    val_ldr = DataLoader(val_ds, batch_size=1024, shuffle=False,
                         num_workers=0, collate_fn=collate_fn)

    print(f"\n[DATA]  train_windows={len(train_ds):,}  val_windows={len(val_ds):,}")

    # ── Model ─────────────────────────────────────────────────────
    model = QmGRU(N_FEAT, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(device)
    print(f"\n[MODEL]  params={sum(p.numel() for p in model.parameters()):,}")

    # ── Train ─────────────────────────────────────────────────────
    print("\n[TRAIN]")
    history = train(model, train_ldr, val_ldr, device)

    torch.save({
        "model_state": model.state_dict(),
        "feat_cols":   FEAT_COLS,
        "hidden_size": HIDDEN_SIZE,
        "num_layers":  NUM_LAYERS,
        "dropout":     DROPOUT,
        "win_size":    WIN_SIZE,
        "feat_mu":     mu.tolist(),
        "feat_std":    std.tolist(),
        "Q_SCALE":     Q_SCALE,
        "QM_REF":      QM_REF,
    }, os.path.join(OUT_DIR, "gru_qm_v4.pt"))

    # ── Evaluate ──────────────────────────────────────────────────
    print("\n[EVAL]")
    print(f"  {'Label':<16} {'Split':<6} {'R2_amp':>8} {'RMSE_amp':>10} "
          f"{'R2_q':>8} {'RMSE_q':>8}")
    print(f"  {'-'*58}")

    results = {}
    for label, s in sessions.items():
        q_p, a_h, rmse_amp, r2_amp, rmse_q, r2_q = evaluate_session(
            model, s["X_norm"], s["meta"], device)
        s["q_pred"]  = q_p
        s["A_hat"]   = a_h
        results[label] = {"r2_amp": r2_amp, "rmse_amp": rmse_amp,
                          "r2_q":   r2_q,   "rmse_q":   rmse_q}
        tag = "  ← val" if s["split"]=="val" else \
              "  ← test" if s["split"]=="test" else ""
        print(f"  {label:<16} {s['split']:<6} {r2_amp:>8.4f} {rmse_amp:>10.6f} "
              f"{r2_q:>8.4f} {rmse_q:>8.6f}{tag}")

    # ── Plots ─────────────────────────────────────────────────────

    # 1. Training curve
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(history["train_amp"], lw=1.2, color="#61AFEF", label="train amp")
    axes[0].plot(history["val_amp"],   lw=1.2, color="#E06C75", label="val amp")
    axes[0].set_ylabel("log-MSE (amplitude)"); axes[0].legend()
    axes[0].set_title("GRU-Qm v4 — Amplitude Reconstruction Loss")
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(history["train_sm"], lw=1.0, color="#C678DD", label="smoothness")
    axes[1].set_ylabel("Smooth loss"); axes[1].legend(); axes[1].grid(True, alpha=0.25)
    axes[2].semilogy(history["lr"], lw=1.0, color="#98C379")
    axes[2].set_ylabel("LR"); axes[2].set_xlabel("Epoch")
    axes[2].grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_training_curve.png"), dpi=140)
    plt.close()

    # 2. Per-session
    for label, s in sessions.items():
        meta    = s["meta"]
        t       = meta["t"]
        A_clean = meta["A_clean"]
        A_hat   = s["A_hat"]
        q_pred  = s["q_pred"]
        Qm_ref  = meta["Qm_ref"]
        q_true  = np.clip(meta["Qm_slow"] / Qm_ref, 0.7, 1.3)
        res_amp = results[label]

        fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)

        # amplitude
        axes[0].plot(t, A_clean, lw=0.8, color="#61AFEF", alpha=0.6, label="A_clean")
        axes[0].plot(t, A_hat,   lw=1.2, color="#E06C75", ls="--",
                     label=f"A_slow_hat  R²={res_amp['r2_amp']:.4f}")
        axes[0].axvline(WIN_SIZE/FS, color="gray", lw=0.8, ls=":", alpha=0.5)
        axes[0].set_ylabel("Amplitude (µm)")
        axes[0].set_title(f"{label} [{s['split']}]  "
                          f"RMSE={res_amp['rmse_amp']:.5f}  C_hat={meta['C_hat']:.4f}")
        axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.25)

        # q_ratio
        axes[1].plot(t, q_true, lw=1.0, color="#61AFEF", alpha=0.7,
                     label="q_true (Qm_slow/Qm_ref)")
        axes[1].plot(t, q_pred, lw=1.2, color="#E06C75", ls="--",
                     label=f"q_pred  R²={res_amp['r2_q']:.4f}")
        axes[1].axhline(1.0, color="gray", lw=0.6, ls="--")
        axes[1].set_ylabel("q_ratio = Qm_eff / Qm_ref")
        axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

        # residual
        residual = A_clean - A_hat
        axes[2].plot(t, residual, lw=0.7, color="#C678DD",
                     label=f"residual  std={residual.std():.5f}")
        axes[2].axhline(0, color="k", lw=0.5, ls="--")
        axes[2].set_ylabel("A_clean − A_slow_hat")
        axes[2].set_xlabel("Time (s)")
        axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25)

        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR,
                    f"p1_{label.replace('.','_')}.png"), dpi=140)
        plt.close()

    # 3. R² summary bar chart
    lbls   = list(results.keys())
    r2_amp = [results[l]["r2_amp"] for l in lbls]
    r2_q   = [results[l]["r2_q"]   for l in lbls]
    spls   = [sessions[l]["split"]  for l in lbls]
    cmap   = {"train": "#61AFEF", "val": "#E5C07B", "test": "#E06C75"}

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    for ax, vals, title in zip(axes,
                                [r2_amp, r2_q],
                                ["R² (Amplitude)", "R² (q_ratio)"]):
        bars = ax.bar(lbls, vals,
                      color=[cmap[sp] for sp in spls], edgecolor="white")
        ax.axhline(0,   color="k",     lw=0.8)
        ax.axhline(0.7, color="green", lw=1.0, ls="--", alpha=0.6)
        ax.set_ylabel(title); ax.set_ylim(-3, 1.05)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(True, alpha=0.2, axis="y")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    max(v, 0) + 0.05, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=8)
    axes[0].set_title("GRU-Qm v4 — R² summary")
    axes[0].legend(handles=[
        Patch(color=c, label=sp) for sp, c in cmap.items()], fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p2_r2_summary.png"), dpi=140)
    plt.close()

    # ── Save → fast residual branch input ─────────────────────────
    print("\n[SAVE → fast residual branch]")
    for label, s in sessions.items():
        df = pd.read_csv(SESSION_CSVS[label][0])
        df["q_pred"]          = s["q_pred"].astype(np.float32)
        df["Qm_pred_abs"]     = (s["meta"]["Qm_ref"] * s["q_pred"]).astype(np.float32)
        df["A_slow_hat"]      = s["A_hat"].astype(np.float32)
        df["residual_target"] = (s["meta"]["A_clean"] -
                                  s["A_hat"]).astype(np.float32)
        out = SESSION_CSVS[label][0].replace("merged_1k.csv", "merged_1k_v4.csv")
        df.to_csv(out, index=False)
        print(f"  {label:<16}  →  merged_1k_v4.csv  "
              f"(residual_std={df['residual_target'].std():.5f})")

    print(f"\n[DONE]  {OUT_DIR}")
    print("  gru_qm_v4.pt         — model weights")
    print("  p0_training_curve    — amp loss + smooth + LR")
    print("  p1_*.png             — amplitude overlay + q_ratio + residual")
    print("  p2_r2_summary        — R² (amplitude + q_ratio)")
    print("  merged_1k_v4.csv     — adds q_pred, A_slow_hat, residual_target")
    print("\n[Next — if R2_amp > 0.5 on train]")
    print("  → freeze slow branch → build fast residual model")
    print("\n[Next — if R2_amp still poor]")
    print("  → check baseline_err in LOAD output (should be < 5%)")
    print("  → if baseline_err high: physics model scaling issue")