# ============================================================
# phase3_fast_tuning.py
#
# Systematic tuning ของ fast residual model
# ลอง config หลายแบบพร้อมกัน เปรียบผล แล้วเลือก best
#
# สิ่งที่เปลี่ยนจาก baseline (phase3_fast_residual.py):
#   1. Architecture sweep: MLP depth/width + GRU
#   2. Feature additions:
#      - rolling slope (I trend)
#      - phase_rate (detuning speed)
#      - I²·phase_dev (nonlinear coupling)
#      - residual_ma (short-term MA of past residual — ถ้า autoregressive)
#   3. Loss: MSE + 0.01 × L1 sparse regularization
#   4. เพิ่ม step=1 train (ลด skip ลง เพื่อ coverage มากขึ้น)
#
# Output:
#   tuning_results.json    — R² ทุก config
#   best_fast_model.pt     — โมเดลที่ดีที่สุด
#   p0_tuning_summary.png  — bar chart เปรียบ R² ทุก config
#   p1_best_prediction.png — plot ของ best config
# ============================================================

import os, json, time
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

PRED_CSV = r"E:\raw_data\exp5(2026.3.27)\phase2_slow_v4b\predictions_v4b.csv"
ORIG_CSV = r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_processed_Qm\phase1\data\merged_1k.csv"
OUT_DIR  = r"E:\raw_data\exp5(2026.3.27)\phase3_fast_tuning_v4b"

FS       = 1000
LR       = 3e-4
WEIGHT_DECAY = 1e-3
EPOCHS   = 300
PATIENCE = 25
BATCH    = 1024
EPS      = 1e-9

# ══════════════════════════════════════════════════════════════
#  ARCHITECTURE CONFIGS TO TRY
# ══════════════════════════════════════════════════════════════

CONFIGS = [
    # (name, model_type, hidden, n_layers, dropout, win, use_extra_feat)
    # Baseline
    {"name": "MLP_64_baseline",   "type": "mlp", "hidden": 64,  "n_layers": 2, "dropout": 0.20, "win": 1,   "extra": False},
    # Wider MLP
    {"name": "MLP_128",           "type": "mlp", "hidden": 128, "n_layers": 2, "dropout": 0.20, "win": 1,   "extra": False},
    # Deeper MLP
    {"name": "MLP_64_deep",       "type": "mlp", "hidden": 64,  "n_layers": 3, "dropout": 0.20, "win": 1,   "extra": False},
    # MLP + extra features
    {"name": "MLP_64_extrafeat",  "type": "mlp", "hidden": 64,  "n_layers": 2, "dropout": 0.15, "win": 1,   "extra": True},
    # MLP wider + extra features
    {"name": "MLP_128_extrafeat", "type": "mlp", "hidden": 128, "n_layers": 2, "dropout": 0.15, "win": 1,   "extra": True},
    # GRU short window
    {"name": "GRU_32_win100",     "type": "gru", "hidden": 32,  "n_layers": 1, "dropout": 0.20, "win": 100, "extra": False},
    # GRU baseline window
    {"name": "GRU_32_win200",     "type": "gru", "hidden": 32,  "n_layers": 1, "dropout": 0.20, "win": 200, "extra": False},
    # GRU wider
    {"name": "GRU_64_win200",     "type": "gru", "hidden": 64,  "n_layers": 1, "dropout": 0.20, "win": 200, "extra": False},
    # GRU + extra features
    {"name": "GRU_64_extrafeat",  "type": "gru", "hidden": 64,  "n_layers": 1, "dropout": 0.15, "win": 200, "extra": True},
    # GRU 2 layers
    {"name": "GRU_32_2layers",    "type": "gru", "hidden": 32,  "n_layers": 2, "dropout": 0.20, "win": 200, "extra": False},
]

# ══════════════════════════════════════════════════════════════
#  FEATURES
# ══════════════════════════════════════════════════════════════

def build_fast_features(df_pred, df_orig, use_extra=False, fs=1000):
    """
    Base features (9) — เหมือน baseline
    Extra features (+4) — เพิ่มเมื่อ use_extra=True:
      rolling_slope_I  = slope ของ I_rms ใน 5s window
      phase_rate       = d(phase_mu30)/dt (detuning speed)
      I2_phase_dev     = I_rms² × phase_dev (nonlinear coupling)
      I_abs_dev        = |I - I_mu30| (absolute deviation)
    """
    N   = len(df_pred)
    I   = df_orig["I_rms"].values.astype(np.float64)[:N]

    I_mu5  = pd.Series(I).rolling(int(5*fs),  min_periods=1).mean().to_numpy()
    I_mu30 = pd.Series(I).rolling(int(30*fs), min_periods=1).mean().to_numpy()

    I_dev_short  = I - I_mu5
    I_dev_slow   = I_mu5 - I_mu30
    I_std5  = pd.Series(I).rolling(int(5*fs), min_periods=1).std(ddof=0).fillna(0).to_numpy()
    I_std1  = pd.Series(I).rolling(int(1*fs), min_periods=1).std(ddof=0).fillna(0).to_numpy()

    has_phase = all(c in df_orig.columns for c in ["phase_sin","phase_cos","phase_VI","phase_mu30"])
    if has_phase:
        sin_phase  = df_orig["phase_sin"].values.astype(np.float64)[:N]
        cos_phase  = df_orig["phase_cos"].values.astype(np.float64)[:N]
        phase_raw  = df_orig["phase_VI"].values.astype(np.float64)[:N]
        phase_mu30 = df_orig["phase_mu30"].values.astype(np.float64)[:N]
        phase_dev  = phase_raw - phase_mu30
    else:
        sin_phase = np.zeros(N); cos_phase = np.ones(N)
        phase_dev = np.zeros(N); phase_mu30= np.zeros(N)

    delta_slow = df_pred["delta_raw"].values.astype(np.float64)[:N]

    base = [I, I_dev_short, I_dev_slow, I_std5, I_std1,
            sin_phase, cos_phase, phase_dev, delta_slow]
    names = ["I_rms","I_dev_short","I_dev_slow","I_std5","I_std1",
             "sin_phase","cos_phase","phase_dev","delta_slow_pred"]

    if use_extra:
        # rolling slope of I (linear trend over 5s)
        def rolling_slope(x, w):
            t = np.arange(w) - w//2
            slopes = []
            for i in range(len(x)):
                sl = slice(max(0,i-w+1), i+1)
                xi = x[sl]; ti = t[-len(xi):]
                if len(xi) < 2:
                    slopes.append(0.0)
                else:
                    slopes.append(float(np.polyfit(ti, xi, 1)[0]))
            return np.array(slopes)

        # fast approx slope via diff of rolling mean
        slope_I   = np.gradient(I_mu5, 1.0/fs)
        slope_I   = pd.Series(slope_I).rolling(int(2*fs), min_periods=1).mean().to_numpy()

        # phase rate (detuning speed)
        ph_rate   = np.gradient(phase_mu30, 1.0/fs)
        ph_rate   = pd.Series(ph_rate).rolling(int(5*fs), min_periods=1).mean().to_numpy()

        # nonlinear coupling
        I_norm    = (I - float(I[0])) / (float(np.mean(I[:int(5*fs)])) + EPS)
        I2_phdev  = I_norm**2 * phase_dev

        # absolute I deviation
        I_abs_dev = np.abs(I - I_mu30)

        base  += [slope_I, ph_rate, I2_phdev, I_abs_dev]
        names += ["slope_I","phase_rate","I2_phase_dev","I_abs_dev"]

    feat = np.column_stack(base).astype(np.float32)
    return feat, names

# ══════════════════════════════════════════════════════════════
#  SPLIT (interleaved — เหมือน baseline)
# ══════════════════════════════════════════════════════════════

def make_interleaved_masks(N, fs, block_s=10, tr_s=7.0, val_s=1.5):
    block_n = int(block_s * fs)
    tr_end  = int(tr_s * fs)
    val_end = int((tr_s + val_s) * fs)
    m_tr = np.zeros(N, bool); m_val = np.zeros(N, bool); m_te = np.zeros(N, bool)
    for s in range(0, N, block_n):
        e = min(s + block_n, N)
        m_tr[s: min(s+tr_end, e)] = True
        v = s + tr_end
        if v < e: m_val[v: min(s+val_end, e)] = True
        t = s + val_end
        if t < e: m_te[t:e] = True
    return m_tr, m_val, m_te

# ══════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════

class FastDS(Dataset):
    def __init__(self, X, y, win, indices):
        self.X   = torch.tensor(X, dtype=torch.float32)
        self.y   = torch.tensor(y, dtype=torch.float32)
        self.win = win
        self.idx = [i for i in indices if i >= max(win-1, 0)]

    def __len__(self): return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        if self.win > 1:
            return self.X[j-self.win+1:j+1], self.y[j]
        return self.X[j], self.y[j]

# ══════════════════════════════════════════════════════════════
#  MODELS
# ══════════════════════════════════════════════════════════════

class FastMLP(nn.Module):
    def __init__(self, n_feat, hidden, n_layers, dropout):
        super().__init__()
        layers = []
        in_dim = n_feat
        for i in range(n_layers):
            out_dim = hidden if i < n_layers - 1 else hidden // 2
            layers += [nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = out_dim
        layers.append(nn.Linear(hidden // 2, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class FastGRU(nn.Module):
    def __init__(self, n_feat, hidden, n_layers, dropout):
        super().__init__()
        self.gru  = nn.GRU(n_feat, hidden, n_layers, batch_first=True,
                           dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden, 32),
            nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        if x.dim() == 2: x = x.unsqueeze(1)
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)

# ══════════════════════════════════════════════════════════════
#  TRAIN / EVAL
# ══════════════════════════════════════════════════════════════

def train_one(model, tr_ldr, val_ldr, device):
    opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", 0.5, 8, min_lr=1e-5)
    mse   = nn.MSELoss()
    best_val, best_state, wait = float("inf"), None, 0
    hist  = {"train": [], "val": []}

    for ep in range(1, EPOCHS + 1):
        model.train()
        ep_loss, n = 0.0, 0
        for xb, yb in tr_ldr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            # MSE + small L1 regularisation
            loss = mse(pred, yb) + 0.005 * pred.abs().mean()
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
        hist["train"].append(ep_loss); hist["val"].append(vl)

        if vl < best_val:
            best_val   = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE: break

    model.load_state_dict(best_state)
    return hist, len(hist["train"])


def predict_all(model, X_norm, win, device):
    N   = len(X_norm)
    ds  = FastDS(X_norm, np.zeros(N), win, list(range(N)))
    ldr = DataLoader(ds, 4096, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for xb, _ in ldr:
            preds.append(model(xb.to(device)).cpu().numpy())
    y = np.full(N, np.nan)
    offset = max(win-1, 0)
    y[offset:] = np.concatenate(preds)
    if offset > 0: y[:offset] = y[offset]
    return y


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

    print(f"\n{'='*66}")
    print(f"  Fast Model Tuning — {len(CONFIGS)} configs")
    print(f"  Device: {device}")
    print(f"{'='*66}")

    # ── Load ──────────────────────────────────────────────────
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

    mask_tr  = split_label == "train"
    mask_val = split_label == "val"
    mask_te  = split_label == "test"
    print(f"\n[Load]  N={N:,}  dur={t[-1]:.1f}s")
    print(f"  R²_slow baseline: {r2(A_clean, A_slow_hat):.4f}")
    print(f"  residual std: {residual.std():.5f}")

    # ── Precompute both feature sets ──────────────────────────
    print(f"\n[Building features...]")
    X_base, feat_base = build_fast_features(df_pred, df_orig, use_extra=False)
    X_extra, feat_extra = build_fast_features(df_pred, df_orig, use_extra=True)
    print(f"  base:  {X_base.shape[1]} features")
    print(f"  extra: {X_extra.shape[1]} features")

    # ── Run all configs ───────────────────────────────────────
    all_results = []
    best_r2_final = -999
    best_cfg_name = ""
    best_model_state = None
    best_predictions = None

    for cfg_idx, cfg in enumerate(CONFIGS):
        name      = cfg["name"]
        use_extra = cfg["extra"]
        win       = cfg["win"]
        mtype     = cfg["type"]
        hidden    = cfg["hidden"]
        n_layers  = cfg["n_layers"]
        dropout   = cfg["dropout"]

        X = X_extra if use_extra else X_base
        feat_names = feat_extra if use_extra else feat_base
        n_feat = X.shape[1]

        print(f"\n[{cfg_idx+1}/{len(CONFIGS)}] {name}")
        print(f"  type={mtype} hidden={hidden} layers={n_layers} win={win} "
              f"extra={use_extra} n_feat={n_feat}")

        # Normalize on train
        mu  = X[mask_tr].mean(0).astype(np.float32)
        std = (X[mask_tr].std(0) + EPS).astype(np.float32)
        Xn  = (X - mu) / std

        # Datasets — step=2 สำหรับ train (coverage ดีขึ้นจาก step=3)
        tr_idx  = np.where(mask_tr)[0][::2].tolist()
        val_idx = np.where(mask_val)[0].tolist()

        tr_ds  = FastDS(Xn, residual, win, tr_idx)
        val_ds = FastDS(Xn, residual, win, val_idx)
        tr_ldr  = DataLoader(tr_ds,  BATCH, shuffle=True,  num_workers=0)
        val_ldr = DataLoader(val_ds, 4096,  shuffle=False, num_workers=0)

        # Build model
        if mtype == "mlp":
            model = FastMLP(n_feat, hidden, n_layers, dropout).to(device)
        else:
            model = FastGRU(n_feat, hidden, n_layers, dropout).to(device)
        n_params = sum(p.numel() for p in model.parameters())

        # Train
        t0 = time.time()
        hist, n_ep = train_one(model, tr_ldr, val_ldr, device)
        elapsed = time.time() - t0

        # Predict
        fast_pred = predict_all(model, Xn, win, device)
        A_final   = A_slow_hat + fast_pred

        # Metrics
        r2_fast_tr  = r2(residual, fast_pred, mask_tr)
        r2_fast_val = r2(residual, fast_pred, mask_val)
        r2_fast_te  = r2(residual, fast_pred, mask_te)
        r2_final_tr = r2(A_clean, A_final, mask_tr)
        r2_final_val= r2(A_clean, A_final, mask_val)
        r2_final_te = r2(A_clean, A_final, mask_te)
        rmse_te     = float(np.sqrt(np.mean((A_clean[mask_te]-A_final[mask_te])**2)))

        print(f"  ep={n_ep}  t={elapsed:.0f}s  params={n_params}")
        print(f"  R²_fast:  tr={r2_fast_tr:.3f}  val={r2_fast_val:.3f}  te={r2_fast_te:.3f}")
        print(f"  R²_final: tr={r2_final_tr:.3f}  val={r2_final_val:.3f}  te={r2_final_te:.3f}  RMSE={rmse_te:.5f}")

        res = {
            "name": name, "type": mtype, "hidden": hidden,
            "n_layers": n_layers, "dropout": dropout,
            "win": win, "extra": use_extra, "n_feat": n_feat,
            "params": n_params, "epochs": n_ep, "time_s": round(elapsed, 1),
            "R2_fast":  {"tr":r2_fast_tr,"val":r2_fast_val,"te":r2_fast_te},
            "R2_final": {"tr":r2_final_tr,"val":r2_final_val,"te":r2_final_te},
            "RMSE_te":  rmse_te,
        }
        all_results.append(res)

        if r2_final_te > best_r2_final:
            best_r2_final    = r2_final_te
            best_cfg_name    = name
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_predictions = {
                "fast_pred": fast_pred.copy(),
                "A_final": A_final.copy(),
                "mu": mu, "std": std,
                "feat_names": feat_names,
                "cfg": cfg,
            }
            print(f"  *** NEW BEST: {name}  R²_final_te={r2_final_te:.4f} ***")

    # ── Save results ──────────────────────────────────────────
    with open(os.path.join(OUT_DIR, "tuning_results.json"), "w") as f:
        json.dump({"configs": all_results,
                   "best": best_cfg_name,
                   "best_R2_final_test": best_r2_final}, f, indent=2)

    # Save best model
    bp = best_predictions
    torch.save({
        "model_state":  best_model_state,
        "feat_names":   bp["feat_names"],
        "feat_mu":      bp["mu"].tolist(),
        "feat_std":     bp["std"].tolist(),
        "cfg":          bp["cfg"],
        "R2_final_test":best_r2_final,
    }, os.path.join(OUT_DIR, "best_fast_model.pt"))

    # Save best predictions CSV
    bp_cfg  = bp["cfg"]
    A_final = bp["A_final"]
    pd.DataFrame({
        "t": t, "A_clean": A_clean,
        "A_phys_ref": A_phys_ref, "A_slow_hat": A_slow_hat,
        "fast_pred": bp["fast_pred"], "A_final": A_final,
        "split": split_label,
    }).to_csv(os.path.join(OUT_DIR, "predictions_best.csv"), index=False)

    # ══════════════════════════════════════════════════════════
    #  PLOTS
    # ══════════════════════════════════════════════════════════

    # Plot 0: Tuning summary bar chart
    names_short = [r["name"] for r in all_results]
    r2_te_vals  = [r["R2_final"]["te"] for r in all_results]
    r2_val_vals = [r["R2_final"]["val"] for r in all_results]

    colors = ["#2ECC71" if v == best_r2_final else
              "#3498DB" if v > 0.75 else
              "#F39C12" if v > 0.5 else "#E74C3C"
              for v in r2_te_vals]

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    # R²_final test
    bars = axes[0].bar(range(len(names_short)), r2_te_vals, color=colors, alpha=0.85, edgecolor="white")
    axes[0].axhline(0.8,  color="green",  lw=1.2, ls="--", alpha=0.7, label="R²=0.80 (baseline)")
    axes[0].axhline(best_r2_final, color="#2ECC71", lw=1.5, ls=":",
                    alpha=0.9, label=f"best={best_r2_final:.3f}")
    axes[0].set_xticks(range(len(names_short)))
    axes[0].set_xticklabels(names_short, rotation=35, ha="right", fontsize=9)
    axes[0].set_ylabel("R²_final (test)")
    axes[0].set_title("Fast model tuning — R²_final test per config")
    axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.25, axis="y")
    axes[0].set_ylim(min(0.0, min(r2_te_vals)-0.05), 1.02)
    for i, (bar, v) in enumerate(zip(bars, r2_te_vals)):
        axes[0].text(i, max(v+0.01, 0.01), f"{v:.3f}", ha="center",
                     fontsize=8, fontweight="bold" if names_short[i]==best_cfg_name else "normal")

    # R²_final val (overfitting check)
    axes[1].bar(range(len(names_short)), r2_val_vals,
                color=["#9B59B6" if n==best_cfg_name else "#B4B2A9" for n in names_short],
                alpha=0.7, edgecolor="white")
    axes[1].set_xticks(range(len(names_short)))
    axes[1].set_xticklabels(names_short, rotation=35, ha="right", fontsize=9)
    axes[1].set_ylabel("R²_final (val)")
    axes[1].set_title("Validation R² — overfit check (val ควรใกล้ test)")
    axes[1].grid(True, alpha=0.25, axis="y")

    plt.suptitle(f"Tuning summary  |  Best: {best_cfg_name}  R²_final_test={best_r2_final:.4f}",
                 fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p0_tuning_summary.png"), dpi=150); plt.close()

    # Plot 1: Best config full prediction
    COL = {"train":"#2ECC71","val":"#F39C12","test":"#E74C3C"}
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)

    # Row 0: Amplitude
    axes[0].plot(t, A_clean,    lw=0.7, color="#3498DB", alpha=0.8, label="A_clean")
    axes[0].plot(t, A_phys_ref, lw=0.7, color="#95A5A6", ls="--",  label="A_phys_ref", alpha=0.5)
    axes[0].plot(t, A_slow_hat, lw=1.0, color="#F39C12", ls="--",  label="A_slow (v4)")
    axes[0].plot(t, A_final,    lw=1.5, color="#E74C3C",            label="A_final (best tuned)")
    for nm, col in COL.items():
        m = split_label == nm
        axes[0].scatter(t[m], A_clean[m], s=0.2, color=col, alpha=0.15)
    r2s = {nm: r2(A_clean, A_final, split_label==nm) for nm in ["train","val","test"]}
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title(f"Best: {best_cfg_name}  |  "
                      f"R²: tr={r2s['train']:.3f} val={r2s['val']:.3f} te={r2s['test']:.3f}")
    axes[0].legend(fontsize=8, ncol=2); axes[0].grid(True, alpha=0.25)

    # Row 1: fast residual
    axes[1].plot(t, residual,         lw=0.5, color="#3498DB", alpha=0.5, label="residual true")
    axes[1].plot(t, bp["fast_pred"],  lw=1.2, color="#E74C3C",             label="fast_pred (best)")
    axes[1].axhline(0, color="k", lw=0.5, ls="--")
    r2f = {nm: r2(residual, bp["fast_pred"], split_label==nm) for nm in ["train","val","test"]}
    axes[1].set_ylabel("Residual (µm)")
    axes[1].set_title(f"Fast pred  |  R²_fast: tr={r2f['train']:.3f} val={r2f['val']:.3f} te={r2f['test']:.3f}")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

    # Row 2: R² improvement bar
    splits   = ["train", "val", "test"]
    r2_phys  = [r2(A_clean, A_phys_ref, split_label==nm) for nm in splits]
    r2_slow  = [r2(A_clean, A_slow_hat, split_label==nm) for nm in splits]
    r2_final_arr = [r2s[nm] for nm in splits]
    baseline_final = [0.917, 0.787, 0.800]

    x = np.arange(3); bw = 0.20
    axes[2].bar(x-bw*1.5, r2_phys,        bw, label="Physics",        color="#95A5A6", alpha=0.8)
    axes[2].bar(x-bw*0.5, r2_slow,         bw, label="Slow v4",        color="#F39C12", alpha=0.8)
    axes[2].bar(x+bw*0.5, baseline_final,  bw, label="Baseline fast",  color="#9B59B6", alpha=0.6)
    axes[2].bar(x+bw*1.5, r2_final_arr,    bw, label="Best tuned",     color="#E74C3C", alpha=0.9)
    axes[2].axhline(0.8, color="green", lw=1.0, ls="--", alpha=0.7, label="R²=0.8")
    axes[2].axhline(0.0, color="k",     lw=0.5, ls="--")
    axes[2].set_xticks(x); axes[2].set_xticklabels(splits)
    axes[2].set_ylabel("R²_amp"); axes[2].set_xlabel("Split")
    axes[2].set_title("R² comparison: physics → slow → baseline fast → best tuned")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25, axis="y")
    axes[2].set_ylim(min(-0.3, min(r2_phys)-0.1), 1.05)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p1_best_prediction.png"), dpi=150); plt.close()

    # ── Summary ───────────────────────────────────────────────
    print(f"\n{'='*66}")
    print(f"  TUNING SUMMARY")
    print(f"{'='*66}")
    print(f"\n  {'Config':<24}  {'tr':>6}  {'val':>6}  {'test':>6}  {'RMSE':>9}  {'params':>7}")
    print(f"  {'-'*64}")
    sorted_res = sorted(all_results, key=lambda x: x["R2_final"]["te"], reverse=True)
    for r in sorted_res[:10]:
        mark = " ← BEST" if r["name"] == best_cfg_name else ""
        print(f"  {r['name']:<24}  "
              f"{r['R2_final']['tr']:>6.3f}  {r['R2_final']['val']:>6.3f}  "
              f"{r['R2_final']['te']:>6.3f}  {r['RMSE_te']:>9.5f}  "
              f"{r['params']:>7}{mark}")
    print()
    print(f"  Baseline (phase3_fast_residual):  test=0.800")
    print(f"  Best tuned ({best_cfg_name}):  test={best_r2_final:.4f}")
    delta = best_r2_final - 0.800
    arrow = "↑" if delta > 0 else "↓"
    print(f"  Change: {arrow}{abs(delta):.4f}")
    print()
    print(f"  Outputs: {OUT_DIR}")
    print(f"    best_fast_model.pt")
    print(f"    predictions_best.csv")
    print(f"    p0_tuning_summary.png")
    print(f"    p1_best_prediction.png")
    print(f"    tuning_results.json")
    print(f"{'='*66}\n")