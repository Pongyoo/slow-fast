"""
preview_aclean_all_sessions.py  —  แก้ปัญหา VALLEY_DIST_S ไม่ adaptive

การแก้หลัก:
  valley_dist = int(0.6 * T_hat * fs)  ← adaptive ตาม T_hat ของแต่ละไฟล์
  ไม่ใช้ fixed 4.0s อีกต่อไป

รัน: python preview_aclean_v2.py
"""

import os, numpy as np, pandas as pd
from scipy.signal import find_peaks, butter, filtfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════
OUT_DIR = r"E:\aclean_preview_v2"

# A_clean v8 params
K_SIGMA      = 0.15    # adaptive threshold factor (คงที่ทุกไฟล์)
VALLEY_DIST_FRAC = 0.9  # valley_dist = FRAC * T_hat (adaptive)
VALLEY_PROM  = 0.15   # min prominence (µm) — อาจปรับตามไฟล์
LOCAL_WIN_S  = 1.5
NORMAL_WIN_S = 12.0

# signal processing
FS_RAW     = 100_000
BPF_LO, BPF_HI = 15_000, 25_000
RMS_WIN_MS = 50
DS_FACTOR  = 100

EXP8 = r"E:\raw_data\exp8(2026.4.29)"
EXP9 = r"E:\raw_data\exp9(2026.4.30)"

SESSIONS = [
    # TRAIN
    (f"{EXP8}\\2_fix17.69_exp8.1.csv",      "exp8.1_2V",    "train"),
    (f"{EXP8}\\1.5_fix17.97_exp8.2.csv",    "exp8.2_1.5V",  "train"),
    (f"{EXP8}\\2_fix17.49_exp8.2.csv",      "exp8.2_2V",    "train"),
    (f"{EXP8}\\2.5_fix17.30_exp8.2.csv",    "exp8.2_2.5V",  "train"),
    (f"{EXP8}\\1.5_fix17.8_exp8.3.csv",     "exp8.3_1.5V",  "train"),
    (f"{EXP8}\\3_fix17.29_exp8.3.csv",      "exp8.3_3V",    "train"),
    (f"{EXP9}\\1.5_fix18.04_exp9.1.csv",    "exp9.1_1.5V",  "train"),
    (f"{EXP9}\\2.5_fix17.48_exp9.1.csv",    "exp9.1_2.5V",  "train"),
    (f"{EXP9}\\2.5_fix17.45_exp9.2.csv",    "exp9.2_2.5V",  "train"),
    (f"{EXP9}\\1.5_fix17.88_exp9.3.csv",    "exp9.3_1.5V",  "train"),
    (f"{EXP9}\\3_fix17.1_exp9.4.csv",       "exp9.4_3V",    "train"),
    (f"{EXP9}\\2_fix17.83_exp9.5.csv",      "exp9.5_2V",    "train"),
    # TEST
    #(f"{EXP8}\\1.5_fix17.70_exp8.3.csv",    "exp8.3_1.5V",  "test"),
    #(f"{EXP8}\\2_fix17.64_exp8.2.csv",      "exp8.2_2V",    "test"),
    #(f"{EXP8}\\2.5_fix17.15_exp8.2.csv",    "exp8.2_2.5V",  "test"),
    #(f"{EXP8}\\3_fix16.95_exp8.2.csv",      "exp8.2_3V",    "test"),
    #(f"{EXP9}\\2_fix17.72_exp9.1.csv",      "exp9.1_2V",    "test"),
    #(f"{EXP9}\\2_fix17.51_exp9.3.csv",      "exp9.3_2V",    "test"),
    #(f"{EXP9}\\3_fix16.97_exp9.3.csv",      "exp9.3_3V",    "test"),
    #(f"{EXP9}\\3_fix16.89_exp9.4.csv",      "exp9.4_3V",    "test"),
]

# ══════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════
def butter_bandpass(x, fs, lo, hi, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lo/nyq, hi/nyq], btype="bandpass")
    return filtfilt(b, a, x)

def rolling_rms(x, win):
    cs = np.cumsum(np.insert(x.astype(np.float64)**2, 0, 0.0))
    return np.sqrt((cs[win:] - cs[:-win]) / win)

def get_T_hat(A, fs, calib_sec=30):
    n = int(calib_sec * fs)
    seg = A[:n].copy()
    x = np.arange(len(seg), dtype=float)
    seg -= np.polyval(np.polyfit(x, seg, 1), x)
    seg -= seg.mean()
    corr = np.correlate(seg, seg, mode="full")
    corr = corr[len(corr)//2:]; corr /= corr[0]
    lag_min, lag_max = int(2*fs), int(15*fs)
    peaks, props = find_peaks(corr[lag_min:lag_max], prominence=0.05)
    if len(peaks) == 0:
        return 6.25
    return (peaks[np.argmax(props["prominences"])] + lag_min) / fs

def compute_A_clean_v8(A_meas, fs, T_hat,
                        K_SIGMA, VALLEY_DIST_FRAC, VALLEY_PROM,
                        LOCAL_WIN_S, NORMAL_WIN_S):
    N = len(A_meas)

    # normal level
    normal_win   = int(NORMAL_WIN_S * fs)
    normal_level = pd.Series(A_meas).rolling(
        normal_win, center=True, min_periods=1).quantile(0.85).to_numpy()

    # valley distance = fraction of T_hat (adaptive!)
    valley_dist = max(int(VALLEY_DIST_FRAC * T_hat * fs), 1)
    valleys, _ = find_peaks(-A_meas, prominence=VALLEY_PROM, distance=valley_dist)

    # adaptive mask per valley
    drop_exp = np.zeros(N, dtype=bool)
    for v in valleys:
        drop_depth = normal_level[v] - A_meas[v]
        if drop_depth <= 0:
            continue  # ไม่ใช่ drop จริง
        threshold = normal_level[v] - K_SIGMA * drop_depth
        left = v
        while left > 0 and A_meas[left] < threshold:
            left -= 1
        right = v
        while right < N-1 and A_meas[right] < threshold:
            right += 1
        drop_exp[left:right+1] = True

    # drop segments
    in_drop = False
    drop_segs = []
    for i in range(N):
        if drop_exp[i] and not in_drop:
            start = i; in_drop = True
        elif not drop_exp[i] and in_drop:
            drop_segs.append((start, i)); in_drop = False
    if in_drop:
        drop_segs.append((start, N))

    # noise extraction
    local_win = int(LOCAL_WIN_S * fs)
    A_local   = pd.Series(A_meas).rolling(
        local_win, center=True, min_periods=1).mean().to_numpy()
    noise = A_meas - A_local

    A_new = A_meas.copy()
    for s, e in drop_segs:
        n_fill  = e - s
        v_left  = A_meas[s-1] if s > 0 else A_meas[e]
        v_right = A_meas[e]   if e < N else A_meas[s-1]
        trend_fill = np.linspace(v_left, v_right, n_fill+2)[1:-1]

        # หา noise source จาก non-drop ก่อนหน้า
        src_end, src_start = s, s - n_fill
        att = 0
        while src_start >= 0 and drop_exp[src_start:src_end].any() and att < 5:
            src_end = src_start; src_start = src_end - n_fill; att += 1
        if src_start < 0:
            src_start, src_end = e, e + n_fill
            if src_end > N or drop_exp[src_start:src_end].any():
                A_new[s:e] = trend_fill; continue

        noise_src = noise[src_start:src_end].copy()
        std_src = noise_src.std()
        std_ref = noise[max(0,s-local_win*2):s].std() if s > local_win else std_src
        if std_src > 1e-9:
            noise_src *= np.clip(std_ref/std_src, 0.5, 2.0)
        A_new[s:e] = trend_fill + noise_src

        # blend ที่ขอบ
        blend = int(0.008 * fs)
        if blend > 0 and s > blend and e < N - blend:
            ramp = np.linspace(0, 1, blend)
            A_new[s:s+blend] = (1-ramp)*A_meas[s-1] + ramp*A_new[s:s+blend]
            ramp = np.linspace(1, 0, blend)
            A_new[e-blend:e] = ramp*A_new[e-blend:e] + (1-ramp)*A_meas[e]

    return A_new, drop_exp, valleys, normal_level

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════
os.makedirs(OUT_DIR, exist_ok=True)
summary = []

for csv_path, label, split in SESSIONS:
    if not os.path.exists(csv_path):
        print(f"⚠️  ไม่พบ: {csv_path}"); continue

    print(f"\n── {label} [{split}] ──")
    try:
        df = pd.read_csv(csv_path)
        t_raw   = df["Time"].values.astype(np.float64)
        t_raw  -= t_raw[0]
        disp    = df["Displacement"].values.astype(np.float64)
        disp   -= disp.mean()

        d_f     = butter_bandpass(disp, FS_RAW, BPF_LO, BPF_HI)
        RMS_W   = int(FS_RAW * RMS_WIN_MS / 1000)
        A_env   = rolling_rms(d_f, RMS_W)
        t_env   = t_raw[RMS_W-1:]
        A_meas  = A_env[::DS_FACTOR]
        t_ds    = t_env[::DS_FACTOR]
        fs_ds   = float(FS_RAW / DS_FACTOR)

        # T_hat per-file
        T_hat = get_T_hat(A_meas, fs_ds)
        vd_s  = VALLEY_DIST_FRAC * T_hat  # valley dist ที่ใช้จริง (s)

        A_clean, drop_exp, valleys, normal_level = compute_A_clean_v8(
            A_meas, fs_ds, T_hat,
            K_SIGMA, VALLEY_DIST_FRAC, VALLEY_PROM,
            LOCAL_WIN_S, NORMAL_WIN_S)

        pct_drop  = drop_exp.sum() / len(A_meas) * 100
        drift     = (A_meas[0] - A_meas[-1]) / A_meas[0] * 100
        res_std   = (A_meas - A_clean)[~drop_exp].std()

        ok = "✅" if pct_drop < 45 and res_std < 1e-4 else "⚠️"
        summary.append(dict(label=label, split=split, ok=ok,
                            T_hat=T_hat, vd_s=vd_s, valleys=len(valleys),
                            drop_pct=pct_drop, drift=drift, res_std=res_std))
        print(f"  {ok} T_hat={T_hat:.2f}s  vdist={vd_s:.2f}s  "
              f"valleys={len(valleys)}  drop={pct_drop:.0f}%  "
              f"drift={drift:.1f}%  nondrop_std={res_std:.5f}")

        # ── PLOT ──────────────────────────────────────────────
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

        axes[0].plot(t_ds, A_meas, lw=0.4, color="#3498DB", alpha=0.45, label="A_meas")
        axes[0].plot(t_ds, normal_level, lw=0.8, color="#F39C12", ls="--",
                     alpha=0.6, label="normal P85")
        axes[0].plot(t_ds, A_clean, lw=1.2, color="#2ECC71", label="A_clean v8")
        axes[0].fill_between(t_ds, A_meas.min()*0.97, A_meas.max()*1.03,
                             where=drop_exp, color="#E74C3C", alpha=0.12,
                             label=f"drop {pct_drop:.0f}%")
        axes[0].plot(t_ds[valleys], A_meas[valleys], 'rv', ms=5, label="valleys")
        axes[0].set_ylabel("Amplitude (µm)")
        axes[0].set_title(
            f"{ok} {label} [{split}]  |  T_hat={T_hat:.2f}s  "
            f"vdist={vd_s:.2f}s  drop={pct_drop:.0f}%  "
            f"valleys={len(valleys)}  drift={drift:.1f}%")
        axes[0].legend(fontsize=8, ncol=5); axes[0].grid(True, alpha=0.25)

        # Zoom กลาง session
        mid = len(t_ds)//2
        sz  = max(0, mid - int(20*fs_ds))
        ez  = min(len(t_ds), mid + int(20*fs_ds))
        axes[1].plot(t_ds[sz:ez], A_meas[sz:ez], lw=0.5, color="#3498DB",
                     alpha=0.6, label="A_meas")
        axes[1].plot(t_ds[sz:ez], A_clean[sz:ez], lw=1.5, color="#2ECC71",
                     label="A_clean v8")
        axes[1].fill_between(t_ds[sz:ez],
                             A_meas[sz:ez].min()*0.97, A_meas[sz:ez].max()*1.03,
                             where=drop_exp[sz:ez], color="#E74C3C", alpha=0.15)
        iv = valleys[(valleys>=sz)&(valleys<ez)]
        if len(iv): axes[1].plot(t_ds[iv], A_meas[iv], 'rv', ms=6)
        axes[1].set_ylabel("Amplitude (µm)")
        axes[1].set_title("Zoom: ดูว่า fill ต่อเนียน, mask ครอบ valley ครบ")
        axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

        res = A_meas - A_clean
        axes[2].axhline(0, color="k", lw=0.6, ls="--")
        axes[2].plot(t_ds, res, lw=0.4, color="#2ECC71", alpha=0.7,
                     label=f"residual  nondrop_std={res_std:.5f} µm")
        axes[2].fill_between(t_ds, res.min()*1.1, res.max()*1.1,
                             where=drop_exp, color="#E74C3C", alpha=0.10)
        axes[2].set_ylabel("A_meas − A_clean (µm)")
        axes[2].set_xlabel("Time (s)")
        axes[2].set_title("Residual non-drop ควร ≈ 0")
        axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25)

        plt.tight_layout()
        safe = label.replace("/","_").replace("\\","_")
        plt.savefig(os.path.join(OUT_DIR, f"preview_{safe}_{split}.png"), dpi=130)
        plt.close()

    except Exception as ex:
        print(f"  ❌ {ex}")
        import traceback; traceback.print_exc()

# ── Summary ──────────────────────────────────────────────────
print(f"\n{'='*72}")
print(f"  {'':2} {'Label':<16} {'Split':<6} {'T_hat':>6} {'vdist':>6} "
      f"{'Val':>4} {'Drop%':>6} {'Drift%':>7} {'NonDropStd':>11}")
print(f"  {'-'*70}")
for s in summary:
    print(f"  {s['ok']} {s['label']:<16} {s['split']:<6} {s['T_hat']:>6.2f} "
          f"{s['vd_s']:>6.2f} {s['valleys']:>4} {s['drop_pct']:>6.1f} "
          f"{s['drift']:>7.1f} {s['res_std']:>11.6f}")
print(f"\n✅ Previews → {OUT_DIR}")
print("ดูที่ vdist: ถ้าไฟล์ไหน valleys น้อยเกิน → เพิ่ม VALLEY_PROM ลง")
print("             ถ้า drop% > 50% → ลด K_SIGMA ลง (0.4)")