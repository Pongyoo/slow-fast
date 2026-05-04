"""
preview_aclean_v3_phase_mask.py
────────────────────────────────────────────────────────────────
แก้ปัญหา "มาตรฐานไม่เหมือนกันข้ามไฟล์"

วิธีใหม่: Phase-based mask
  - ไม่ต้อง tune threshold ต่อไฟล์
  - ใช้ T_hat (period) กำหนด mask โดยตรง
  - ทุกไฟล์ mask DROP_FRAC × T_hat วินาที ต่อ 1 period
  - → mask% เหมือนกันทุกไฟล์อัตโนมัติ

แนวคิด:
  1. หา T_hat และ phase offset ของ drop (จาก autocorr)
  2. mask ช่วงที่อยู่ใน phase ของ drop (เช่น 30% ของแต่ละ period)
  3. fill ด้วย linear trend (ไม่ต้อง copy noise)
     เพราะ mask เป็นมาตรฐาน → fast model เรียน drop pattern ได้เอง

รัน: python preview_aclean_v3_phase_mask.py
"""

import os, numpy as np, pandas as pd
from scipy.signal import find_peaks, butter, filtfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════
#  CONFIG — parameter เดียวกันทุกไฟล์
# ══════════════════════════════════════════════════════════════
OUT_DIR = r"E:\aclean_preview_v3"

# Phase mask params (คงที่ทุกไฟล์ — นี่คือสิ่งที่ต้องการ)
DROP_FRAC    = 0.35   # mask กี่ % ของแต่ละ period (เช่น 0.35 = 35%)
                      # ปรับตัวเดียวนี้ตัวเดียว → ทุกไฟล์เปลี่ยนเท่ากัน

# signal processing (เหมือน phase0)
FS_RAW     = 100_000
BPF_LO, BPF_HI = 15_000, 25_000
RMS_WIN_MS = 50
DS_FACTOR  = 100   # → 1 kHz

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

def get_T_hat_and_offset(A, fs, calib_sec=30):
    """หา T_hat และ phase offset ของ drop (จุดต่ำสุดแรก)"""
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
        T_hat = 6.25
    else:
        T_hat = (peaks[np.argmax(props["prominences"])] + lag_min) / fs

    # หา phase offset: valley แรกใน 2 periods แรก
    search_n = int(min(2 * T_hat * fs, n))
    valleys, _ = find_peaks(-A[:search_n],
                            distance=int(0.5*T_hat*fs),
                            prominence=0.01)
    if len(valleys) > 0:
        # เลือก valley ที่ลึกที่สุด
        v_idx = valleys[np.argmin(A[:search_n][valleys])]
        # phase offset = ตำแหน่งของจุดต่ำสุดใน period แรก
        phase_offset = (v_idx / fs) % T_hat
    else:
        phase_offset = T_hat * 0.5  # default กลาง period

    return T_hat, phase_offset

def make_phase_mask(N, fs, T_hat, phase_offset, drop_frac):
    """
    สร้าง mask ตาม phase ของ drop
    ทุก period → mask ช่วง drop_frac × T_hat รอบๆ จุดต่ำสุด (phase_offset)

    เช่น drop_frac=0.35, T_hat=6s:
      → mask 2.1s ต่อ period (35% ของ period)
      → เหมือนกันทุกไฟล์ถ้าใช้ drop_frac เดียวกัน
    """
    t = np.arange(N) / fs
    # phase ของแต่ละ sample ใน period [0, T_hat)
    phase = (t - phase_offset) % T_hat

    # drop อยู่ตรงกลางของช่วง phase (รอบ phase=0)
    half_drop = (drop_frac * T_hat) / 2.0

    # mask: phase < half_drop หรือ phase > T_hat - half_drop
    mask = (phase < half_drop) | (phase > T_hat - half_drop)
    return mask

def fill_drop_linear(A_meas, drop_mask):
    """
    Fill drop region ด้วย linear interpolation จาก anchor ซ้าย-ขวา
    ไม่ copy noise เพราะ mask เป็นมาตรฐานแล้ว
    Fast model จะเรียน residual (drop pattern) เอง
    """
    N = len(A_meas)
    A_new = A_meas.copy()

    # หา segments
    in_drop = False
    drop_segs = []
    for i in range(N):
        if drop_mask[i] and not in_drop:
            start = i; in_drop = True
        elif not drop_mask[i] and in_drop:
            drop_segs.append((start, i)); in_drop = False
    if in_drop:
        drop_segs.append((start, N))

    for s, e in drop_segs:
        v_left  = A_meas[s-1] if s > 0 else A_meas[e] if e < N else A_meas[s]
        v_right = A_meas[e]   if e < N else A_meas[s-1]
        n_fill  = e - s
        A_new[s:e] = np.linspace(v_left, v_right, n_fill + 2)[1:-1]

    return A_new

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
        df    = pd.read_csv(csv_path)
        t_raw = df["Time"].values.astype(np.float64) - df["Time"].values[0]
        disp  = df["Displacement"].values.astype(np.float64)
        disp -= disp.mean()

        d_f   = butter_bandpass(disp, FS_RAW, BPF_LO, BPF_HI)
        RMS_W = int(FS_RAW * RMS_WIN_MS / 1000)
        A_env = rolling_rms(d_f, RMS_W)
        t_env = t_raw[RMS_W-1:]
        A_meas = A_env[::DS_FACTOR]
        t_ds   = t_env[::DS_FACTOR]
        fs_ds  = float(FS_RAW / DS_FACTOR)
        N      = len(A_meas)

        # T_hat + phase offset per file
        T_hat, phase_offset = get_T_hat_and_offset(A_meas, fs_ds)

        # Phase-based mask (มาตรฐานเดียวกันทุกไฟล์ด้วย DROP_FRAC)
        drop_mask = make_phase_mask(N, fs_ds, T_hat, phase_offset, DROP_FRAC)
        actual_pct = drop_mask.sum() / N * 100

        # Fill
        A_clean = fill_drop_linear(A_meas, drop_mask)

        # MA เป็น reference
        win    = int(T_hat * fs_ds)
        A_ma   = pd.Series(A_meas).rolling(win, center=True, min_periods=1).mean().to_numpy()

        drift  = (A_meas[0] - A_meas[-1]) / A_meas[0] * 100
        res_std = (A_meas - A_clean)[~drop_mask].std()

        ok = "✅" if 25 < actual_pct < 50 and res_std < 1e-4 else "⚠️"
        summary.append(dict(label=label, split=split, ok=ok,
                            T_hat=T_hat, phase_off=phase_offset,
                            drop_pct=actual_pct, drift=drift, res_std=res_std))
        print(f"  {ok} T_hat={T_hat:.2f}s  offset={phase_offset:.2f}s  "
              f"drop={actual_pct:.1f}%  drift={drift:.1f}%  nondrop_std={res_std:.5f}")

        # ── PLOT ──────────────────────────────────────────────
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

        axes[0].plot(t_ds, A_meas, lw=0.4, color="#3498DB", alpha=0.45, label="A_meas")
        axes[0].plot(t_ds, A_ma,   lw=1.0, color="#E74C3C", alpha=0.6,  label="MA (ref)")
        axes[0].plot(t_ds, A_clean,lw=1.2, color="#2ECC71", label=f"A_clean v3 (phase-mask)")
        axes[0].fill_between(t_ds, A_meas.min()*0.97, A_meas.max()*1.03,
                             where=drop_mask, color="#E74C3C", alpha=0.15,
                             label=f"drop mask {actual_pct:.1f}% (={DROP_FRAC*100:.0f}% of period)")
        axes[0].set_ylabel("Amplitude (µm)")
        axes[0].set_title(
            f"{ok} {label} [{split}]  |  T_hat={T_hat:.2f}s  "
            f"offset={phase_offset:.2f}s  drop={actual_pct:.1f}%  drift={drift:.1f}%\n"
            f"DROP_FRAC={DROP_FRAC} คงที่ทุกไฟล์ → drop% เท่ากันทุกไฟล์อัตโนมัติ")
        axes[0].legend(fontsize=8, ncol=4); axes[0].grid(True, alpha=0.25)

        # Zoom กลาง
        mid = N//2
        sz  = max(0, mid - int(20*fs_ds))
        ez  = min(N, mid + int(20*fs_ds))
        axes[1].plot(t_ds[sz:ez], A_meas[sz:ez],  lw=0.5, color="#3498DB", alpha=0.6, label="A_meas")
        axes[1].plot(t_ds[sz:ez], A_ma[sz:ez],    lw=1.0, color="#E74C3C", alpha=0.7, label="MA")
        axes[1].plot(t_ds[sz:ez], A_clean[sz:ez], lw=1.5, color="#2ECC71", label="v3 phase-mask")
        axes[1].fill_between(t_ds[sz:ez],
                             A_meas[sz:ez].min()*0.97, A_meas[sz:ez].max()*1.03,
                             where=drop_mask[sz:ez], color="#E74C3C", alpha=0.15)
        axes[1].set_ylabel("Amplitude (µm)")
        axes[1].set_title("Zoom: mask ตรงกับ drop จริงไหม? "
                          "ถ้าไม่ตรง → ปรับ DROP_FRAC หรือตรวจ phase_offset")
        axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

        res = A_meas - A_clean
        axes[2].axhline(0, color="k", lw=0.6, ls="--")
        axes[2].plot(t_ds, res, lw=0.4, color="#2ECC71", alpha=0.7,
                     label=f"residual  nondrop_std={res_std:.5f} µm")
        axes[2].fill_between(t_ds, res.min()*1.1, res.max()*1.1,
                             where=drop_mask, color="#E74C3C", alpha=0.10)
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
print(f"  DROP_FRAC = {DROP_FRAC}  → ทุกไฟล์ควร drop% ≈ {DROP_FRAC*100:.0f}%")
print(f"  {'':2} {'Label':<16} {'Split':<6} {'T_hat':>6} {'Offset':>7} "
      f"{'Drop%':>6} {'Drift%':>7} {'NonDropStd':>11}")
print(f"  {'-'*68}")
for s in summary:
    print(f"  {s['ok']} {s['label']:<16} {s['split']:<6} "
          f"{s['T_hat']:>6.2f} {s['phase_off']:>7.2f} "
          f"{s['drop_pct']:>6.1f} {s['drift']:>7.1f} "
          f"{s['res_std']:>11.6f}")

drop_pcts = [s['drop_pct'] for s in summary]
print(f"\n  Drop% across files: mean={np.mean(drop_pcts):.1f}  "
      f"std={np.std(drop_pcts):.1f}  "
      f"min={np.min(drop_pcts):.1f}  max={np.max(drop_pcts):.1f}")
print(f"  ถ้า std < 2.0 → มาตรฐานดีมาก ✅")
print(f"\n✅ Previews → {OUT_DIR}")