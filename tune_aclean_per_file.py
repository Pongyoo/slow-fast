"""
tune_aclean_per_file.py
────────────────────────────────────────────────────────────────
Interactive A_clean tuning ทีละไฟล์

วิธีใช้:
1. แก้ SESSIONS_TO_TUNE ด้านล่าง (ใส่ไฟล์ที่อยากปรับ)
2. รัน: python tune_aclean_per_file.py
3. ดูกราฟที่ออกมา + metric ใน terminal
4. ถ้าไม่โอเค → แก้ DROP_FRAC ในไฟล์นี้แล้วรันใหม่
5. พอโอเคแล้ว → copy DROP_FRAC ที่ได้ลงใน FINAL_PARAMS

เกณฑ์ "ผ่าน":
  fill%     : 25-45%
  nondrop_std: < 0.001 µm (ยิ่งใกล้ 0 ยิ่งดี)
  กราฟ zoom : เส้นเขียวสั่นเหมือนปกติ ต่อเนียน ไม่มี spike
"""

import os, numpy as np, pandas as pd
from scipy.signal import find_peaks, butter, filtfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════
#  ปรับตรงนี้ทีละไฟล์
# ══════════════════════════════════════════════════════════════

EXP8 = r"E:\raw_data\exp8(2026.4.29)"
EXP9 = r"E:\raw_data\exp9(2026.4.30)"
OUT_DIR = r"E:\aclean_tune"

# (csv_path, label, DROP_FRAC)
# DROP_FRAC: เริ่มที่ 0.35 ถ้า mask น้อยเกิน → เพิ่ม, มากเกิน → ลด
SESSIONS_TO_TUNE = [
    (f"{EXP8}\\2_fix17.69_exp8.1.csv",      "exp8.1_2V",    0.35),
    (f"{EXP8}\\1.5_fix17.97_exp8.2.csv",    "exp8.2_1.5V",  0.35),
    (f"{EXP8}\\2_fix17.49_exp8.2.csv",      "exp8.2_2V",    0.35),
    (f"{EXP8}\\2.5_fix17.30_exp8.2.csv",    "exp8.2_2.5V",  0.35),
    (f"{EXP8}\\1.5_fix17.8_exp8.3.csv",     "exp8.3_1.5V",  0.35),
    (f"{EXP8}\\3_fix17.29_exp8.3.csv",      "exp8.3_3V",    0.35),
    (f"{EXP8}\\1.5_fix17.70_exp8.3.csv",    "exp8.3_1.5V_te", 0.35),
    (f"{EXP8}\\2_fix17.64_exp8.2.csv",      "exp8.2_2V_te",   0.35),
    (f"{EXP8}\\2.5_fix17.15_exp8.2.csv",    "exp8.2_2.5V_te", 0.35),
    (f"{EXP8}\\3_fix16.95_exp8.2.csv",      "exp8.2_3V_te",   0.35),
    (f"{EXP9}\\1.5_fix18.04_exp9.1.csv",    "exp9.1_1.5V",  0.35),
    (f"{EXP9}\\2.5_fix17.48_exp9.1.csv",    "exp9.1_2.5V",  0.35),
    (f"{EXP9}\\2.5_fix17.45_exp9.2.csv",    "exp9.2_2.5V",  0.35),
    (f"{EXP9}\\1.5_fix17.88_exp9.3.csv",    "exp9.3_1.5V",  0.35),
    (f"{EXP9}\\3_fix17.1_exp9.4.csv",       "exp9.4_3V",    0.35),
    (f"{EXP9}\\2_fix17.83_exp9.5.csv",      "exp9.5_2V",    0.35),
    (f"{EXP9}\\2_fix17.72_exp9.1.csv",      "exp9.1_2V_te",  0.35),
    (f"{EXP9}\\2_fix17.51_exp9.3.csv",      "exp9.3_2V_te",  0.35),
    (f"{EXP9}\\3_fix16.97_exp9.3.csv",      "exp9.3_3V_te",  0.35),
    (f"{EXP9}\\3_fix16.89_exp9.4.csv",      "exp9.4_3V_te",  0.35),
]

# ══════════════════════════════════════════════════════════════
#  FINAL_PARAMS — copy ค่าที่ผ่านมาใส่ตรงนี้
#  format: "label": DROP_FRAC
# ══════════════════════════════════════════════════════════════
FINAL_PARAMS = {
    # "exp8.1_2V": 0.38,
    # "exp8.2_1.5V": 0.33,
    # ... เพิ่มทีละอันพอโอเคแล้ว
}

# ══════════════════════════════════════════════════════════════
#  SIGNAL PARAMS (คงที่)
# ══════════════════════════════════════════════════════════════
FS_RAW    = 100_000
BPF_LO, BPF_HI = 15_000, 25_000
RMS_WIN_MS = 50
DS_FACTOR  = 100
LOCAL_WIN_S = 1.5

def butter_bp(x, fs, lo, hi, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lo/nyq, hi/nyq], btype="bandpass")
    return filtfilt(b, a, x)

def rolling_rms(x, win):
    cs = np.cumsum(np.insert(x.astype(np.float64)**2, 0, 0.0))
    return np.sqrt((cs[win:] - cs[:-win]) / win)

def get_T_hat(A, fs, calib=30):
    n = int(calib * fs)
    seg = A[:n].copy()
    x = np.arange(len(seg), dtype=float)
    seg -= np.polyval(np.polyfit(x, seg, 1), x)
    seg -= seg.mean()
    corr = np.correlate(seg, seg, mode="full")
    corr = corr[len(corr)//2:]; corr /= corr[0]
    peaks, props = find_peaks(corr[int(2*fs):int(15*fs)], prominence=0.05)
    if not len(peaks): return 6.25
    return (peaks[np.argmax(props["prominences"])] + int(2*fs)) / fs

def get_phase_offset(A, fs, T_hat):
    n = int(min(2 * T_hat * fs, 30 * fs))
    valleys, _ = find_peaks(-A[:n], distance=int(0.5*T_hat*fs), prominence=0.01)
    if not len(valleys): return T_hat * 0.5
    v = valleys[np.argmin(A[:n][valleys])]
    return (v / fs) % T_hat

def make_mask(N, fs, T_hat, offset, frac):
    t = np.arange(N) / fs
    phase = (t - offset) % T_hat
    hd = (frac * T_hat) / 2.0
    return (phase < hd) | (phase > T_hat - hd)

def fill_noise(A_meas, mask, fs, local_win_s=1.5):
    N = len(A_meas)
    lw = int(local_win_s * fs)
    A_local = pd.Series(A_meas).rolling(lw, center=True, min_periods=1).mean().to_numpy()
    noise = A_meas - A_local

    in_d = False; segs = []
    for i in range(N):
        if mask[i] and not in_d: start=i; in_d=True
        elif not mask[i] and in_d: segs.append((start,i)); in_d=False
    if in_d: segs.append((start,N))

    A_new = A_meas.copy()
    for s, e in segs:
        nf = e - s
        vl = A_meas[s-1] if s>0 else A_meas[e] if e<N else A_meas[0]
        vr = A_meas[e]   if e<N else A_meas[s-1]
        trend = np.linspace(vl, vr, nf+2)[1:-1]

        se2, ss2 = s, s-nf; att=0
        while ss2>=0 and mask[ss2:se2].any() and att<5:
            se2=ss2; ss2=se2-nf; att+=1
        if ss2<0:
            ss2,se2=e,e+nf
            if se2>N or mask[ss2:se2].any():
                A_new[s:e]=trend; continue

        ns = noise[ss2:se2].copy()
        ss = ns.std(); sr = noise[max(0,s-lw*2):s].std() if s>lw else ss
        if ss>1e-9: ns *= np.clip(sr/ss, 0.5, 2.0)
        A_new[s:e] = trend + ns

        bl = int(0.008*fs)
        if bl>0 and s>bl and e<N-bl:
            r = np.linspace(0,1,bl)
            A_new[s:s+bl]=(1-r)*A_meas[s-1]+r*A_new[s:s+bl]
            r = np.linspace(1,0,bl)
            A_new[e-bl:e]=r*A_new[e-bl:e]+(1-r)*A_meas[e]
    return A_new

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════
os.makedirs(OUT_DIR, exist_ok=True)
summary = []

print(f"\n{'='*65}")
print(f"  {'':2} {'Label':<18} {'DROP_F':>7} {'T_hat':>6} {'fill%':>6} "
      f"{'ndstd':>8}  Status")
print(f"  {'-'*63}")

for csv_path, label, drop_frac in SESSIONS_TO_TUNE:
    if not os.path.exists(csv_path):
        print(f"  ⚠️  ไม่พบ: {label}"); continue
    try:
        df    = pd.read_csv(csv_path)
        t_raw = df["Time"].values.astype(np.float64); t_raw -= t_raw[0]
        disp  = df["Displacement"].values.astype(np.float64); disp -= disp.mean()
        d_f   = butter_bp(disp, FS_RAW, BPF_LO, BPF_HI)
        RW    = int(FS_RAW * RMS_WIN_MS / 1000)
        A_env = rolling_rms(d_f, RW)
        A_meas= A_env[::DS_FACTOR]
        t_ds  = t_raw[RW-1:][::DS_FACTOR]
        fs    = float(FS_RAW / DS_FACTOR)
        N     = len(A_meas)

        T_hat  = get_T_hat(A_meas, fs)
        offset = get_phase_offset(A_meas, fs, T_hat)
        mask   = make_mask(N, fs, T_hat, offset, drop_frac)
        A_new  = fill_noise(A_meas, mask, fs, LOCAL_WIN_S)

        pct    = mask.sum()/N*100
        nd_std = (A_meas - A_new)[~mask].std()
        drift  = (A_meas[0]-A_meas[-1])/A_meas[0]*100

        # เกณฑ์ผ่าน
        ok_pct = 25 < pct < 45
        ok_std = nd_std < 0.001
        status = "✅ ผ่าน" if (ok_pct and ok_std) else \
                 f"⚠️  fill={pct:.0f}%{'(สูง)' if pct>=45 else '(ต่ำ)'}" if not ok_pct else \
                 f"⚠️  nondrop_std={nd_std:.4f}(สูง)"

        summary.append(dict(label=label, drop_frac=drop_frac,
                            T_hat=T_hat, pct=pct, nd_std=nd_std,
                            drift=drift, ok=ok_pct and ok_std))
        print(f"  {'✅' if ok_pct and ok_std else '⚠️'} {label:<18} "
              f"{drop_frac:>7.2f} {T_hat:>6.2f} {pct:>6.1f} "
              f"{nd_std:>8.5f}  {status}")

        # ── PLOT 2 rows ────────────────────────────────────────
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

        # Row 0: full session
        axes[0].plot(t_ds, A_meas, lw=0.4, color="#3498DB", alpha=0.4, label="A_meas")
        axes[0].plot(t_ds, A_new,  lw=1.0, color="#2ECC71", label="A_clean")
        axes[0].fill_between(t_ds, A_meas.min()*0.97, A_meas.max()*1.03,
                             where=mask, color="#E74C3C", alpha=0.12,
                             label=f"mask {pct:.1f}%")
        axes[0].set_ylabel("Amplitude (µm)")
        crit = f"fill={pct:.1f}% {'✅' if ok_pct else '❌'}  "  \
               f"nondrop_std={nd_std:.5f} {'✅' if ok_std else '❌'}"
        axes[0].set_title(
            f"{label}  |  T_hat={T_hat:.2f}s  DROP_FRAC={drop_frac}  drift={drift:.1f}%\n"
            f"{crit}\n"
            f"{'✅ ผ่าน — copy DROP_FRAC ลง FINAL_PARAMS' if (ok_pct and ok_std) else '⚠️ ยังไม่ผ่าน — ปรับ DROP_FRAC แล้วรันใหม่'}")
        axes[0].legend(fontsize=8, ncol=3); axes[0].grid(True, alpha=0.25)

        # Row 1: zoom กลาง session — ดูว่า fill ต่อเนียนไหม
        mid = N//2
        sz  = max(0, mid-int(15*fs)); ez = min(N, mid+int(15*fs))
        axes[1].plot(t_ds[sz:ez], A_meas[sz:ez], lw=0.6, color="#3498DB",
                     alpha=0.6, label="A_meas")
        axes[1].plot(t_ds[sz:ez], A_new[sz:ez],  lw=1.5, color="#2ECC71",
                     label="A_clean (fill)")
        axes[1].fill_between(t_ds[sz:ez],
                             A_meas[sz:ez].min()*0.97, A_meas[sz:ez].max()*1.03,
                             where=mask[sz:ez], color="#E74C3C", alpha=0.15)
        axes[1].set_ylabel("Amplitude (µm)"); axes[1].set_xlabel("Time (s)")
        axes[1].set_title("Zoom กลาง: ดูว่าเส้นเขียวสั่นเหมือนปกติ ต่อเนียน ไม่มี spike")
        axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

        plt.tight_layout()
        safe = label.replace("/","_").replace("\\","_").replace(".","_")
        plt.savefig(os.path.join(OUT_DIR, f"{safe}_frac{int(drop_frac*100)}.png"), dpi=130)
        plt.close()

    except Exception as ex:
        print(f"  ❌ {label}: {ex}")
        import traceback; traceback.print_exc()

# ── สรุปสุดท้าย ──────────────────────────────────────────────
passed = [s for s in summary if s['ok']]
failed = [s for s in summary if not s['ok']]

print(f"\n{'='*65}")
print(f"  ผ่าน {len(passed)}/{len(summary)} ไฟล์")
if passed:
    print(f"\n  FINAL_PARAMS ที่ได้ (copy ลงในโค้ด phase0):")
    print(f"  " + "{")
    for s in passed:
        print(f'      "{s["label"]}": {s["drop_frac"]},')
    print(f"  " + "}")
if failed:
    print(f"\n  ยังต้องปรับ ({len(failed)} ไฟล์):")
    for s in failed:
        hint = "ลด DROP_FRAC" if s['pct']>=45 else "เพิ่ม DROP_FRAC"
        print(f"    {s['label']:<20} fill={s['pct']:.1f}%  → {hint}")
print(f"\n  กราฟทั้งหมด: {OUT_DIR}")
print(f"  ถ้าอยากปรับ DROP_FRAC → แก้ใน SESSIONS_TO_TUNE แล้วรันใหม่")