"""
check_aclean_v7_valleymask.py

แก้ปัญหา: drop mask ตัดไม่ครอบขาลงและขาขึ้น

วิธีใหม่:
  1. หา local minimum (valley) ของ A_meas
     → นั่นคือ "จุดต่ำสุด" ของแต่ละ drop
  2. จาก valley แต่ละจุด expand ออกซ้าย-ขวา
     จนกว่า A_meas จะกลับขึ้นมาถึงระดับ "ปกติ" 
     (กำหนดจาก local high percentile)
  3. ช่วงที่ mask = drop region ที่สมบูรณ์
"""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════
CSV_PATH = r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_processed_Qm\phase1\data\merged_1k.csv"
OUT_PNG  = r"E:\raw_data\exp5(2026.3.27)\check_aclean_v7_0.85_PROM0.1_3s.png"
FS       = 1000

# Drop detection via valley
VALLEY_PROM   = 0.1   # minimum prominence ของ valley (µm) — ปรับถ้า detect มาก/น้อยเกิน
VALLEY_DIST_S = 4.0    # minimum distance ระหว่าง valley (s) — ควรน้อยกว่า T_hat
RECOVER_PCT   = 0.85   # recover กลับมาถึงกี่ % ของ normal level ถึงจะถือว่าออกจาก drop

LOCAL_WIN_S   = 1.5    # window สำหรับ noise extraction
NORMAL_WIN_S  = 8.0    # window สำหรับหา normal level

# ══════════════════════════════════════════════════
#  LOAD
# ══════════════════════════════════════════════════
df     = pd.read_csv(CSV_PATH)
t      = df["t"].values
A_meas = df["A_meas"].values.astype(np.float64)
A_old  = df["A_clean"].values.astype(np.float64)
N      = len(A_meas)

# ══════════════════════════════════════════════════
#  หา T_hat
# ══════════════════════════════════════════════════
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

T_hat = get_T_hat(A_meas, FS)
print(f"T_hat = {T_hat:.3f} s")

# ══════════════════════════════════════════════════
#  STEP 1: หา Normal level (rolling high percentile)
#  ใช้เป็น reference ว่า "ปกติควรอยู่ที่ไหน"
# ══════════════════════════════════════════════════
normal_win  = int(NORMAL_WIN_S * FS)
normal_level = pd.Series(A_meas).rolling(
    normal_win, center=True, min_periods=1).quantile(0.85).to_numpy()

# ══════════════════════════════════════════════════
#  STEP 2: หา Valley (local minimum = จุดต่ำสุดของ drop)
# ══════════════════════════════════════════════════
# invert A_meas แล้วหา peak = หา valley จริงๆ
A_inv = -A_meas
valley_dist = int(VALLEY_DIST_S * FS)

valleys, props = find_peaks(
    A_inv,
    prominence=VALLEY_PROM,
    distance=valley_dist
)
print(f"Valleys found: {len(valleys)}")

# ══════════════════════════════════════════════════
#  STEP 3: Expand mask จาก valley ออกทั้งสองข้าง
#  หยุดเมื่อ A_meas กลับขึ้นมาถึง recover threshold
# ══════════════════════════════════════════════════
drop_exp = np.zeros(N, dtype=bool)

for v in valleys:
    v_level   = A_meas[v]
    n_level   = normal_level[v]
    threshold = v_level + RECOVER_PCT * (n_level - v_level)

    # ขยายซ้าย: ไปจนกว่า A_meas >= threshold
    left = v
    while left > 0 and A_meas[left] < threshold:
        left -= 1

    # ขยายขวา: ไปจนกว่า A_meas >= threshold
    right = v
    while right < N - 1 and A_meas[right] < threshold:
        right += 1

    drop_exp[left:right + 1] = True

pct = drop_exp.sum() / N * 100
print(f"Drop masked: {pct:.1f}%")

# ══════════════════════════════════════════════════
#  STEP 4: Waveform fill (เหมือน v6)
#  trend + noise จากช่วงก่อนหน้า
# ══════════════════════════════════════════════════
local_win = int(LOCAL_WIN_S * FS)
A_local   = pd.Series(A_meas).rolling(local_win, center=True, min_periods=1).mean().to_numpy()
noise     = A_meas - A_local

in_drop = False
drop_segs = []
for i in range(N):
    if drop_exp[i] and not in_drop:
        start = i; in_drop = True
    elif not drop_exp[i] and in_drop:
        drop_segs.append((start, i)); in_drop = False
if in_drop:
    drop_segs.append((start, N))

print(f"Drop segments: {len(drop_segs)}")

A_new = A_meas.copy()

for s, e in drop_segs:
    n_fill = e - s

    v_left  = A_meas[s - 1] if s > 0 else A_meas[e]
    v_right = A_meas[e]     if e < N else A_meas[s - 1]
    trend_fill = np.linspace(v_left, v_right, n_fill + 2)[1:-1]

    # หา noise source จากช่วง non-drop ก่อนหน้า
    src_end   = s
    src_start = src_end - n_fill

    attempts = 0
    while src_start >= 0 and drop_exp[src_start:src_end].any() and attempts < 5:
        src_end   = src_start
        src_start = src_end - n_fill
        attempts += 1

    if src_start < 0:
        src_start = e
        src_end   = e + n_fill
        if src_end > N or drop_exp[src_start:src_end].any():
            A_new[s:e] = trend_fill
            continue

    noise_src = noise[src_start:src_end].copy()
    noise_std_src = noise_src.std()
    noise_std_ref = noise[max(0, s - local_win * 2):s].std() if s > local_win else noise_std_src
    if noise_std_src > 1e-9:
        scale = np.clip(noise_std_ref / noise_std_src, 0.5, 2.0)
        noise_src *= scale

    A_new[s:e] = trend_fill + noise_src

    # blend ที่ขอบ
    blend = int(0.008 * FS)
    if blend > 0 and s > blend and e < N - blend:
        ramp = np.linspace(0, 1, blend)
        A_new[s:s + blend] = (1 - ramp) * A_meas[s - 1] + ramp * A_new[s:s + blend]
        ramp = np.linspace(1, 0, blend)
        A_new[e - blend:e] = ramp * A_new[e - blend:e] + (1 - ramp) * A_meas[e]

# ══════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════
res_old      = A_meas - A_old
res_new      = A_meas - A_new
res_old_good = res_old[~drop_exp]
res_new_good = res_new[~drop_exp]

print(f"\n── Metrics ─────────────────────────────────────")
print(f"  MA (old):    nondrop_std = {res_old_good.std():.5f} µm")
print(f"  v7 (new):    nondrop_std = {res_new_good.std():.5f} µm")

# ══════════════════════════════════════════════════
#  PLOT
# ══════════════════════════════════════════════════
fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)

# Row 0: Full
axes[0].plot(t, A_meas, lw=0.4, color="#3498DB", alpha=0.35, label="A_meas")
axes[0].plot(t, A_old,  lw=1.2, color="#E74C3C",  label="MA (old)")
axes[0].plot(t, A_new,  lw=1.0, color="#2ECC71",  label="v7: valley-mask + noise fill")
axes[0].fill_between(t, A_meas.min()*0.97, A_meas.max()*1.03,
                     where=drop_exp, color="#E74C3C", alpha=0.12, label="drop mask")
axes[0].plot(t[valleys], A_meas[valleys], 'rv', ms=6, label="detected valleys")
axes[0].set_ylabel("Amplitude (µm)")
axes[0].set_title(f"A_clean v7: valley-based mask  |  T_hat={T_hat:.2f}s  drop={pct:.0f}%")
axes[0].legend(fontsize=8, ncol=3); axes[0].grid(True, alpha=0.25)

# Row 1: Zoom
s_z, e_z = 0, int(45 * FS)
tz = t[s_z:e_z]
axes[1].plot(tz, A_meas[s_z:e_z], lw=0.6, color="#3498DB", alpha=0.6, label="A_meas")
axes[1].plot(tz, A_old[s_z:e_z],  lw=1.2, color="#E74C3C", label="MA (old)")
axes[1].plot(tz, A_new[s_z:e_z],  lw=1.5, color="#2ECC71", label="v7 (new)")
axes[1].fill_between(tz, A_meas[s_z:e_z].min()*0.97, A_meas[s_z:e_z].max()*1.03,
                     where=drop_exp[s_z:e_z], color="#E74C3C", alpha=0.15)
idx_v = valleys[(valleys >= s_z) & (valleys < e_z)]
axes[1].plot(t[idx_v], A_meas[idx_v], 'rv', ms=7, label="valleys")
axes[1].set_ylabel("Amplitude (µm)")
axes[1].set_title("Zoom: mask ครอบทั้งขาลงและขาขึ้น — เส้นเขียวควรต่อเนียน")
axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)

# Row 2: Residual
axes[2].axhline(0, color="k", lw=0.6, ls="--")
axes[2].plot(t, res_old, lw=0.5, color="#E74C3C", alpha=0.5,
             label=f"res MA   nondrop_std={res_old_good.std():.5f}")
axes[2].plot(t, res_new, lw=0.5, color="#2ECC71", alpha=0.7,
             label=f"res v7   nondrop_std={res_new_good.std():.5f}")
axes[2].fill_between(t, res_new.min() * 1.1, res_new.max() * 1.1,
                     where=drop_exp, color="#E74C3C", alpha=0.10)
axes[2].set_ylabel("A_meas − A_clean (µm)")
axes[2].set_xlabel("Time (s)")
axes[2].set_title("Residual non-drop: ควร ≈ 0")
axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.25)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
plt.close()
print(f"\n✅ Saved: {OUT_PNG}")
print(f"\nถ้า valley (สามเหลี่ยมแดง) ตำแหน่งผิด → ปรับ VALLEY_PROM หรือ VALLEY_DIST_S")
print(f"ถ้า mask แดงยังไม่ครอบขาลง/ขาขึ้น → ลด RECOVER_PCT (ลอง 0.7)")