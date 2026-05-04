"""
check_aclean_methods.py
เช็คว่า A_clean แบบไหนดีกว่ากัน โดยไม่แก้ pipeline เดิม
รัน: python check_aclean_methods.py

แก้ CSV_PATH ให้ชี้ไปไฟล์ merged_1k.csv ของ session ที่ต้องการเช็ค
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════
#  CONFIG — แก้แค่นี้
# ══════════════════════════════════════════════════════
CSV_PATH = r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_processed_Qm\phase1\data\merged_1k.csv"
OUT_PNG  = r"E:\raw_data\exp5(2026.3.27)\check_aclean_methods.png"
FS       = 1000

# ══════════════════════════════════════════════════════
#  LOAD
# ══════════════════════════════════════════════════════
df     = pd.read_csv(CSV_PATH)
t      = df["t"].values
A_meas = df["A_meas"].values.astype(np.float64)
A_old  = df["A_clean"].values.astype(np.float64)   # MA เดิม

# ══════════════════════════════════════════════════════
#  หา T_hat จาก autocorrelation (เหมือน phase0 เดิม)
# ══════════════════════════════════════════════════════
from scipy.signal import find_peaks

def get_T_hat(A, fs, calib_sec=30):
    n = int(calib_sec * fs)
    seg = A[:n].copy()
    x = np.arange(len(seg), dtype=float)
    seg -= np.polyval(np.polyfit(x, seg, 1), x)
    seg -= seg.mean()
    corr = np.correlate(seg, seg, mode="full")
    corr = corr[len(corr)//2:]
    corr /= corr[0]
    lag_min, lag_max = int(2*fs), int(15*fs)
    peaks, props = find_peaks(corr[lag_min:lag_max], prominence=0.05)
    if len(peaks) == 0:
        return 6.25
    return (peaks[np.argmax(props["prominences"])] + lag_min) / fs

T_hat = get_T_hat(A_meas, FS)
print(f"T_hat = {T_hat:.3f} s")

# ══════════════════════════════════════════════════════
#  สามวิธี A_clean
# ══════════════════════════════════════════════════════
win = int(T_hat * FS)   # 1 period ใน samples

# วิธีเดิม: Moving Average (MA)
A_ma = pd.Series(A_meas).rolling(win, center=True, min_periods=1).mean().to_numpy()

# วิธีใหม่ 1: Rolling 90th percentile (upper envelope)
A_p90 = pd.Series(A_meas).rolling(win, center=True, min_periods=1).quantile(0.90).to_numpy()

# วิธีใหม่ 2: Rolling 95th percentile
A_p95 = pd.Series(A_meas).rolling(win, center=True, min_periods=1).quantile(0.95).to_numpy()

# ══════════════════════════════════════════════════════
#  METRICS — เช็คว่าแต่ละวิธีตาม physics ดีแค่ไหน
# ══════════════════════════════════════════════════════
def monotonicity_score(x):
    """% ของจุดที่ dx/dt <= 0 (ลงหรือคงที่) — ยิ่งสูงยิ่ง monotonic ลง"""
    dx = np.diff(x)
    return float(np.mean(dx <= 0)) * 100

def smoothness(x):
    """std ของ second diff — ยิ่งต่ำยิ่งเรียบ"""
    return float(np.std(np.diff(np.diff(x))))

def drop_suppression(A_raw, A_clean, T_hat, fs):
    """drop depth ที่เหลือใน A_clean เทียบกับ A_raw — ยิ่งน้อยยิ่งดี"""
    win = int(T_hat * fs)
    drop_raw   = pd.Series(A_raw).rolling(win, center=True).std().mean()
    drop_clean = pd.Series(A_clean).rolling(win, center=True).std().mean()
    return float(drop_clean / (drop_raw + 1e-9))

print("\n── Metrics ──────────────────────────────────────")
print(f"{'Method':<12}  {'Monotonic%':>10}  {'Smoothness':>11}  {'Drop suppression':>16}")
print(f"  {'-'*54}")
for name, A in [("MA (old)", A_ma), ("P90 (new)", A_p90), ("P95 (new)", A_p95)]:
    m = monotonicity_score(A)
    s = smoothness(A)
    d = drop_suppression(A_meas, A, T_hat, FS)
    print(f"  {name:<10}  {m:>10.1f}%  {s:>11.6f}  {d:>16.4f}")

# ══════════════════════════════════════════════════════
#  PLOT
# ══════════════════════════════════════════════════════
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

# Row 0: overview ทั้งไฟล์
axes[0].plot(t, A_meas, lw=0.4, color="#3498DB", alpha=0.5, label="A_meas")
axes[0].plot(t, A_ma,   lw=1.5, color="#E74C3C",  label=f"MA (old) win={win/FS:.1f}s")
axes[0].plot(t, A_p90,  lw=1.5, color="#2ECC71",  label="P90 (new)")
axes[0].plot(t, A_p95,  lw=1.5, color="#F39C12",  label="P95 (new)", ls="--")
axes[0].set_ylabel("Amplitude (µm)")
axes[0].set_title(f"A_clean comparison  |  T_hat={T_hat:.2f}s  win={win/FS:.1f}s")
axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.25)

# Row 1: zoom ช่วงกลาง (เห็น drop ชัดสุด)
mid = len(t) // 2
s_zoom = max(0, mid - int(30*FS))
e_zoom = min(len(t), mid + int(30*FS))
axes[1].plot(t[s_zoom:e_zoom], A_meas[s_zoom:e_zoom], lw=0.5, color="#3498DB", alpha=0.6, label="A_meas")
axes[1].plot(t[s_zoom:e_zoom], A_ma[s_zoom:e_zoom],   lw=1.5, color="#E74C3C",  label="MA (old)")
axes[1].plot(t[s_zoom:e_zoom], A_p90[s_zoom:e_zoom],  lw=1.5, color="#2ECC71",  label="P90")
axes[1].plot(t[s_zoom:e_zoom], A_p95[s_zoom:e_zoom],  lw=1.5, color="#F39C12",  label="P95", ls="--")
axes[1].set_ylabel("Amplitude (µm)")
axes[1].set_title("Zoom: ช่วงกลาง session (เห็น drop vs upper envelope)")
axes[1].legend(fontsize=9); axes[1].grid(True, alpha=0.25)

# Row 2: residual เทียบกับแต่ละ A_clean (เหลือที่ fast model ต้องเรียน)
res_ma  = A_meas - A_ma
res_p90 = A_meas - A_p90
res_p95 = A_meas - A_p95
axes[2].axhline(0, color="k", lw=0.6, ls="--")
axes[2].plot(t, res_ma,  lw=0.5, color="#E74C3C", alpha=0.7, label=f"residual MA   std={res_ma.std():.4f}")
axes[2].plot(t, res_p90, lw=0.5, color="#2ECC71", alpha=0.7, label=f"residual P90  std={res_p90.std():.4f}")
axes[2].plot(t, res_p95, lw=0.5, color="#F39C12", alpha=0.7, label=f"residual P95  std={res_p95.std():.4f}")
axes[2].set_ylabel("A_meas - A_clean (µm)")
axes[2].set_xlabel("Time (s)")
axes[2].set_title("Residual: สิ่งที่ fast model ต้องเรียน (ยิ่งน้อยยิ่งดี)")
axes[2].legend(fontsize=9); axes[2].grid(True, alpha=0.25)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
plt.close()
print(f"\n✅ Saved: {OUT_PNG}")