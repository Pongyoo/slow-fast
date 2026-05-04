"""
check_aclean_v8_valleymask.py
──────────────────────────────────────────────────────────────────
ทำหน้าที่แทน phase0_batch.py แบบทีละไฟล์ (interactive ปรับ param ได้)

Pipeline:
  Raw CSV → BPF → RMS → Downsample → [Trim] → valley-mask fill
          → phase0/data/*.npy  (compat กับ phase0_add_phase.py)
          → phase0/plots/diag_A_clean.png

Metrics ที่วัด (พิมพ์ + บันทึกใน meta.json + แสดงใน plot):
  fill_ratio_pct       — % ที่ถูก mask เป็น drop
  real_retained_pct    — % ของจริงที่เหลือ
  fill_bias_um         — mean(A_new − ref_line) ใน drop region
                         บวก=เติมสูงเกิน, ลบ=เติมต่ำเกิน, ~0=ดี
  fill_bias_std_um     — std ของส่วนที่เติม
  overfill_pct         — % drop samples ที่ A_new > ref_line
  underfill_pct        — % drop samples ที่ A_new < ref_line
  nondrop_residual_std — std(A_meas − A_new) บน nondrop (ควร ≈ 0)
  drop_visibility      — std(A_new − ref_line) ใน drop region
                         ถ้าสูง → drop ยังเห็นอยู่ (fill ไม่เรียบ)

ref_line = rolling 85th percentile ของ A_meas ตาม thermal drift
           = ระดับที่ A ควรเป็นถ้าไม่มี drop
──────────────────────────────────────────────────────────────────
"""

import os, json
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════════
#  CONFIG — แก้ที่นี่เท่านั้น
# ══════════════════════════════════════════════════════════════════

# ── Input / Output ────────────────────────────────────────────────
CSV_PATH = r"E:\raw_data\exp9(2026.4.30)\2.5_fix17.48_exp9.1.csv"
OUT_ROOT = r"E:\raw_data\exp9(2026.4.30)\2.5_fix17.48_exp9.1_p0"
# Output จะอยู่ที่:
#   OUT_ROOT/phase0/data/   ← .npy + meta.json  (ใช้กับ phase0_add_phase.py ได้เลย)
#   OUT_ROOT/phase0/plots/  ← diag_A_clean.png

# ── Session metadata ──────────────────────────────────────────────
LABEL      = "exp9_2.5V"   # ชื่อ session (ใช้ใน plot title + meta.json)
SPLIT_ROLE = "train"  # "train" / "val" / "test"
F_DRIVE_HZ = 17480  # ความถี่ที่ตั้งไว้ (Hz) — สำหรับ phase0_add_phase.py

# ── Trim (ตัดช่วงต้น/ท้ายหลัง downsample ก่อนทำทุกอย่าง) ─────────
TRIM_START_S = 0.0 # วินาทีที่ตัดทิ้งจากต้น (0 = ไม่ตัด)
TRIM_END_S   = 7.0 # วินาทีที่ตัดทิ้งจากท้าย (0 = ไม่ตัด)

# ── Raw signal processing ─────────────────────────────────────────
FS_RAW     = 100_000
BPF_LO     = 15_000
BPF_HI     = 25_000
FILTER_ORD = 4
RMS_WIN_MS = 50
DS_FACTOR  = 100        # → 1 kHz

# ── Drop detection (valley-based) ────────────────────────────────
VALLEY_PROM   = 0.01 # min prominence ของ valley (µm) — ลดถ้า detect น้อยเกิน
VALLEY_DIST_S = 11.00    # min distance ระหว่าง valley (s) — ควร < T_hat
RECOVER_PCT   = 0.95   # ขาขึ้น (ขวา): กลับขึ้นถึงกี่ % ของ ref_line ถึงออกจาก drop
RECOVER_PCT_LEFT  = 0.95 # ขาลง (ซ้าย): threshold ต่ำกว่า เพื่อจับขาลงที่ชันได้ครบ
                            # ลด → mask ครอบขาลงกว้างขึ้น, เพิ่ม → แคบลง

# ── Windows ───────────────────────────────────────────────────────
LOCAL_WIN_S  = 1.5    # สำหรับ noise extraction
NORMAL_WIN_S = 8.0    # สำหรับ ref_line (rolling 85th pct)
CALIB_SEC    = 30.0   # ช่วงที่ใช้ calibrate T_hat

# ── Column names ──────────────────────────────────────────────────
COL_TIME = "Time"
COL_DISP = "Displacement"
COL_CURR = "Current"
COL_VOLT = "Voltage"
USE_COLS = ["Time", "Current", "Displacement", "PZT", "Tool_temp", "Voltage", "Room_temp"]


# ══════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════

def parse_time_to_seconds(series):
    sample = str(series.iloc[0]).strip()
    try:
        float(sample)
        t = series.astype(float).values
    except ValueError:
        if ":" in sample:
            def mmssf(s):
                p = str(s).strip().split(":")
                return float(p[0]) * 60.0 + float(p[1])
            t = series.apply(mmssf).values.astype(float)
        else:
            t_dt = pd.to_datetime(series, infer_datetime_format=True)
            t = (t_dt - t_dt.iloc[0]).dt.total_seconds().values
    return t - t[0]


def butter_bandpass(x, fs, lo, hi, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lo / nyq, hi / nyq], btype="bandpass")
    return filtfilt(b, a, x)


def rolling_rms(x, win):
    x  = np.asarray(x, dtype=np.float64)
    cs = np.cumsum(np.insert(x**2, 0, 0.0))
    return np.sqrt((cs[win:] - cs[:-win]) / win)


def get_T_hat(A, fs, calib_sec=30):
    n   = int(calib_sec * fs)
    seg = A[:n].copy()
    x   = np.arange(len(seg), dtype=float)
    seg -= np.polyval(np.polyfit(x, seg, 1), x)
    seg -= seg.mean()
    corr = np.correlate(seg, seg, mode="full")
    corr = corr[len(corr)//2:]; corr /= corr[0]
    lag_min, lag_max = int(2*fs), int(15*fs)
    peaks, props = find_peaks(corr[lag_min:lag_max], prominence=0.05)
    if len(peaks) == 0:
        peaks, props = find_peaks(corr[lag_min:lag_max], prominence=0.01)
    if len(peaks) == 0:
        return 6.25
    return (peaks[np.argmax(props["prominences"])] + lag_min) / fs


# ══════════════════════════════════════════════════════════════════
#  STEP 0: LOAD & PREPROCESS RAW CSV
# ══════════════════════════════════════════════════════════════════

print(f"\n{'='*62}")
print(f"  check_aclean_v8_valleymask.py")
print(f"  {LABEL}  [{SPLIT_ROLE.upper()}]")
print(f"  CSV: {CSV_PATH}")
print(f"{'='*62}")

df = pd.read_csv(CSV_PATH)
out = pd.DataFrame()
out[COL_TIME] = parse_time_to_seconds(df[COL_TIME])
for c in [COL_DISP, COL_CURR, COL_VOLT, "PZT", "Tool_temp", "Room_temp"]:
    out[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else 0.0
out = out.dropna(subset=[COL_DISP, COL_CURR]).reset_index(drop=True)
print(f"  Raw rows: {len(out):,}")

t_raw    = out[COL_TIME].values.astype(np.float64)
disp     = out[COL_DISP].values.astype(np.float64)
current  = out[COL_CURR].values.astype(np.float64)
voltage  = out[COL_VOLT].values.astype(np.float64)
pzt_raw  = out["PZT"].values.astype(np.float64)
tool_raw = out["Tool_temp"].values.astype(np.float64)
room_raw = out["Room_temp"].values.astype(np.float64)

disp    -= np.nanmean(disp)
current -= np.nanmean(current)

# ── BPF → RMS → Downsample ───────────────────────────────────────
disp_f   = butter_bandpass(disp,                      FS_RAW, BPF_LO, BPF_HI, FILTER_ORD)
curr_f   = butter_bandpass(current,                   FS_RAW, BPF_LO, BPF_HI, FILTER_ORD)
volt_f   = butter_bandpass(voltage - np.nanmean(voltage), FS_RAW, BPF_LO, BPF_HI, FILTER_ORD)

RMS_WIN  = int(FS_RAW * RMS_WIN_MS / 1000)
A_env    = rolling_rms(disp_f,  RMS_WIN)
I_env    = rolling_rms(curr_f,  RMS_WIN)
V_env    = rolling_rms(volt_f,  RMS_WIN)

n_skip   = RMS_WIN - 1
t_ds     = t_raw[n_skip:][::DS_FACTOR]
A_meas   = A_env[::DS_FACTOR]
I_rms    = I_env[::DS_FACTOR]
V_rms    = V_env[::DS_FACTOR]
pzt_ds   = pzt_raw[n_skip:][::DS_FACTOR]
tool_ds  = tool_raw[n_skip:][::DS_FACTOR]
room_ds  = room_raw[n_skip:][::DS_FACTOR]

n = min(len(A_meas), len(I_rms), len(V_rms), len(t_ds),
        len(pzt_ds), len(tool_ds), len(room_ds))
A_meas, I_rms, V_rms = A_meas[:n], I_rms[:n], V_rms[:n]
t_ds     = t_ds[:n]
pzt_ds, tool_ds, room_ds = pzt_ds[:n], tool_ds[:n], room_ds[:n]

FS = float(FS_RAW / DS_FACTOR)    # 1000 Hz


# ══════════════════════════════════════════════════════════════════
#  TRIM
# ══════════════════════════════════════════════════════════════════

trim_s = int(TRIM_START_S * FS)
trim_e = n - int(TRIM_END_S * FS) if TRIM_END_S > 0 else n

if trim_s > 0 or TRIM_END_S > 0:
    sl      = slice(trim_s, trim_e)
    A_meas  = A_meas[sl];  I_rms   = I_rms[sl];   V_rms  = V_rms[sl]
    t_ds    = t_ds[sl];    pzt_ds  = pzt_ds[sl]
    tool_ds = tool_ds[sl]; room_ds = room_ds[sl]
    t_ds    = t_ds - t_ds[0]
    print(f"  Trim start={TRIM_START_S}s  end={TRIM_END_S}s  "
          f"→ {len(A_meas)/FS:.1f}s remaining")

N = len(A_meas)
t = t_ds
print(f"  Downsampled: {N:,} samples  ({t[-1]:.1f}s @ {FS:.0f} Hz)")


# ══════════════════════════════════════════════════════════════════
#  T_hat calibration
# ══════════════════════════════════════════════════════════════════

T_hat = get_T_hat(A_meas, FS, CALIB_SEC)
print(f"  T_hat = {T_hat:.3f} s")


# ══════════════════════════════════════════════════════════════════
#  REFERENCE LINE  (rolling 85th pct — ตาม thermal drift)
#  = ระดับที่ A ควรเป็นถ้าไม่มี drop
# ══════════════════════════════════════════════════════════════════

normal_win = int(NORMAL_WIN_S * FS)
ref_line   = (pd.Series(A_meas)
              .rolling(normal_win, center=True, min_periods=1)
              .quantile(0.85)
              .to_numpy())


# ══════════════════════════════════════════════════════════════════
#  VALLEY DETECTION → DROP MASK
# ══════════════════════════════════════════════════════════════════

valley_dist = int(VALLEY_DIST_S * FS)
valleys, _  = find_peaks(-A_meas, prominence=VALLEY_PROM, distance=valley_dist)
print(f"  Valleys found: {len(valleys)}")

drop_mask = np.zeros(N, dtype=bool)
for v in valleys:
    depth     = ref_line[v] - A_meas[v]
    thr_left  = A_meas[v] + RECOVER_PCT_LEFT * depth  # ขาลง: threshold ต่ำกว่า → จับได้กว้างขึ้น
    thr_right = A_meas[v] + RECOVER_PCT      * depth  # ขาขึ้น: threshold สูงกว่า → รอจน recover ครบ
    left = v
    while left > 0 and A_meas[left] < thr_left:
        left -= 1
    right = v
    while right < N - 1 and A_meas[right] < thr_right:
        right += 1
    drop_mask[left:right + 1] = True

fill_ratio_pct    = drop_mask.sum() / N * 100
real_retained_pct = 100.0 - fill_ratio_pct
print(f"  Drop masked: {fill_ratio_pct:.1f}%  |  Real retained: {real_retained_pct:.1f}%")

# drop segments
in_drop, drop_segs = False, []
for i in range(N):
    if drop_mask[i] and not in_drop:
        start = i; in_drop = True
    elif not drop_mask[i] and in_drop:
        drop_segs.append((start, i)); in_drop = False
if in_drop:
    drop_segs.append((start, N))
print(f"  Drop segments: {len(drop_segs)}")


# ══════════════════════════════════════════════════════════════════
#  WAVEFORM FILL  (trend + borrowed noise — เหมือน v7)
# ══════════════════════════════════════════════════════════════════

local_win = int(LOCAL_WIN_S * FS)
A_local   = (pd.Series(A_meas)
             .rolling(local_win, center=True, min_periods=1)
             .mean().to_numpy())
noise     = A_meas - A_local
A_new     = A_meas.copy()

for s, e in drop_segs:
    n_fill = e - s
    v_left  = A_meas[s - 1] if s > 0 else A_meas[e]
    v_right = A_meas[e]     if e < N else A_meas[s - 1]
    trend_fill = np.linspace(v_left, v_right, n_fill + 2)[1:-1]

    src_end, src_start, attempts = s, s - n_fill, 0
    while src_start >= 0 and drop_mask[src_start:src_end].any() and attempts < 5:
        src_end   = src_start
        src_start = src_end - n_fill
        attempts += 1

    if src_start < 0:
        src_start, src_end = e, e + n_fill
        if src_end > N or drop_mask[src_start:src_end].any():
            A_new[s:e] = trend_fill; continue

    noise_src     = noise[src_start:src_end].copy()
    noise_std_src = noise_src.std()
    noise_std_ref = (noise[max(0, s - local_win * 2):s].std()
                     if s > local_win else noise_std_src)
    if noise_std_src > 1e-9:
        noise_src *= np.clip(noise_std_ref / noise_std_src, 0.5, 2.0)

    A_new[s:e] = trend_fill + noise_src

    blend = int(0.008 * FS)
    if blend > 0 and s > blend and e < N - blend:
        ramp = np.linspace(0, 1, blend)
        A_new[s:s + blend] = (1 - ramp) * A_meas[s - 1] + ramp * A_new[s:s + blend]
        ramp = np.linspace(1, 0, blend)
        A_new[e - blend:e] = ramp * A_new[e - blend:e] + (1 - ramp) * A_meas[e]


# ══════════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════════

nondrop_mask = ~drop_mask

res_nondrop          = (A_meas - A_new)[nondrop_mask]
nondrop_residual_std = float(res_nondrop.std())
nondrop_std          = float(A_meas[nondrop_mask].std()) if nondrop_mask.sum() > 0 else 1e-9

if drop_mask.sum() > 0:
    fill_vs_ref      = A_new[drop_mask] - ref_line[drop_mask]
    fill_bias_um     = float(fill_vs_ref.mean())
    fill_bias_std_um = float(fill_vs_ref.std())
    overfill_pct     = float((fill_vs_ref > 0).mean() * 100)
    underfill_pct    = float((fill_vs_ref < 0).mean() * 100)
    drop_visibility  = fill_bias_std_um
else:
    fill_bias_um = fill_bias_std_um = overfill_pct = underfill_pct = drop_visibility = 0.0

vis_ratio = drop_visibility / nondrop_std if nondrop_std > 1e-9 else 0.0

print(f"\n── Metrics {'─'*47}")
print(f"  fill_ratio_pct       = {fill_ratio_pct:.2f} %")
print(f"  real_retained_pct    = {real_retained_pct:.2f} %")
print(f"  fill_bias_um         = {fill_bias_um:+.5f} µm"
      f"  ({'↑ overfill' if fill_bias_um > 0.005 else '↓ underfill' if fill_bias_um < -0.005 else '✅ ok'})")
print(f"  fill_bias_std_um     = {fill_bias_std_um:.5f} µm"
      f"  (nondrop_std={nondrop_std:.5f})")
print(f"  overfill_pct         = {overfill_pct:.1f} %   underfill_pct = {underfill_pct:.1f} %")
print(f"  nondrop_residual_std = {nondrop_residual_std:.5f} µm  (target ≈ 0)")
print(f"  drop_visibility      = {drop_visibility:.5f} µm"
      f"  ratio={vis_ratio:.2f}  "
      f"({'⚠ drop still visible' if vis_ratio > 0.5 else '✅ clean fill'})")
print(f"{'─'*57}")
print(f"\nTips:")
print(f"  fill_bias >> 0   → ลด RECOVER_PCT (fill สูงเกิน ref)")
print(f"  fill_bias << 0   → เพิ่ม RECOVER_PCT (fill ต่ำกว่า ref)")
print(f"  vis_ratio > 0.5  → drop ยังเห็น → เพิ่ม VALLEY_PROM หรือขยาย NORMAL_WIN_S")
print(f"  valleys น้อยเกิน → ลด VALLEY_PROM (ตอนนี้={VALLEY_PROM})")


# ══════════════════════════════════════════════════════════════════
#  PLOT (3 rows)
# ══════════════════════════════════════════════════════════════════

plt.rcParams.update({
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.labelsize":   11,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
    "legend.fontsize":  9,
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.edgecolor":   "#AAAAAA",
    "axes.labelcolor":  "black",
    "xtick.color":      "black",
    "ytick.color":      "black",
    "text.color":       "black",
    "grid.color":       "#DDDDDD",
    "grid.linestyle":   "--",
    "grid.linewidth":   0.6,
})

fig, axes = plt.subplots(3, 1, figsize=(16, 13), sharex=False,
                         gridspec_kw={"height_ratios": [2, 2, 1.6]})

# ── Row 0: Full session ───────────────────────────────────────────
ax = axes[0]
ax.plot(t, A_meas,   lw=0.35, color="#2196F3", alpha=0.5, label="A_meas (raw)")
ax.plot(t, ref_line, lw=2.0,  color="#9C27B0", ls="--",   label="ref_line (85th pct rolling)")
ax.plot(t, A_new,    lw=0.9,  color="#2E7D32",            label="A_clean v8 (fill)")
ax.fill_between(t, A_meas.min() * 0.97, A_meas.max() * 1.03,
                where=drop_mask, color="#E53935", alpha=0.10, label="drop mask")
ax.plot(t[valleys], A_meas[valleys], "v", color="#E53935", ms=6, label="valleys")
ax.set_title(
    f"{LABEL} [{SPLIT_ROLE}]  |  T_hat={T_hat:.2f}s  "
    f"fill={fill_ratio_pct:.0f}%  retained={real_retained_pct:.0f}%  "
    f"valleys={len(valleys)}")
ax.set_ylabel("Amplitude (um)")
ax.legend(ncol=3)
ax.grid(True)

# ── Row 1: Zoom (first 45 s) ──────────────────────────────────────
ax = axes[1]
z_end = int(min(45 * FS, N))
tz    = t[:z_end]
ax.plot(tz, A_meas[:z_end],   lw=0.5, color="#2196F3", alpha=0.6, label="A_meas")
ax.plot(tz, ref_line[:z_end], lw=2.0, color="#9C27B0", ls="--",   label="ref_line")
ax.plot(tz, A_new[:z_end],    lw=1.5, color="#2E7D32",            label="A_clean v8")
ax.fill_between(tz,
                A_meas[:z_end].min() * 0.97, A_meas[:z_end].max() * 1.03,
                where=drop_mask[:z_end], color="#E53935", alpha=0.12)
idx_vz = valleys[(valleys >= 0) & (valleys < z_end)]
ax.plot(t[idx_vz], A_meas[idx_vz], "v", color="#E53935", ms=7, label="valleys")
ax.set_ylabel("Amplitude (um)")
ax.set_xlabel("Time (s)")
ax.set_title("Zoom 45s — A_clean (green) should follow ref_line (purple), no drop remaining")
ax.legend()
ax.grid(True)

# ── Row 2: Metrics panel ──────────────────────────────────────────
ax = axes[2]
ax.axis("off")

def mcolor(ok): return "#1B5E20" if ok else "#B71C1C"

rows = [
    ("fill_ratio_pct",        f"{fill_ratio_pct:.2f} %",
     "% masked as drop",                                      "#1565C0"),
    ("real_retained_pct",     f"{real_retained_pct:.2f} %",
     "% of original signal retained",                         "#1565C0"),
    ("fill_bias_um",          f"{fill_bias_um:+.5f} um",
     "mean(fill - ref_line)  ~0 = good level match",          mcolor(abs(fill_bias_um) < 0.01)),
    ("fill_bias_std_um",      f"{fill_bias_std_um:.5f} um",
     f"std of filled region  (nondrop_std={nondrop_std:.5f})", "#E65100"),
    ("overfill / underfill",  f"{overfill_pct:.1f}% / {underfill_pct:.1f}%",
     "fill > ref_line  /  fill < ref_line",                   "#E65100"),
    ("nondrop_residual_std",  f"{nondrop_residual_std:.5f} um",
     "std(A_meas - A_new) on nondrop  ~0 = fill did not touch real signal",
                                                               mcolor(nondrop_residual_std < 0.005)),
    ("drop_visibility_ratio", f"{vis_ratio:.3f}",
     "drop_visibility / nondrop_std  <0.5 = clean fill",      mcolor(vis_ratio < 0.5)),
]

y = 0.97
for name, val, desc, col in rows:
    ax.text(0.01, y, name,  transform=ax.transAxes, fontsize=10,
            fontfamily="monospace", color="#555555", va="top")
    ax.text(0.28, y, val,   transform=ax.transAxes, fontsize=10,
            fontfamily="monospace", fontweight="bold", color=col, va="top")
    ax.text(0.46, y, desc,  transform=ax.transAxes, fontsize=9,
            color="#444444", va="top")
    y -= 0.135

ax.set_title("Fill Quality Metrics", fontsize=11, pad=4)

plt.tight_layout(pad=1.5)


# ══════════════════════════════════════════════════════════════════
#  SAVE — phase0-compatible output
# ══════════════════════════════════════════════════════════════════

data_dir = os.path.join(OUT_ROOT, "phase0", "data")
plot_dir = os.path.join(OUT_ROOT, "phase0", "plots")
os.makedirs(data_dir, exist_ok=True)
os.makedirs(plot_dir, exist_ok=True)

np.save(os.path.join(data_dir, "t.npy"),          t.astype(np.float32))
np.save(os.path.join(data_dir, "A_meas.npy"),     A_meas.astype(np.float32))
np.save(os.path.join(data_dir, "A_clean.npy"),    A_new.astype(np.float32))
np.save(os.path.join(data_dir, "I_rms.npy"),      I_rms.astype(np.float32))
np.save(os.path.join(data_dir, "V_rms.npy"),      V_rms.astype(np.float32))
np.save(os.path.join(data_dir, "PZT.npy"),        pzt_ds.astype(np.float32))
np.save(os.path.join(data_dir, "Tool_temp.npy"),  tool_ds.astype(np.float32))
np.save(os.path.join(data_dir, "Room_temp.npy"),  room_ds.astype(np.float32))

meta = {
    "label":      LABEL,
    "split":      SPLIT_ROLE,
    "csv":        os.path.basename(CSV_PATH),
    "root":       os.path.dirname(CSV_PATH),
    "f_drive_hz": F_DRIVE_HZ,
    "fs_hz":      float(FS),
    "n_samples":  int(N),
    "duration_s": round(float(t[-1]), 3),
    "T_hat_s":    round(float(T_hat), 5),
    "trim_start_s": TRIM_START_S,
    "trim_end_s":   TRIM_END_S,
    # signal stats
    "A_meas_mean":    round(float(A_meas.mean()), 6),
    "A_clean_mean":   round(float(A_new.mean()),  6),
    "V_rms_mean":     round(float(V_rms.mean()),  6),
    "Room_temp_mean": round(float(np.nanmean(room_ds)), 4),
    # fill quality metrics
    "fill_ratio_pct":         round(fill_ratio_pct, 3),
    "real_retained_pct":      round(real_retained_pct, 3),
    "fill_bias_um":           round(fill_bias_um, 6),
    "fill_bias_std_um":       round(fill_bias_std_um, 6),
    "overfill_pct":           round(overfill_pct, 3),
    "underfill_pct":          round(underfill_pct, 3),
    "nondrop_residual_std":   round(nondrop_residual_std, 6),
    "drop_visibility":        round(drop_visibility, 6),
    "drop_visibility_ratio":  round(vis_ratio, 4),
    "n_valleys":              int(len(valleys)),
    "n_drop_segs":            int(len(drop_segs)),
    # params used
    "params": {
        "VALLEY_PROM":      VALLEY_PROM,
        "VALLEY_DIST_S":    VALLEY_DIST_S,
        "RECOVER_PCT":      RECOVER_PCT,
        "RECOVER_PCT_LEFT": RECOVER_PCT_LEFT,
        "NORMAL_WIN_S":     NORMAL_WIN_S,
        "LOCAL_WIN_S":      LOCAL_WIN_S,
    },
}
with open(os.path.join(data_dir, "meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

out_png = os.path.join(plot_dir, "diag_A_clean.png")
plt.savefig(out_png, dpi=150, facecolor="white")
plt.close()

print(f"\n✅ Saved:")
print(f"   data → {data_dir}")
print(f"   plot → {out_png}")
print(f"\nNext step: รัน phase0_add_phase.py")
print(f"  ตั้ง f_drive_hz = {F_DRIVE_HZ}")
print(f"  ชี้ proc_folder → {OUT_ROOT}")