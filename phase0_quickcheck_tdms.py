"""
phase0_quickcheck_tdms.py — Quick-check TDMS โดยตรง
ใช้ signal processing เดียวกับ phase0_batch.py ทุกอย่าง
pip install nptdms

Usage:
    python phase0_quickcheck_tdms.py <path.tdms>
"""
import sys, json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nptdms import TdmsFile

# ── CONFIG ────────────────────────────────────────────────────────
TDMS_FILE  = r"C:\Users\ploy\Desktop\UTHwithT\data\2_fix17.58_exp9.5.tdms"
TDMS_GROUP = "Log"
FS_RAW     = 100_000
BPF_LO, BPF_HI, FILTER_ORD = 15_000, 25_000, 4
RMS_WIN_MS = 50
DS_FACTOR  = 100          # → 1 kHz
CALIB_SEC  = 20.0
SMOOTH_SEC = 1.0
PEAK_PROM  = 0.005
CV_WARN    = 0.15
# ─────────────────────────────────────────────────────────────────

def bpf(x, lo, hi, fs, order=4):
    nyq = 0.5*fs
    b,a = butter(order,[lo/nyq,hi/nyq],btype="bandpass")
    return filtfilt(b,a,x)

def rms_env(x, win):
    x = np.asarray(x,dtype=np.float64)
    cs = np.cumsum(np.insert(x**2,0,0.))
    return np.sqrt((cs[win:]-cs[:-win])/win)

def calibrate_T(A, fs, calib_sec):
    n = int(calib_sec*fs)
    seg = A[:n].copy()
    seg -= np.polyval(np.polyfit(np.arange(n),seg,1),np.arange(n))
    seg -= seg.mean()
    c = np.correlate(seg,seg,mode="full")[n-1:]
    if c[0]==0: return 6.25
    c /= c[0]
    lmin,lmax = int(2*fs), min(int(15*fs),len(c)-1)
    pks,props = find_peaks(c[lmin:lmax],prominence=0.05)
    if not len(pks): pks,props = find_peaks(c[lmin:lmax],prominence=0.01)
    if not len(pks): return 6.25
    return (pks[np.argmax(props["prominences"])]+lmin)/fs

def main():
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(TDMS_FILE)
    if not path.exists():
        print(f"[ERROR] ไม่พบไฟล์: {path}"); sys.exit(1)

    print(f"\n{'='*60}\n  Quick Check: {path.name}\n{'='*60}")
    g    = TdmsFile.read(str(path))[TDMS_GROUP]
    disp = g['Displacement'].data.astype(np.float64)
    curr = g['Current'].data.astype(np.float64)
    pzt  = g['PZT'].data.astype(np.float64)
    tool = g['Tool_temp'].data.astype(np.float64)
    volt = g['Voltage'].data.astype(np.float64)

    dur = len(disp)/FS_RAW
    print(f"  Samples:{len(disp):,}  Duration:{dur:.1f}s")

    disp -= np.nanmean(disp)
    curr -= np.nanmean(curr)
    volt -= np.nanmean(volt)

    print("  [1/4] BPF...")
    disp_f = bpf(disp,BPF_LO,BPF_HI,FS_RAW,FILTER_ORD)
    curr_f = bpf(curr,BPF_LO,BPF_HI,FS_RAW,FILTER_ORD)
    volt_f = bpf(volt,BPF_LO,BPF_HI,FS_RAW,FILTER_ORD)

    print("  [2/4] RMS envelope...")
    WIN = int(FS_RAW*RMS_WIN_MS/1000)
    A_e = rms_env(disp_f,WIN)
    I_e = rms_env(curr_f,WIN)
    V_e = rms_env(volt_f,WIN)

    A  = A_e[::DS_FACTOR]
    I  = I_e[::DS_FACTOR]
    V  = V_e[::DS_FACTOR]
    fs = FS_RAW/DS_FACTOR
    t  = np.arange(len(A))/fs
    skip = WIN-1
    P  = pzt[skip:][::DS_FACTOR][:len(A)]
    T  = tool[skip:][::DS_FACTOR][:len(A)]
    n  = min(len(A),len(I),len(V),len(t),len(P),len(T))
    A,I,V,t,P,T = A[:n],I[:n],V[:n],t[:n],P[:n],T[:n]

    print("  [3/4] Calibrate T̂ & A_clean...")
    calib = min(CALIB_SEC, dur*0.3)
    Th = calibrate_T(A, fs, calib)

    sw    = max(int(SMOOTH_SEC*fs),1)
    nc    = int(calib*fs)
    A_sm  = pd.Series(A[:nc]).rolling(sw,center=True,min_periods=1).mean().values
    vals,_ = find_peaks(-A_sm,distance=int(Th*fs*0.5),prominence=PEAK_PROM)
    cv = None
    if len(vals)>=2:
        iv = np.diff(vals)/fs
        cv = float(np.std(iv)/np.mean(iv))

    win_ma  = max(int(round(Th*fs)),1)
    A_clean = pd.Series(A).rolling(win_ma,center=True,min_periods=1).mean().values

    half    = len(A)//2
    drop    = (A[:half].mean()-A[half:].mean())/A[:half].mean()*100
    mono    = ("✅ Drift ลงชัด" if drop>3 else
               "⚠️  Drift ลงนิดหน่อย" if drop>0 else
               "❌ Amplitude ไม่ลง")
    cv_flag = ("✅" if cv and cv<CV_WARN else "⚠️ CV สูง") if cv else "N/A"

    print(f"\n  {'─'*50}")
    print(f"  Duration    : {dur:.1f} s")
    print(f"  A_meas      : mean={A.mean():.4f}  max={A.max():.4f} µm")
    print(f"  T̂           : {Th:.3f} s")
    print(f"  CV          : {f'{cv*100:.1f}%' if cv else 'N/A'}  {cv_flag}")
    print(f"  PZT         : {P[0]:.1f}→{P[-1]:.1f}°C  (Δ{P[-1]-P[0]:+.1f}°C)")
    print(f"  Tool        : {T[0]:.1f}→{T[-1]:.1f}°C  (Δ{T[-1]-T[0]:+.1f}°C)")
    print(f"  Monotonic   : {mono}  ({drop:.1f}%)")
    print(f"  {'─'*50}")
    print("\n  🔎 VERDICT:")
    if drop<0:   print("  ❌ Amplitude ขึ้น — อาจ off-resonance หรือ warm-up ยังไม่เสร็จ")
    if cv and cv>CV_WARN: print(f"  ⚠️  CV={cv*100:.1f}% สูง — drop period ไม่สม่ำเสมอ")
    if dur<120:  print(f"  ⚠️  Session สั้น ({dur:.0f}s) — แนะนำ ≥ 180s")
    if drop>=0:  print("  ✅ สัญญาณโอเค — เก็บไว้ใช้เทรนได้")

    print("  [4/4] Plotting...")
    fig,axes = plt.subplots(4,1,figsize=(14,11),sharex=True)
    cv_s = f"  CV={cv*100:.1f}%" if cv else ""
    fig.suptitle(
        f"Quick Check: {path.name}  [{dur:.1f}s]\n"
        f"T̂={Th:.3f}s{cv_s}  |  {mono}  ({drop:.1f}%)",
        fontsize=12,fontweight='bold')

    axes[0].plot(t,A,  lw=0.5,color='#E06C75',alpha=0.8,label='A_meas')
    axes[0].plot(t,A_clean,lw=1.5,color='#61AFEF',label=f'A_clean (MA={win_ma})')
    axes[0].set_ylabel("Amplitude (µm)")
    axes[0].set_title("Displacement RMS — drift ลง monotonic? / drop เป็นคาบสม่ำเสมอ?")
    axes[0].legend(loc='upper right',fontsize=8); axes[0].grid(True,alpha=0.3)

    axes[1].plot(t,I,lw=0.6,color='#E5C07B',alpha=0.9)
    axes[1].set_ylabel("I_rms (A)")
    axes[1].set_title("Current RMS")
    axes[1].grid(True,alpha=0.3)

    axes[2].plot(t,P,lw=1.0,color='#E06C75',label='PZT')
    axes[2].plot(t,T,lw=1.0,color='#98C379',label='Tool')
    axes[2].set_ylabel("Temp (°C)")
    axes[2].set_title("Temperature — ควรขึ้นต่อเนื่อง")
    axes[2].legend(loc='upper left',fontsize=8); axes[2].grid(True,alpha=0.3)

    axes[3].plot(t,V,lw=0.5,color='#C678DD',alpha=0.8)
    axes[3].set_ylabel("V_rms (V)"); axes[3].set_xlabel("Time (s)")
    axes[3].set_title("Voltage RMS")
    axes[3].grid(True,alpha=0.3)

    plt.tight_layout()
    # บันทึก plot ไปที่ check_signal folder (สร้างอัตโนมัติถ้าไม่มี)
    out_dir = Path(r"E:\raw_data\exp8(2026.4.29)\check_signal")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"quickcheck_{path.stem}.png"
    plt.savefig(str(out),dpi=130,bbox_inches='tight'); plt.close()
    print(f"\n  💾 บันทึก: {out}\n{'='*60}\n")

if __name__=="__main__":
    main()