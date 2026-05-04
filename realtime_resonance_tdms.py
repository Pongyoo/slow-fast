"""
realtime_resonance_tdms.py
---------------------------
หา resonance frequency แบบ quasi-realtime
โดยอ่าน TDMS ที่ FlexLogger กำลัง record อยู่

workflow:
    1. กด Log ใน FlexLogger (บันทึกไปเลย)
    2. รันโค้ดนี้ใน Anaconda Prompt
    3. จูน frequency ตามค่าที่แสดง
    4. พอโอเคแล้ว Ctrl+C → กด Stop Log ใน FlexLogger
    5. ตัดช่วงจูนออกทีหลังใน preprocess

pip install nptdms scipy numpy
"""

import sys
import time
import os
import glob
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import butter, filtfilt, hilbert

# ══════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════
WATCH_DIR     = r"C:\Users\ploy\Desktop\UTHwithT\data"
TDMS_GROUP    = "Log"

FS_RAW        = 100_000
BPF_LO        = 15_000
BPF_HI        = 25_000
FILTER_ORD    = 4

READ_LAST_S   = 0.5       # อ่านแค่ 0.5 วินาทีสุดท้าย ต่อรอบ
UPDATE_EVERY  = 0.5       # อัปเดตทุก 0.5 วินาที
HISTORY_N     = 10        # เฉลี่ย N รอบล่าสุด
# ══════════════════════════════════════════════════════════════════

def butter_bpf(lo, hi, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lo/nyq, hi/nyq], btype='bandpass')
    return b, a

def get_dominant_freq(signal, fs, lo, hi):
    N = len(signal)
    if N < 100:
        return None
    win = np.hanning(N)
    fft_mag = np.abs(np.fft.rfft(signal * win))
    freqs   = np.fft.rfftfreq(N, d=1/fs)
    mask    = (freqs >= lo) & (freqs <= hi)
    if not np.any(mask):
        return None
    idx = np.argmax(fft_mag[mask])
    return float(freqs[mask][idx])

def get_phase_diff_deg(v_sig, i_sig):
    try:
        av = hilbert(v_sig)
        ai = hilbert(i_sig)
        pv = np.unwrap(np.angle(av))
        pi = np.unwrap(np.angle(ai))
        m  = int(len(pv) * 0.1)
        diff = np.degrees(np.mean(pv[m:-m] - pi[m:-m]))
        return ((diff + 180) % 360) - 180
    except:
        return None

def get_latest_tdms(watch_dir):
    """หา TDMS ไฟล์ที่ถูก modify ล่าสุด"""
    files = glob.glob(os.path.join(watch_dir, "*.tdms"))
    if not files:
        return None
    return max(files, key=os.path.getmtime)

def read_last_n_samples(tdms_path, n_samples, group, ch_v, ch_i):
    """อ่าน n samples สุดท้ายจาก TDMS"""
    try:
        from nptdms import TdmsFile
        with TdmsFile.open(tdms_path) as f:
            v = f[group][ch_v][:]
            i = f[group][ch_i][:]
        n = min(n_samples, len(v), len(i))
        return v[-n:].astype(np.float64), i[-n:].astype(np.float64)
    except Exception as e:
        return None, None

def main():
    b, a = butter_bpf(BPF_LO, BPF_HI, FS_RAW, FILTER_ORD)
    n_read = int(READ_LAST_S * FS_RAW)

    hist_freq  = []
    hist_phase = []
    last_file  = None

    print("=" * 60)
    print("  Live Resonance Finder (TDMS tail-read)")
    print("  กด Ctrl+C เพื่อหยุด")
    print("=" * 60)
    print(f"  Watch dir : {WATCH_DIR}")
    print(f"  อ่าน      : {READ_LAST_S}s สุดท้าย ทุก {UPDATE_EVERY}s")
    print("=" * 60)
    print()
    print("  รอ FlexLogger เริ่ม Log...")
    print()

    try:
        while True:
            tdms_path = get_latest_tdms(WATCH_DIR)

            if tdms_path is None:
                print("\r  ⏳ ยังไม่พบไฟล์ TDMS — กด Log ใน FlexLogger ก่อน", end="", flush=True)
                time.sleep(UPDATE_EVERY)
                continue

            if tdms_path != last_file:
                last_file = tdms_path
                hist_freq.clear()
                hist_phase.clear()
                fname = Path(tdms_path).name
                print(f"\n  📄 ไฟล์ใหม่: {fname}\n")

            # อ่าน samples สุดท้าย
            v_raw, i_raw = read_last_n_samples(
                tdms_path, n_read, TDMS_GROUP, "Voltage", "Current"
            )

            if v_raw is None or len(v_raw) < 1000:
                print("\r  ⏳ รอข้อมูลเพิ่ม...", end="", flush=True)
                time.sleep(UPDATE_EVERY)
                continue

            # DC remove + BPF
            v_raw -= v_raw.mean()
            i_raw -= i_raw.mean()
            v_f = filtfilt(b, a, v_raw)
            i_f = filtfilt(b, a, i_raw)

            # คำนวณ
            f_dom  = get_dominant_freq(i_f, FS_RAW, BPF_LO, BPF_HI)
            phase  = get_phase_diff_deg(v_f, i_f)
            i_rms  = float(np.sqrt(np.mean(i_f**2)))

            if f_dom:
                hist_freq.append(f_dom)
            if phase is not None:
                hist_phase.append(phase)
            if len(hist_freq)  > HISTORY_N: hist_freq.pop(0)
            if len(hist_phase) > HISTORY_N: hist_phase.pop(0)

            f_avg = np.mean(hist_freq)  if hist_freq  else 0
            p_avg = np.mean(hist_phase) if hist_phase else 0

            # Status
            ap = abs(p_avg)
            if ap < 5:
                status = "✅ RESONANCE!"
                hint   = "→ อยู่ที่นี่เลย! กด Stop Log ได้เลย"
            elif ap < 15:
                status = "🔶 ใกล้มาก"
                hint   = ("→ ลด frequency ลงนิด" if p_avg > 0 else "→ เพิ่ม frequency ขึ้นนิด")
            elif ap < 30:
                status = "🔸 ใกล้"
                hint   = ("→ ลด frequency ลง" if p_avg > 0 else "→ เพิ่ม frequency ขึ้น")
            else:
                status = "❌ ห่าง"
                hint   = ("→ ลด frequency ลงมาก" if p_avg > 0 else "→ เพิ่ม frequency ขึ้นมาก")

            os.system('cls')
            print("=" * 60)
            print("  Live Resonance Finder  |  Ctrl+C เพื่อหยุด")
            print("=" * 60)
            print(f"  ไฟล์       : {Path(tdms_path).name}")
            print(f"  f_dominant : {f_dom:>10.1f} Hz" if f_dom else "  f_dominant :        N/A")
            print(f"  f_avg({HISTORY_N})  : {f_avg:>10.1f} Hz  ← ใช้ค่านี้จูน")
            print(f"  Phase(V,I) : {p_avg:>+10.1f}°   {status}")
            print(f"  I_rms      : {i_rms:>10.5f} A")
            print()
            print(f"  {hint}")
            print("=" * 60)

            time.sleep(UPDATE_EVERY)

    except KeyboardInterrupt:
        print("\n\n  หยุดแล้ว")
        if hist_freq:
            print(f"  f_resonance ล่าสุด : {np.mean(hist_freq):.1f} Hz")
        print()

if __name__ == "__main__":
    main()