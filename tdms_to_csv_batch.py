# ============================================================
# tdms_to_csv_batch.py
# แปลง TDMS → CSV ทีเดียวทุกไฟล์ที่เลือกไว้
# Output format เหมือนกับที่ phase0_batch.py ใช้อยู่
# ============================================================

import os
import numpy as np
import pandas as pd
from nptdms import TdmsFile

# ================= CONFIG =================
TDMS_DIR = r"C:\Users\ploy\Desktop\UTHwithT\data"
OUT_DIR  = r"E:\raw_data\exp8(2026.4.29)"

GROUP_NAME = "Log"
FS = 100_000.0

# ไฟล์ที่จะแปลง — เฉพาะที่ผ่าน quality check
TDMS_FILES = [
    #"1.5_fix17.97_exp8.2.tdms",
    #"1.5_fix17.8_exp8.3.tdms",
    "1.5_fix17.70_exp8.3.tdms",
    "2.5_fix17.15_exp8.2.tdms",
    
    #"2_fix17.69_exp8.1.tdms",
    #"2_fix17.49_exp8.2.tdms",
    
    #"2.5_fix17.30_exp8.2.tdms",
    "3_fix16.95_exp8.2.tdms",
    #"3_fix17.29_exp8.3.tdms",
]
# ==========================================

os.makedirs(OUT_DIR, exist_ok=True)

print(f"\n{'='*60}")
print(f"  TDMS → CSV Batch Converter  |  exp8")
print(f"  Input dir : {TDMS_DIR}")
print(f"  Output dir: {OUT_DIR}")
print(f"  Files     : {len(TDMS_FILES)}")
print(f"{'='*60}\n")

success = []
failed  = []

for fname in TDMS_FILES:
    tdms_path = os.path.join(TDMS_DIR, fname)
    csv_name  = fname.replace(".tdms", ".csv")
    out_csv   = os.path.join(OUT_DIR, csv_name)

    print(f"[{fname}]")

    if not os.path.exists(tdms_path):
        print(f"  ❌ ไม่พบไฟล์: {tdms_path}")
        failed.append(fname)
        continue

    try:
        tdms  = TdmsFile.read(tdms_path)
        group = tdms[GROUP_NAME]

        current      = group["Current"][:]
        displacement = group["Displacement"][:]
        pzt          = group["PZT"][:]
        room_temp    = group["Room_temp"][:]
        tool_temp    = group["Tool_temp"][:]
        voltage      = group["Voltage"][:]

        N        = len(current)
        time_sec = np.arange(N, dtype=np.float64) / FS

        df = pd.DataFrame({
            "Time"        : time_sec.astype(np.float32),
            "Current"     : current.astype(np.float32),
            "Displacement": displacement.astype(np.float32),
            "PZT"         : pzt.astype(np.float32),
            "Room_temp"   : room_temp.astype(np.float32),
            "Tool_temp"   : tool_temp.astype(np.float32),
            "Voltage"     : voltage.astype(np.float32),
        })

        df.to_csv(out_csv, index=False)
        dur = N / FS
        print(f"  ✅ {N:,} samples  ({dur:.1f}s)  → {out_csv}")
        success.append(csv_name)

    except Exception as e:
        print(f"  ❌ Error: {e}")
        failed.append(fname)

print(f"\n{'='*60}")
print(f"  สรุป: ✅ {len(success)} ไฟล์  ❌ {len(failed)} ไฟล์")
if failed:
    print(f"  Failed:")
    for f in failed:
        print(f"    - {f}")
print(f"{'='*60}\n")