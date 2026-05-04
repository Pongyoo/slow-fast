import numpy as np
import pandas as pd
import os

# path โฟลเดอร์
base_path = r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_processed_Qm\stepQm1_clean\data"

# โหลดไฟล์
A_meas = np.load(os.path.join(base_path, "A_meas.npy"))
t = np.load(os.path.join(base_path, "t.npy"))

# รวมเป็นตาราง
df = pd.DataFrame({
    "time_s": t,
    "A_meas": A_meas
})

# เซฟ CSV
out_path = os.path.join(base_path, "A_meas.csv")
df.to_csv(out_path, index=False)

print("Saved:", out_path)