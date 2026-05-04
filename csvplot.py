import pandas as pd
import matplotlib.pyplot as plt
import os

base_path = r"E:\raw_data\exp5(2026.3.27)\1.5_fix18.0_processed_Qm\stepQm1_clean\data"

# โหลด CSV
df = pd.read_csv(os.path.join(base_path, "A_meas.csv"))

# plot
plt.figure()
plt.plot(df["time_s"], df["A_meas"])
plt.xlabel("Time (s)")
plt.ylabel("A_meas (µm)")
plt.title("A_meas from CSV")
plt.grid()

plt.show()