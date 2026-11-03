import os
import pandas as pd
import numpy as np

base_dir = os.path.expanduser("~/cxr_project/data/nih")
master_csv = os.path.join(base_dir, "Data_Entry_2017.csv")
test_csv = os.path.join(base_dir, "nih_test_split_20k.csv")
output_10k_csv = os.path.join(base_dir, "nih_adapt_split_10k.csv")

# Protect test split patient IDs
test_df = pd.read_csv(test_csv)
test_patient_ids = set(test_df["Patient ID"].unique())

# Load master pool
df_master = pd.read_csv(master_csv)

# Filter frontal views and exclude test set patients
frontal_df = df_master[df_master["View Position"].isin(["PA", "AP"])].copy()
available_df = frontal_df[~frontal_df["Patient ID"].isin(test_patient_ids)].copy()

# Sample entire patient cohorts to prevent leakage
np.random.seed(42)
unique_patients = available_df["Patient ID"].unique()
np.random.shuffle(unique_patients)

selected_dfs = []
total_images = 0
target_count = 10000

for pid in unique_patients:
    patient_scans = available_df[available_df["Patient ID"] == pid]
    selected_dfs.append(patient_scans)
    total_images += len(patient_scans)
    if total_images >= target_count:
        break

adapt_10k_df = pd.concat(selected_dfs, ignore_index=True).iloc[:target_count].reset_index(drop=True)
adapt_10k_df.to_csv(output_10k_csv, index=False)

print(f"Generated: {output_10k_csv}")
print(f"Total scans: {len(adapt_10k_df)} across {adapt_10k_df['Patient ID'].nunique()} patients.")
print(f"Patient overlap with test set: {len(set(adapt_10k_df['Patient ID']).intersection(test_patient_ids))}")
