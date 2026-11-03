#!/usr/bin/env python3
"""
create_multi_scale_splits.py
Generates nested patient-disjoint adaptation splits (500, 1k, 2.5k, 5k, 10k)
strictly isolated from nih_test_split_20k.csv and verified against disk images.
"""

import os
import pandas as pd
import numpy as np

base_dir = os.path.expanduser("~/cxr_project/data/nih")
img_dir = os.path.join(base_dir, "images")
master_csv = os.path.join(base_dir, "Data_Entry_2017.csv")
test_csv = os.path.join(base_dir, "nih_test_split_20k.csv")

# 1. Protect Test Patients
test_df = pd.read_csv(test_csv)
test_patient_ids = set(test_df["Patient ID"].unique())

# 2. Check Disk for Physically Downloaded Files
print(f"Indexing physical files in {img_dir}...")
existing_files = set(os.listdir(img_dir))
print(f"Found {len(existing_files):,} images on disk.")

# 3. Filter Master Pool
df_master = pd.read_csv(master_csv)
frontal_df = df_master[df_master["View Position"].isin(["PA", "AP"])].copy()

# Keep ONLY images that are both frontal and physically present on disk
available_df = frontal_df[
    (~frontal_df["Patient ID"].isin(test_patient_ids)) &
    (frontal_df["Image Index"].isin(existing_files))
].copy()

print(f"Verified candidate pool: {len(available_df):,} images across {available_df['Patient ID'].nunique():,} patients.")

# 4. Shuffle Patients Once for Nested Subsets
np.random.seed(42)
unique_patients = available_df["Patient ID"].unique()
np.random.shuffle(unique_patients)

milestones = [500, 1000, 2500, 5000, 10000]
splits = {m: [] for m in milestones}

current_count = 0
selected_scans = []

for pid in unique_patients:
    patient_scans = available_df[available_df["Patient ID"] == pid]
    selected_scans.append(patient_scans)
    current_count += len(patient_scans)
    
    for m in milestones:
        if current_count >= m and len(splits[m]) == 0:
            df_m = pd.concat(selected_scans, ignore_index=True).iloc[:m].reset_index(drop=True)
            splits[m] = df_m

for m in milestones:
    if len(splits[m]) == 0:
        print(f"Warning: Not enough verified images to fill milestone {m}. Maximum collected was {current_count}.")
        continue
    out_path = os.path.join(base_dir, f"nih_adapt_split_{m}.csv")
    splits[m].to_csv(out_path, index=False)
    pids = splits[m]["Patient ID"].nunique()
    overlap = len(set(splits[m]["Patient ID"]).intersection(test_patient_ids))
    print(f"Split {m:>5} -> {len(splits[m]):>5} scans | {pids:>4} patients | Test Overlap: {overlap}")
