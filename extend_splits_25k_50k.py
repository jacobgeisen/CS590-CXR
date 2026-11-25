#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np

base_dir = os.path.expanduser("~/cxr_project/data/nih")
img_dir = os.path.join(base_dir, "images")
master_csv = os.path.join(base_dir, "Data_Entry_2017.csv")
test_csv = os.path.join(base_dir, "nih_test_split_20k.csv")
split_10k_csv = os.path.join(base_dir, "nih_adapt_split_10000.csv")

# 1. Load existing test set and 10k adaptation set
test_df = pd.read_csv(test_csv)
split_10k_df = pd.read_csv(split_10k_csv)

test_patient_ids = set(test_df["Patient ID"].unique())
existing_10k_pids = set(split_10k_df["Patient ID"].unique())

# 2. Index disk images
existing_files = set(os.listdir(img_dir))
print(f"Found {len(existing_files):,} images on disk.")

# 3. Filter master pool to frontal (PA/AP), on-disk, non-test, non-10k patients
df_master = pd.read_csv(master_csv)
frontal_df = df_master[df_master["View Position"].isin(["PA", "AP"])].copy()

remaining_df = frontal_df[
    (~frontal_df["Patient ID"].isin(test_patient_ids)) &
    (~frontal_df["Patient ID"].isin(existing_10k_pids)) &
    (frontal_df["Image Index"].isin(existing_files))
].copy()

print(f"Remaining frontal candidate pool: {len(remaining_df):,} images across {remaining_df['Patient ID'].nunique():,} new patients.")

# 4. Shuffle remaining patients deterministically
np.random.seed(42)
new_patients = remaining_df["Patient ID"].unique()
np.random.shuffle(new_patients)

patient_groups = dict(tuple(remaining_df.groupby("Patient ID")))
selected_scans = [split_10k_df]
current_count = len(split_10k_df)

milestones = [25000, 50000]
splits = {}

for pid in new_patients:
    patient_scans = patient_groups[pid]
    selected_scans.append(patient_scans)
    current_count += len(patient_scans)

    for m in milestones:
        if current_count >= m and m not in splits:
            splits[m] = pd.concat(selected_scans, ignore_index=True).iloc[:m].reset_index(drop=True)

    if len(splits) == len(milestones):
        break

# 5. Save and verify zero test leakage
for m in milestones:
    if m not in splits:
        print(f"Warning: Could only collect {current_count:,} total images (short of {m:,}).")
        continue
    out_path = os.path.join(base_dir, f"nih_adapt_split_{m}.csv")
    splits[m].to_csv(out_path, index=False)
    pids = splits[m]["Patient ID"].nunique()
    overlap = len(set(splits[m]["Patient ID"]).intersection(test_patient_ids))
    print(f"Split {m:>5} -> {len(splits[m]):>5} scans | {pids:>5} patients | Test Overlap: {overlap}")
