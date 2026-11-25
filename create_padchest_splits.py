#!/usr/bin/env python3
"""
create_padchest_splits.py
Generates patient-disjoint PadChest test (20k) and nested adaptation splits
(500, 1000, 2500, 5000, 10000, 25000, 50000) for PA/AP frontal views.
"""

import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/cxr_project/data/padchest")
IMG_DIR = os.path.join(BASE_DIR, "images")
MASTER_CSV = os.path.join(BASE_DIR, "PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv")

TEST_TARGET = 20000
MILESTONES = [500, 1000, 2500, 5000, 10000, 25000, 50000]


def main():
    existing_files = set(os.listdir(IMG_DIR))
    print(f"Found {len(existing_files):,} image files in {IMG_DIR}")

    df = pd.read_csv(MASTER_CSV, low_memory=False)
    print(f"Loaded master CSV: {len(df):,} rows")

    # Filter to frontal PA/AP projections with valid Labels, PatientID, and on-disk image file
    frontal_df = df[
        (df["Projection"].isin(["PA", "AP"])) &
        (df["ImageID"].isin(existing_files)) &
        (df["Labels"].notna()) &
        (df["PatientID"].notna())
    ].copy()

    frontal_df["PatientID"] = frontal_df["PatientID"].astype(str)
    print(
        f"Valid frontal (PA/AP) pool on disk: {len(frontal_df):,} scans "
        f"across {frontal_df['PatientID'].nunique():,} unique patients"
    )

    # Shuffle patients deterministically
    np.random.seed(42)
    unique_pids = frontal_df["PatientID"].unique()
    np.random.shuffle(unique_pids)

    patient_groups = dict(tuple(frontal_df.groupby("PatientID")))

    # 1. Carve out patient-disjoint 20k test split first
    test_chunks = []
    test_count = 0
    test_pids = set()

    for pid in unique_pids:
        grp = patient_groups[pid]
        test_chunks.append(grp)
        test_pids.add(pid)
        test_count += len(grp)
        if test_count >= TEST_TARGET:
            break

    test_df = pd.concat(test_chunks, ignore_index=True).iloc[:TEST_TARGET].reset_index(drop=True)
    test_out = os.path.join(BASE_DIR, "padchest_test_split_20k.csv")
    test_df.to_csv(test_out, index=False)
    print(
        f"\nSaved Test Split  -> {len(test_df):>5} scans | "
        f"{test_df['PatientID'].nunique():>5} patients | {test_out}"
    )

    # 2. Build nested patient-disjoint adaptation splits from remaining patients
    remaining_pids = [pid for pid in unique_pids if pid not in test_pids]
    adapt_chunks = []
    current_count = 0
    splits = {}

    for pid in remaining_pids:
        grp = patient_groups[pid]
        adapt_chunks.append(grp)
        current_count += len(grp)

        for m in MILESTONES:
            if current_count >= m and m not in splits:
                splits[m] = pd.concat(adapt_chunks, ignore_index=True).iloc[:m].reset_index(drop=True)

        if len(splits) == len(MILESTONES):
            break

    print("\n--- Adaptation Splits Summary ---")
    for m in MILESTONES:
        if m not in splits:
            print(f"WARNING: Only collected {current_count:,} scans (short of {m:,}).")
            continue
        split_df = splits[m]
        overlap = len(set(split_df["PatientID"]).intersection(test_pids))
        out_path = os.path.join(BASE_DIR, f"padchest_adapt_split_{m}.csv")
        split_df.to_csv(out_path, index=False)
        print(
            f"Split {m:>5} -> {len(split_df):>5} scans | "
            f"{split_df['PatientID'].nunique():>5} patients | Test Overlap: {overlap}"
        )


if __name__ == "__main__":
    main()
