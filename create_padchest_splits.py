#!/usr/bin/env python3
"""
create_padchest_splits.py
Generates patient-disjoint 10k adaptation and 20k test splits for PadChest.
Ensures:
  1. Frontal projection filtering (PA / AP).
  2. Physical file verification against disk.
  3. Zero patient overlap between 10k adapt and 20k test splits.
"""

import os
import argparse
import pandas as pd
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser(description="Create PadChest Adaptation and Test Splits")
    parser.add_argument("--padchest_csv", type=str,
                        default=os.path.expanduser("~/cxr_project/data/padchest/PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv"))
    parser.add_argument("--padchest_img_dir", type=str,
                        default=os.path.expanduser("~/cxr_project/data/padchest/images"))
    parser.add_argument("--output_dir", type=str,
                        default=os.path.expanduser("~/cxr_project/data/padchest"))
    parser.add_argument("--adapt_count", type=int, default=10000)
    parser.add_argument("--test_count", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def main():
    args = parse_args()
    print(f"Loading master PadChest CSV: {args.padchest_csv}")
    df = pd.read_csv(args.padchest_csv, low_memory=False)
    print(f"Total raw records in master CSV: {len(df):,}")

    # 1. Filter Frontal Projections (PA and AP variants)
    frontal_views = ["PA", "AP", "AP_horizontal"]
    df_frontal = df[df["Projection"].isin(frontal_views)].copy()
    print(f"Frontal projection records: {len(df_frontal):,}")

    # 2. Verify Physical File Existence on Disk
    print(f"Verifying image file existence in: {args.padchest_img_dir}...")
    existing_files = set(os.listdir(args.padchest_img_dir))
    
    df_available = df_frontal[df_frontal["ImageID"].isin(existing_files)].copy()
    print(f"Images verified on disk: {len(df_available):,} across {df_available['PatientID'].nunique():,} patients")

    total_needed = args.adapt_count + args.test_count
    if len(df_available) < total_needed:
        raise ValueError(
            f"Not enough verified frontal images! Needed {total_needed:,}, but only found {len(df_available):,} on disk."
        )

    # 3. Patient-Disjoint Sampling
    np.random.seed(args.seed)
    unique_patients = df_available["PatientID"].unique()
    np.random.shuffle(unique_patients)

    test_dfs, adapt_dfs = [], []
    test_count, adapt_count = 0, 0
    test_patient_set = set()

    for pid in unique_patients:
        patient_scans = df_available[df_available["PatientID"] == pid]
        if test_count < args.test_count:
            test_dfs.append(patient_scans)
            test_count += len(patient_scans)
            test_patient_set.add(pid)
        elif adapt_count < args.adapt_count:
            adapt_dfs.append(patient_scans)
            adapt_count += len(patient_scans)
        else:
            break

    df_test = pd.concat(test_dfs, ignore_index=True).iloc[:args.test_count].reset_index(drop=True)
    df_adapt = pd.concat(adapt_dfs, ignore_index=True).iloc[:args.adapt_count].reset_index(drop=True)

    # 4. Strict Overlap Audit
    final_test_patients = set(df_test["PatientID"].unique())
    final_adapt_patients = set(df_adapt["PatientID"].unique())
    patient_overlap = final_test_patients.intersection(final_adapt_patients)

    print("\n" + "=" * 60)
    print("PADCHEST SPLIT SUMMARY")
    print("=" * 60)
    print(f"Adaptation Split: {len(df_adapt):,} scans ({len(final_adapt_patients):,} patients)")
    print(f"Test Split:       {len(df_test):,} scans ({len(final_test_patients):,} patients)")
    print(f"Patient Overlap:  {len(patient_overlap)} (Must be 0)")
    assert len(patient_overlap) == 0, "CRITICAL ERROR: Patient leakage detected between Adapt and Test sets!"

    # 5. Save Outputs
    os.makedirs(args.output_dir, exist_ok=True)
    adapt_path = os.path.join(args.output_dir, "pc_adapt_split_10k.csv")
    test_path = os.path.join(args.output_dir, "pc_test_split_20k.csv")

    df_adapt.to_csv(adapt_path, index=False)
    df_test.to_csv(test_path, index=False)

    print(f"\nSaved Adaptation Split -> {adapt_path}")
    print(f"Saved Test Split       -> {test_path}")

if __name__ == "__main__":
    main()
