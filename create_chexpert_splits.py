import os
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

chex_dir = os.path.expanduser("~/cxr_project/data/chexpert")
train_csv_path = os.path.join(chex_dir, "train.csv")

print(f"Loading {train_csv_path}...")
df = pd.read_csv(train_csv_path)

# Keep only Frontal views (PA/AP), matching NIH and PadChest splits
frontal_df = df[df["Frontal/Lateral"] == "Frontal"].copy().reset_index(drop=True)

# Extract patient_id from Path (e.g., CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg)
patient_ids = frontal_df["Path"].apply(
    lambda p: re.search(r"(patient\d+)", str(p)).group(1)
)
frontal_df["_patient_id"] = patient_ids

# Verify that Path resolves cleanly on disk (handles whether prefix is CheXpert-v1.0-small/train/... or train/...)
sample_rel = frontal_df["Path"].iloc[0]
if not os.path.exists(os.path.join(chex_dir, sample_rel)):
    # Strip leading 'CheXpert-v1.0-small/' if images are extracted directly into data/chexpert/train/
    stripped_rel = re.sub(r"^CheXpert-v1\.0-small/", "", sample_rel)
    if os.path.exists(os.path.join(chex_dir, stripped_rel)):
        print("Normalizing Path prefix to match local directory layout (train/patient...)...")
        frontal_df["Path"] = frontal_df["Path"].apply(
            lambda p: re.sub(r"^CheXpert-v1\.0-small/", "", str(p))
        )
    else:
        print(f"Warning: sample path check did not match {chex_dir}; keeping original Path strings.")

orig_cols = list(df.columns)
print(f"Total Frontal scans: {len(frontal_df):,} across {frontal_df['_patient_id'].nunique():,} unique patients")

# 1. Carve out a patient-disjoint 20,000-image held-out test set first (matching nih_test_split_20k.csv)
rng = np.random.RandomState(42)
all_patients = frontal_df["_patient_id"].unique()
rng.shuffle(all_patients)

patient_sizes = frontal_df.groupby("_patient_id").size().reindex(all_patients)
cum_sizes = patient_sizes.cumsum()

test_cutoff = np.searchsorted(cum_sizes.values, 20000) + 1
test_patients = set(all_patients[:test_cutoff])
test_df = frontal_df[frontal_df["_patient_id"].isin(test_patients)].iloc[:20000].copy()

pool_patients = all_patients[test_cutoff:]
pool_df = frontal_df[frontal_df["_patient_id"].isin(set(pool_patients))].copy().reset_index(drop=True)

assert set(test_df["_patient_id"]).isdisjoint(set(pool_df["_patient_id"])), "Patient leak between test and pool!"

test_out = os.path.join(chex_dir, "chexpert_test_split_20k.csv")
test_df[orig_cols].to_csv(test_out, index=False)
print(f"Saved patient-disjoint test split ({len(test_df):,} scans, {test_df['_patient_id'].nunique():,} pts) -> {test_out}\n")

# 2. Generate nested patient-disjoint adaptation splits matching [500, 1000, 2500, 5000, 10000, 25000, 50000]
cohort_sizes = [500, 1000, 2500, 5000, 10000, 25000, 50000]
pool_patient_sizes = pool_df.groupby("_patient_id").size().reindex(pool_patients)
pool_cum_sizes = pool_patient_sizes.cumsum()

for size in cohort_sizes:
    cutoff = np.searchsorted(pool_cum_sizes.values, size) + 1
    selected_pts = set(pool_patients[:cutoff])
    cohort_df = pool_df[pool_df["_patient_id"].isin(selected_pts)].iloc[:size].copy()

    assert set(cohort_df["_patient_id"]).isdisjoint(set(test_df["_patient_id"])), "Patient leak with test set!"

    out_path = os.path.join(chex_dir, f"chexpert_adapt_split_{size}.csv")
    cohort_df[orig_cols].to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(cohort_df):,} scans across {cohort_df['_patient_id'].nunique():,} unique patients)")

print("\nDone! All CheXpert splits match the native train.csv schema and NIH/PadChest naming convention.")
