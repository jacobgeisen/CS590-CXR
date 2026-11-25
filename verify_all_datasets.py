#!/usr/bin/env python3
"""
verify_all_datasets.py
Pre-flight check verifying NIH, PadChest, and CheXpert directories, split CSVs,
zero patient leakage, torchxrayvision dataset instantiation, and CUDA readiness.
"""

import os
import sys
import pandas as pd
import numpy as np
import torch
import torchvision.transforms as transforms
import torchxrayvision as xrv

BASE_DATA = os.path.expanduser("~/cxr_project/data")
SIZES = [500, 1000, 2500, 5000, 10000, 25000, 50000]
EVAL_PATHOLOGIES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion"]

transform = transforms.Compose([
    xrv.datasets.XRayCenterCrop(),
    xrv.datasets.XRayResizer(224)
])

errors = []

def log_pass(msg):
    print(f"  [PASS] {msg}")

def log_fail(msg):
    print(f"  [FAIL] {msg}")
    errors.append(msg)

def verify_splits(domain_name, csv_dir, prefix, pid_col):
    print(f"\n=== Verifying {domain_name} Splits & Leakage ===")
    test_csv = os.path.join(csv_dir, f"{prefix}_test_split_20k.csv")
    if not os.path.exists(test_csv):
        log_fail(f"Missing test CSV: {test_csv}")
        return None

    test_df = pd.read_csv(test_csv, low_memory=False)
    test_pids = set(test_df[pid_col].astype(str).unique())
    log_pass(f"Test split: {len(test_df):,} rows | {len(test_pids):,} unique patients")

    prev_ids = set()
    for s in SIZES:
        split_csv = os.path.join(csv_dir, f"{prefix}_adapt_split_{s}.csv")
        if not os.path.exists(split_csv):
            log_fail(f"Missing adaptation CSV: {split_csv}")
            continue
        df = pd.read_csv(split_csv, low_memory=False)
        pids = set(df[pid_col].astype(str).unique())
        overlap = len(pids.intersection(test_pids))
        is_nested = prev_ids.issubset(pids)
        prev_ids = pids

        if len(df) != s or overlap != 0 or not is_nested:
            log_fail(
                f"Split {s:>5}: rows={len(df)} (expected {s}), "
                f"test_overlap={overlap}, nested={is_nested}"
            )
        else:
            log_pass(f"Split {s:>5}: {len(df):,} rows | {len(pids):,} patients | overlap=0 | nested=True")

    return test_csv

def test_xrv_loader(name, ds_builder):
    print(f"\n=== Testing torchxrayvision Loader: {name} ===")
    try:
        ds = ds_builder()
        missing_paths = [p for p in EVAL_PATHOLOGIES if p not in ds.pathologies]
        if missing_paths:
            log_fail(f"{name}: Missing target pathologies {missing_paths}")
            return

        sample = ds[0]
        img = sample["img"]
        lab = sample["lab"]
        target_idx = [ds.pathologies.index(p) for p in EVAL_PATHOLOGIES]
        target_labs = lab[target_idx]

        if img.shape != (1, 224, 224) or np.isnan(img).any():
            log_fail(f"{name}: Unexpected image shape {img.shape} or NaNs in image tensor")
            return

        log_pass(
            f"{name}: Loaded {len(ds):,} valid samples | "
            f"img shape={tuple(img.shape)} range=[{img.min():.1f}, {img.max():.1f}] | "
            f"5-target labels={target_labs.tolist()}"
        )
    except Exception as e:
        log_fail(f"{name}: Loader raised exception -> {e}")

def main():
    print("=" * 72)
    print("PRE-FLIGHT DATASET & ENVIRONMENT VERIFICATION")
    print("=" * 72)

    # 1. GPU Check
    print("\n=== Checking PyTorch & CUDA ===")
    if torch.cuda.is_available():
        log_pass(f"CUDA ready: {torch.cuda.get_device_name(0)}")
    else:
        log_fail("CUDA is NOT available")

    # 2. NIH Splits & Loader
    nih_dir = os.path.join(BASE_DATA, "nih")
    nih_img_dir = os.path.join(nih_dir, "images")
    nih_test = verify_splits("NIH", nih_dir, "nih", "Patient ID")
    if nih_test and os.path.isdir(nih_img_dir):
        test_xrv_loader(
            "NIH Test (20k)",
            lambda: xrv.datasets.NIH_Dataset(
                imgpath=nih_img_dir, csvpath=nih_test, transform=transform,
                views=["PA", "AP"], unique_patients=False
            )
        )

    # 3. PadChest Splits & Loader
    pc_dir = os.path.join(BASE_DATA, "padchest")
    pc_img_dir = os.path.join(pc_dir, "images")
    pc_test = verify_splits("PadChest", pc_dir, "padchest", "PatientID")
    if pc_test and os.path.isdir(pc_img_dir):
        test_xrv_loader(
            "PadChest Test (20k)",
            lambda: xrv.datasets.PC_Dataset(
                imgpath=pc_img_dir, csvpath=pc_test, transform=transform,
                views=["PA", "AP"], unique_patients=False
            )
        )

    # 4. CheXpert Validation Loader
    chex_root = os.path.join(BASE_DATA, "chexpert")
    chex_csv = os.path.join(chex_root, "CheXpert-v1.0-small", "valid.csv")
    if not os.path.exists(chex_csv):
        chex_csv = os.path.join(chex_root, "valid.csv")

    if os.path.exists(chex_csv):
        # Auto-detect whether Path column includes 'CheXpert-v1.0-small/' prefix
        first_path = str(pd.read_csv(chex_csv, nrows=1)["Path"].iloc[0])
        chex_imgpath = chex_root if first_path.startswith("CheXpert-v1.0-small") else os.path.dirname(chex_csv)
        test_xrv_loader(
            "CheXpert Validation",
            lambda: xrv.datasets.CheX_Dataset(
                imgpath=chex_imgpath, csvpath=chex_csv, transform=transform,
                views=["PA", "AP"], unique_patients=False
            )
        )
    else:
        log_fail(f"Missing CheXpert valid.csv under {chex_root}")

    # Final Verdict
    print("\n" + "=" * 72)
    if errors:
        print(f"VERIFICATION FAILED ({len(errors)} issue(s) found):")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)
    else:
        print("ALL CHECKS PASSED! Datasets, splits, loaders, and GPU are ready for the full run.")
    print("=" * 72)

if __name__ == "__main__":
    main()
