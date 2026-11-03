#!/usr/bin/env python3
"""
benchmark_domains.py
Evaluates CheXpert DenseNet-121 on in-domain (CheXpert) vs. out-of-domain (NIH-14).
Includes AUROC, AUPRC, Accuracy (thresh=0.5), and Balanced Accuracy.
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchxrayvision as xrv
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
	roc_curve
)
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate In-Domain vs Foreign Domain Performance with Accuracy")
    parser.add_argument("--chexpert_img_dir", type=str, 
                        default=os.path.expanduser("~/cxr_project/data/chexpert/CheXpert-v1.0-small"),
                        help="Path containing CheXpert images")
    parser.add_argument("--chexpert_csv", type=str, 
                        default=os.path.expanduser("~/cxr_project/data/chexpert/CheXpert-v1.0-small/valid.csv"),
                        help="Path to CheXpert validation CSV")
    parser.add_argument("--nih_img_dir", type=str, 
                        default=os.path.expanduser("~/cxr_project/data/nih/images"),
                        help="Path containing NIH-14 images")
    parser.add_argument("--nih_csv", type=str, 
                        default=os.path.expanduser("~/cxr_project/data/nih/nih_test_split_20k.csv"),
                        help="Path to NIH-14 test CSV")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size (32 recommended for Quadro RTX 6000)")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="Number of DataLoader workers")
    return parser.parse_args()


def run_dataset_inference(model, dataset, eval_pathologies, batch_size=32, num_workers=8, device="cuda"):
    """
    Runs forward inference and returns ground truth and predicted probabilities
    strictly aligned to eval_pathologies.
    """
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    model_indices = [model.pathologies.index(p) for p in eval_pathologies]
    dataset_indices = [dataset.pathologies.index(p) for p in eval_pathologies]

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference Pass"):
            imgs = batch["img"].to(device, non_blocking=True)
            targets = batch["lab"]

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(imgs)
                probs = torch.sigmoid(logits)

            all_preds.append(probs[:, model_indices].detach().cpu().numpy())
            all_targets.append(targets[:, dataset_indices].detach().cpu().numpy())

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)

    return y_pred, y_true


def calculate_metrics(y_true, y_pred, pathologies, threshold=0.5):
    """
    Computes per-class and macro metrics, including Youden-calibrated Balanced Accuracy.
    """
    metrics = {}
    aurocs, auprcs, accs, bal_accs, cal_bal_accs, opt_thresholds = [], [], [], [], [], []

    for idx, path in enumerate(pathologies):
        true_col = y_true[:, idx]
        pred_col = y_pred[:, idx]

        # Ignore unannotated (-1 or NaN)
        valid_mask = (~np.isnan(true_col)) & (true_col >= 0)
        clean_true = true_col[valid_mask]
        clean_pred = pred_col[valid_mask]

        clean_true = (clean_true > 0.5).astype(np.int32)
        binary_pred_default = (clean_pred >= threshold).astype(np.int32)

        if len(np.unique(clean_true)) < 2:
            metrics[path] = {
                "AUROC": np.nan, "AUPRC": np.nan, 
                "Accuracy": np.nan, "Balanced_Acc": np.nan,
                "Optimal_Tau": np.nan, "Calibrated_BAcc": np.nan,
                "Prevalence": 0.0
            }
            continue

        auroc = roc_auc_score(clean_true, clean_pred)
        auprc = average_precision_score(clean_true, clean_pred)
        acc = accuracy_score(clean_true, binary_pred_default)
        bal_acc = balanced_accuracy_score(clean_true, binary_pred_default)

        # 1. Compute ROC curve
        fpr, tpr, thresholds = roc_curve(clean_true, clean_pred)

        # 2. Youden's J statistic = TPR - FPR
        j_scores = tpr - fpr
        best_idx = np.argmax(j_scores)
        best_tau = float(thresholds[best_idx])

        # 3. Re-evaluate with calibrated threshold
        binary_pred_calibrated = (clean_pred >= best_tau).astype(np.int32)
        cal_bal_acc = balanced_accuracy_score(clean_true, binary_pred_calibrated)

        metrics[path] = {
            "AUROC": auroc,
            "AUPRC": auprc,
            "Accuracy": acc,
            "Balanced_Acc": bal_acc,
            "Optimal_Tau": best_tau,
            "Calibrated_BAcc": cal_bal_acc,
            "Prevalence": np.mean(clean_true) * 100.0
        }

        aurocs.append(auroc)
        auprcs.append(auprc)
        accs.append(acc)
        bal_accs.append(bal_acc)
        cal_bal_accs.append(cal_bal_acc)
        opt_thresholds.append(best_tau)

    macro = {
        "AUROC": np.nanmean(aurocs),
        "AUPRC": np.nanmean(auprcs),
        "Accuracy": np.nanmean(accs),
        "Balanced_Acc": np.nanmean(bal_accs),
        "Optimal_Tau": np.nanmean(opt_thresholds),
        "Calibrated_BAcc": np.nanmean(cal_bal_accs),
        "Prevalence": np.nan
    }
    metrics["Macro Average"] = macro
    return metrics


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(0)} (VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB)")

    eval_pathologies = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion"]

    print("Loading pretrained DenseNet-121 (weights: densenet121-res224-chex)...")
    model = xrv.models.DenseNet(weights="densenet121-res224-chex").to(device)
    model.eval()

    transform = transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(224)
    ])

    # 1. Source Domain
    print("\n[1/2] Loading Source Domain: CheXpert...")
    chexpert_dataset = xrv.datasets.CheX_Dataset(
        imgpath=args.chexpert_img_dir,
        csvpath=args.chexpert_csv,
        transform=transform,
        views=["PA", "AP"],
        unique_patients=False
    )
    print(f"Loaded {len(chexpert_dataset)} CheXpert scans.")
    chex_pred, chex_true = run_dataset_inference(
        model, chexpert_dataset, eval_pathologies, args.batch_size, args.num_workers, device
    )
    chex_metrics = calculate_metrics(chex_true, chex_pred, eval_pathologies)

    # 2. Target Domain
    print("\n[2/2] Loading Foreign Target Domain: NIH ChestX-ray14...")
    nih_dataset = xrv.datasets.NIH_Dataset(
        imgpath=args.nih_img_dir,
        csvpath=args.nih_csv,
        transform=transform,
        views=["PA", "AP"],
        unique_patients=False
    )
    print(f"Loaded {len(nih_dataset)} NIH scans.")
    nih_pred, nih_true = run_dataset_inference(
        model, nih_dataset, eval_pathologies, args.batch_size, args.num_workers, device
    )
    nih_metrics = calculate_metrics(nih_true, nih_pred, eval_pathologies)

    # 3. Print AUROC & AUPRC Table
    print("\n" + "=" * 90)
    print("DOMAIN TRANSFER SUMMARY (DISCRIMINATION): AUROC & AUPRC")
    print("=" * 90)
    print(f"{'Pathology':<16} | {'Src AUC':<9} {'Tgt AUC':<9} {'Δ AUC':<9} | {'Src PRC':<9} {'Tgt PRC':<9} {'Δ PRC':<9}")
    print("-" * 90)
    for path in eval_pathologies + ["Macro Average"]:
        s_auc = chex_metrics[path]["AUROC"]
        t_auc = nih_metrics[path]["AUROC"]
        d_auc = t_auc - s_auc

        s_prc = chex_metrics[path]["AUPRC"]
        t_prc = nih_metrics[path]["AUPRC"]
        d_prc = t_prc - s_prc

        print(f"{path:<16} | {s_auc:<9.4f} {t_auc:<9.4f} {d_auc:<+9.4f} | {s_prc:<9.4f} {t_prc:<9.4f} {d_prc:<+9.4f}")

    # 4. Print Calibrated Balanced Accuracy Table
    print("\n" + "=" * 90)
    print("CALIBRATED CLASSIFICATION METRICS (YOUDEN'S J THRESHOLD)")
    print("=" * 90)
    print(f"{'Pathology':<16} | {'Src Tau':<8} {'Tgt Tau':<8} | {'Src BAcc':<9} {'Tgt BAcc':<9} {'Δ BAcc':<9}")
    print("-" * 90)
    for path in eval_pathologies + ["Macro Average"]:
        s_tau = chex_metrics[path]["Optimal_Tau"]
        t_tau = nih_metrics[path]["Optimal_Tau"]
        s_bacc = chex_metrics[path]["Calibrated_BAcc"]
        t_bacc = nih_metrics[path]["Calibrated_BAcc"]
        d_bacc = t_bacc - s_bacc

        print(f"{path:<16} | {s_tau:<8.4f} {t_tau:<8.4f} | {s_bacc:<9.4f} {t_bacc:<9.4f} {d_bacc:<+9.4f}")
    print("=" * 90)

    # Persist summary CSV
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv("zero_shot_domain_gap_baseline.csv", index=False)
    print("\nSaved comprehensive transfer delta results to 'zero_shot_domain_gap_baseline.csv'.")


if __name__ == "__main__":
    main()
