#!/usr/bin/env python3
"""
train_linear_probe.py
Evaluates linear probing on DenseNet-121 using target domain adaptation split (5k NIH scans).
Freezes the entire backbone, applies class-weighted BCE loss with 2D element masking,
tracks validation AUROC, and tests against the held-out 20k NIH test split.
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchxrayvision as xrv
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, roc_curve
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="DenseNet-121 Linear Probing Pipeline")
    parser.add_argument("--nih_img_dir", type=str,
                        default=os.path.expanduser("~/cxr_project/data/nih/images"))
    parser.add_argument("--adapt_csv", type=str,
                        default=os.path.expanduser("~/cxr_project/data/nih/nih_adapt_split_5k.csv"))
    parser.add_argument("--test_csv", type=str,
                        default=os.path.expanduser("~/cxr_project/data/nih/nih_test_split_20k.csv"))
    parser.add_argument("--checkpoint_dir", type=str,
                        default=os.path.expanduser("~/cxr_project/checkpoints/linear_probe"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=8)
    return parser.parse_args()


class DenseNetLinearProbe(nn.Module):
    """
    Freezes all feature extraction layers and exposes a 5-class linear projection head.
    """
    def __init__(self, base_model, eval_pathologies):
        super().__init__()
        self.features = base_model.features
        # Freeze backbone parameters entirely
        for param in self.features.parameters():
            param.requires_grad = False
            
        in_features = base_model.classifier.in_features
        self.classifier = nn.Linear(in_features, len(eval_pathologies))

    def forward(self, x):
        features = self.features(x)
        out = nn.functional.relu(features, inplace=False)
        out = nn.functional.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        return self.classifier(out)


def run_evaluation(model, dataset, eval_pathologies, batch_size=32, num_workers=8, device="cuda"):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    dataset_indices = [dataset.pathologies.index(p) for p in eval_pathologies]

    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference Pass", leave=False):
            imgs = batch["img"].to(device, non_blocking=True)
            targets = batch["lab"]

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(imgs)
                probs = torch.sigmoid(logits)

            all_preds.append(probs.detach().cpu().numpy())
            all_targets.append(targets[:, dataset_indices].detach().cpu().numpy())

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)

    aurocs, baccs = [], []
    metrics = {}

    for idx, path in enumerate(eval_pathologies):
        true_col = y_true[:, idx]
        pred_col = y_pred[:, idx]

        valid_mask = (~np.isnan(true_col)) & (true_col >= 0)
        clean_true = (true_col[valid_mask] > 0.5).astype(np.int32)
        clean_pred = pred_col[valid_mask]

        if len(np.unique(clean_true)) < 2:
            metrics[path] = {"AUROC": np.nan, "BAcc": np.nan, "Tau": np.nan}
            continue

        auroc = roc_auc_score(clean_true, clean_pred)
        fpr, tpr, threshs = roc_curve(clean_true, clean_pred)
        best_tau = threshs[np.argmax(tpr - fpr)]
        bacc = balanced_accuracy_score(clean_true, (clean_pred >= best_tau).astype(int))

        aurocs.append(auroc)
        baccs.append(bacc)
        metrics[path] = {"AUROC": auroc, "BAcc": bacc, "Tau": best_tau}

    metrics["Macro Average"] = {
        "AUROC": np.nanmean(aurocs),
        "BAcc": np.nanmean(baccs),
        "Tau": np.nan
    }
    return metrics


def split_adaptation_cohort(adapt_csv_path, val_ratio=0.20, seed=42):
    """
    Partitions the 5k adaptation split into patient-disjoint train and validation splits.
    """
    df = pd.read_csv(adapt_csv_path)
    np.random.seed(seed)

    patient_ids = df["Patient ID"].unique()
    np.random.shuffle(patient_ids)

    n_val_patients = int(len(patient_ids) * val_ratio)
    val_patients = set(patient_ids[:n_val_patients])
    train_patients = set(patient_ids[n_val_patients:])

    train_df = df[df["Patient ID"].isin(train_patients)].reset_index(drop=True)
    val_df = df[df["Patient ID"].isin(val_patients)].reset_index(drop=True)

    base_dir = os.path.dirname(adapt_csv_path)
    train_csv = os.path.join(base_dir, "nih_adapt_probe_train.csv")
    val_csv = os.path.join(base_dir, "nih_adapt_probe_val.csv")

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)

    print(f"Dataset partitions:")
    print(f"  Probe Train: {len(train_df)} images ({train_df['Patient ID'].nunique()} patients)")
    print(f"  Probe Val:   {len(val_df)} images ({val_df['Patient ID'].nunique()} patients)")

    return train_csv, val_csv, train_df


def compute_pos_weights(train_df, eval_pathologies, device):
    """
    Calculates positive class weight per pathology: (N_neg / N_pos)
    """
    pos_weights = []
    total_samples = len(train_df)
    
    for path in eval_pathologies:
        pos_count = train_df["Finding Labels"].str.contains(path, regex=False).sum()
        neg_count = total_samples - pos_count
        weight = neg_count / max(pos_count, 1)
        pos_weights.append(weight)
        print(f"  {path:<16} | Positives: {pos_count:<5} | pos_weight: {weight:.2f}")

    return torch.tensor(pos_weights, dtype=torch.float32).to(device)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Compute Hardware: {torch.cuda.get_device_name(0)}")

    eval_pathologies = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion"]
    best_checkpoint_path = os.path.join(args.checkpoint_dir, "best_linear_probe.pt")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # 1. Dataset Partitioning
    print("\n--- Staging Linear Probe Splits ---")
    train_csv, val_csv, train_df = split_adaptation_cohort(args.adapt_csv, val_ratio=0.20)

    print("\nComputing Class Imbalance Weights:")
    pos_weights = compute_pos_weights(train_df, eval_pathologies, device)

    transform = transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(224)
    ])

    adapt_train_ds = xrv.datasets.NIH_Dataset(
        imgpath=args.nih_img_dir,
        csvpath=train_csv,
        transform=transform,
        views=["PA", "AP"],
        unique_patients=False
    )
    adapt_val_ds = xrv.datasets.NIH_Dataset(
        imgpath=args.nih_img_dir,
        csvpath=val_csv,
        transform=transform,
        views=["PA", "AP"],
        unique_patients=False
    )
    test_ds = xrv.datasets.NIH_Dataset(
        imgpath=args.nih_img_dir,
        csvpath=args.test_csv,
        transform=transform,
        views=["PA", "AP"],
        unique_patients=False
    )

    adapt_indices = [adapt_train_ds.pathologies.index(p) for p in eval_pathologies]

    train_loader = DataLoader(
        adapt_train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

    # 2. Model Initialization (Frozen Backbone)
    print("\n--- Initializing DenseNet-121 Linear Probe ---")
    base_model = xrv.models.DenseNet(weights="densenet121-res224-chex")
    model = DenseNetLinearProbe(base_model, eval_pathologies).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"Trainable Parameters (Classifier Head): {trainable_params:,}")
    print(f"Frozen Parameters (DenseNet Backbone):  {frozen_params:,}")

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    
    # Use reduction="none" to retain 2D shape (batch_size, 5) for pos_weights broadcasting
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights, reduction="none")
    scaler = torch.amp.GradScaler(enabled=True)

    # 3. Training Loop
    print(f"\n--- Training Linear Probe ({args.epochs} Max Epochs | Patience: {args.patience}) ---")
    best_val_auc = -1.0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d}")
        for batch in pbar:
            imgs = batch["img"].to(device, non_blocking=True)
            labs = batch["lab"][:, adapt_indices].to(device, non_blocking=True)

            # Preserve 2D shapes: mask valid labels without flattening
            valid_mask = ((~torch.isnan(labs)) & (labs >= 0)).float()
            clean_labs = torch.nan_to_num(labs, nan=0.0).clamp(min=0.0)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(imgs)
                # raw_loss retains shape (batch_size, 5)
                raw_loss = criterion(logits, clean_labs)
                # Mask out invalid annotations and average over valid items
                loss = (raw_loss * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        scheduler.step()
        avg_train_loss = train_loss / len(train_loader)

        # Validation Pass
        val_metrics = run_evaluation(
            model, adapt_val_ds, eval_pathologies, args.batch_size, args.num_workers, device
        )
        val_auc = val_metrics["Macro Average"]["AUROC"]
        val_bacc = val_metrics["Macro Average"]["BAcc"]

        print(f"Epoch {epoch:02d} | Train Loss: {avg_train_loss:.4f} | Val Macro AUC: {val_auc:.4f} | Val Macro BAcc: {val_bacc:.4f}")

        # Checkpointing
        if val_auc > best_val_auc:
            improvement = val_auc - best_val_auc
            best_val_auc = val_auc
            patience_counter = 0
            torch.save(model.state_dict(), best_checkpoint_path)
            print(f"  [*] Best checkpoint saved (+{improvement:.4f} AUC) -> {best_checkpoint_path}")
        else:
            patience_counter += 1
            print(f"  [!] No improvement. Early stopping counter: {patience_counter}/{args.patience}")
            if patience_counter >= args.patience:
                print(f"\n[Early Stopping] Terminating after {epoch} epochs.")
                break

    # 4. Final Evaluation on 20k Held-out NIH Test Split
    print("\n" + "=" * 90)
    print("RELOADING BEST LINEAR PROBE CHECKPOINT FOR 20K TEST BENCHMARK")
    print("=" * 90)

    model.load_state_dict(torch.load(best_checkpoint_path, map_location=device))
    probe_metrics = run_evaluation(
        model, test_ds, eval_pathologies, args.batch_size, args.num_workers, device
    )

    # Reference Baselines (Zero-Shot & LoRA)
    zero_shot_auroc = {
        "Atelectasis": 0.6658, "Cardiomegaly": 0.7113, "Consolidation": 0.7443,
        "Edema": 0.8189, "Effusion": 0.7442, "Macro Average": 0.7369
    }
    zero_shot_bacc = {
        "Atelectasis": 0.6357, "Cardiomegaly": 0.6609, "Consolidation": 0.7036,
        "Edema": 0.7650, "Effusion": 0.6997, "Macro Average": 0.6930
    }
    lora_auroc = {
        "Atelectasis": 0.6319, "Cardiomegaly": 0.6912, "Consolidation": 0.6817,
        "Edema": 0.7809, "Effusion": 0.7046, "Macro Average": 0.6981
    }

    print("\n" + "=" * 95)
    print("COMPREHENSIVE BENCHMARK: ZERO-SHOT vs. LORA vs. LINEAR PROBE (20K TEST SET)")
    print("=" * 95)
    print(f"{'Pathology':<16} | {'Zero-Shot':<10} {'LoRA':<10} {'Probe':<10} {'Probe vs ZS Δ':<14} | {'Probe BAcc':<10}")
    print("-" * 95)
    for path in eval_pathologies + ["Macro Average"]:
        zs_auc = zero_shot_auroc[path]
        lr_auc = lora_auroc[path]
        pr_auc = probe_metrics[path]["AUROC"]
        delta_zs = pr_auc - zs_auc
        pr_bacc = probe_metrics[path]["BAcc"]

        print(f"{path:<16} | {zs_auc:<10.4f} {lr_auc:<10.4f} {pr_auc:<10.4f} {delta_zs:<+14.4f} | {pr_bacc:<10.4f}")
    print("=" * 95)

    # Cleanup temp split files
    for tmp_file in [train_csv, val_csv]:
        if os.path.exists(tmp_file):
            os.remove(tmp_file)


if __name__ == "__main__":
    main()
