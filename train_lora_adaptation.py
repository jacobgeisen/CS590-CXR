#!/usr/bin/env python3
"""
train_lora_adaptation.py
Applies LoRA to DenseNet-121 on the target adaptation split (5k NIH scans).
Includes patient-disjoint train/val split, early stopping, best checkpointing,
and post-training benchmark comparison against the 20k held-out test split.
"""

import os
import copy
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchxrayvision as xrv
from peft import LoraConfig, get_peft_model, PeftModel
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, roc_curve
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="DenseNet-121 LoRA Target Adaptation Pipeline")
    parser.add_argument("--nih_img_dir", type=str,
                        default=os.path.expanduser("~/cxr_project/data/nih/images"))
    parser.add_argument("--adapt_csv", type=str,
                        default=os.path.expanduser("~/cxr_project/data/nih/nih_adapt_split_5k.csv"))
    parser.add_argument("--test_csv", type=str,
                        default=os.path.expanduser("~/cxr_project/data/nih/nih_test_split_20k.csv"))
    parser.add_argument("--checkpoint_dir", type=str,
                        default=os.path.expanduser("~/cxr_project/checkpoints/lora_adapted"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--num_workers", type=int, default=8)
    return parser.parse_args()


class DenseNetLoRAWrapped(nn.Module):
    """
    Wraps TorchXRayVision DenseNet to align multi-label forward pass
    with standard PEFT modules and the target evaluation pathologies.
    """
    def __init__(self, base_model, eval_pathologies):
        super().__init__()
        self.base_model = base_model
        self.eval_pathologies = eval_pathologies
        self.target_indices = [base_model.pathologies.index(p) for p in eval_pathologies]

    def forward(self, x):
        all_logits = self.base_model(x)
        return all_logits[:, self.target_indices]


def run_evaluation(model, dataset, eval_pathologies, batch_size=32, num_workers=8, device="cuda"):
    """
    Computes Macro AUROC and Youden-calibrated Balanced Accuracy.
    """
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
    Splits the 5k adaptation cohort into patient-disjoint train and validation splits.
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
    train_csv = os.path.join(base_dir, "nih_adapt_train.csv")
    val_csv = os.path.join(base_dir, "nih_adapt_val.csv")

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)

    print(f"Adaptation split generated:")
    print(f"  Train: {len(train_df)} scans ({train_df['Patient ID'].nunique()} patients)")
    print(f"  Val:   {len(val_df)} scans ({val_df['Patient ID'].nunique()} patients)")
    print(f"  Patient Overlap: {len(train_patients.intersection(val_patients))}")

    return train_csv, val_csv


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute target: {torch.cuda.get_device_name(0)}")

    eval_pathologies = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion"]
    best_checkpoint_path = os.path.join(args.checkpoint_dir, "best_lora_weights")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # 1. Staging Data Splits
    print("\n--- Staging Data Splits ---")
    train_csv, val_csv = split_adaptation_cohort(args.adapt_csv, val_ratio=0.20)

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

    # 2. Model Initialization & LoRA Setup
    print("\n--- Initializing DenseNet-121 LoRA Model ---")
    base_model = xrv.models.DenseNet(weights="densenet121-res224-chex")
    wrapped_model = DenseNetLoRAWrapped(base_model, eval_pathologies)

    # Target 1x1 and 3x3 convolutions inside dense blocks
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=["conv1", "conv2"],
        lora_dropout=args.lora_dropout,
        bias="none"
    )

    peft_model = get_peft_model(wrapped_model, lora_config).to(device)

    # Unfreeze linear classification head
    for param in peft_model.base_model.model.base_model.classifier.parameters():
        param.requires_grad = True

    peft_model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, peft_model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler(enabled=True)

    # 3. Training Loop with Early Stopping & Best Checkpointing
    print(f"\n--- Starting Adaptation ({args.epochs} Max Epochs | Patience: {args.patience}) ---")
    best_val_auc = -1.0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        peft_model.train()
        train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in pbar:
            imgs = batch["img"].to(device, non_blocking=True)
            labs = batch["lab"][:, adapt_indices].to(device, non_blocking=True)

            mask = (~torch.isnan(labs)) & (labs >= 0)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits = peft_model(imgs)
                loss = criterion(logits[mask], labs[mask])

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_train_loss = train_loss / len(train_loader)

        # Epoch Validation Pass
        val_metrics = run_evaluation(
            peft_model, adapt_val_ds, eval_pathologies, args.batch_size, args.num_workers, device
        )
        val_auc = val_metrics["Macro Average"]["AUROC"]
        val_bacc = val_metrics["Macro Average"]["BAcc"]

        print(f"Epoch {epoch:02d} | Train Loss: {avg_train_loss:.4f} | Val Macro AUC: {val_auc:.4f} | Val Macro BAcc: {val_bacc:.4f}")

        # Checkpoint Decision
        if val_auc > best_val_auc:
            improvement = val_auc - best_val_auc
            best_val_auc = val_auc
            patience_counter = 0
            peft_model.save_pretrained(best_checkpoint_path)
            print(f"  [*] New best checkpoint saved (+{improvement:.4f} AUC) -> {best_checkpoint_path}")
        else:
            patience_counter += 1
            print(f"  [!] No improvement. Early stopping counter: {patience_counter}/{args.patience}")
            if patience_counter >= args.patience:
                print(f"\n[Early Stopping] Model stopped improving after {epoch} epochs.")
                break

    # 4. Final Evaluation on 20k Held-out NIH Test Split
    print("\n" + "=" * 80)
    print("RELOADING BEST ADAPTED CHECKPOINT FOR FINAL 20K TEST EVALUATION")
    print("=" * 80)

    # Rebuild base model and reload best adapter
    eval_base = xrv.models.DenseNet(weights="densenet121-res224-chex")
    eval_wrapped = DenseNetLoRAWrapped(eval_base, eval_pathologies)
    best_model = PeftModel.from_pretrained(eval_wrapped, best_checkpoint_path).to(device)

    post_metrics = run_evaluation(
        best_model, test_ds, eval_pathologies, args.batch_size, args.num_workers, device
    )

    # Reference Zero-Shot Baseline Numbers
    baseline_auroc = {
        "Atelectasis": 0.6658,
        "Cardiomegaly": 0.7113,
        "Consolidation": 0.7443,
        "Edema": 0.8189,
        "Effusion": 0.7442,
        "Macro Average": 0.7369
    }
    baseline_bacc = {
        "Atelectasis": 0.6357,
        "Cardiomegaly": 0.6609,
        "Consolidation": 0.7036,
        "Edema": 0.7650,
        "Effusion": 0.6997,
        "Macro Average": 0.6930
    }

    print("\n" + "=" * 90)
    print("FINAL BENCHMARK COMPARISON: ZERO-SHOT BASELINE vs. LORA ADAPTED (20K TEST SET)")
    print("=" * 90)
    print(f"{'Pathology':<16} | {'Base AUC':<9} {'LoRA AUC':<9} {'Δ AUC':<8} | {'Base BAcc':<9} {'LoRA BAcc':<9} {'Δ BAcc':<8}")
    print("-" * 90)
    for path in eval_pathologies + ["Macro Average"]:
        b_auc = baseline_auroc[path]
        l_auc = post_metrics[path]["AUROC"]
        d_auc = l_auc - b_auc

        b_bac = baseline_bacc[path]
        l_bac = post_metrics[path]["BAcc"]
        d_bac = l_bac - b_bac

        print(f"{path:<16} | {b_auc:<9.4f} {l_auc:<9.4f} {d_auc:<+8.4f} | {b_bac:<9.4f} {l_bac:<9.4f} {d_bac:<+8.4f}")
    print("=" * 90)

    # Clean up intermediate split files
    for tmp_file in [train_csv, val_csv]:
        if os.path.exists(tmp_file):
            os.remove(tmp_file)


if __name__ == "__main__":
    main()
