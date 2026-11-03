#!/usr/bin/env python3
"""
cross_domain_matrix.py
Full 3x3 Cross-Domain Evaluation Matrix:
- Source A: CheXpert
- Target B: NIH ChestX-ray14
- Target C: PadChest
Methods: Zero-Shot, Linear Probing, LoRA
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
from peft import LoraConfig, get_peft_model, PeftModel
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, roc_curve
from tqdm import tqdm


EVAL_PATHOLOGIES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion"]


def parse_args():
    parser = argparse.ArgumentParser(description="Cross-Domain Benchmark Matrix")
    # Dataset Directories
    parser.add_argument("--chex_img_dir", type=str, default=os.path.expanduser("~/cxr_project/data/chexpert/CheXpert-v1.0-small"))
    parser.add_argument("--chex_csv", type=str, default=os.path.expanduser("~/cxr_project/data/chexpert/CheXpert-v1.0-small/valid.csv"))
    
    parser.add_argument("--nih_img_dir", type=str, default=os.path.expanduser("~/cxr_project/data/nih/images"))
    parser.add_argument("--nih_adapt_csv", type=str, default=os.path.expanduser("~/cxr_project/data/nih/nih_adapt_split_10k.csv"))
    parser.add_argument("--nih_test_csv", type=str, default=os.path.expanduser("~/cxr_project/data/nih/nih_test_split_20k.csv"))
    
    parser.add_argument("--pc_img_dir", type=str, default=os.path.expanduser("~/cxr_project/data/padchest/images"))
    parser.add_argument("--pc_adapt_csv", type=str, default=os.path.expanduser("~/cxr_project/data/padchest/pc_adapt_split_10k.csv"))
    parser.add_argument("--pc_test_csv", type=str, default=os.path.expanduser("~/cxr_project/data/padchest/pc_test_split_20k.csv"))

    # Training Hyperparameters
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--probe_lr", type=float, default=1e-3)
    parser.add_argument("--lora_lr", type=float, default=5e-5)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--output_dir", type=str, default=os.path.expanduser("~/cxr_project/experiments/matrix_results"))
    return parser.parse_args()


# ==========================================
# Model Definitions
# ==========================================
class DenseNetLinearProbe(nn.Module):
    def __init__(self, base_model, eval_pathologies):
        super().__init__()
        self.features = base_model.features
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


class DenseNetLoRAWrapped(nn.Module):
    def __init__(self, base_model, eval_pathologies):
        super().__init__()
        self.base_model = base_model
        self.target_indices = [base_model.pathologies.index(p) for p in eval_pathologies]

    def forward(self, x):
        return self.base_model(x)[:, self.target_indices]


class BaseZeroShotWrapper(nn.Module):
    def __init__(self, base_model, eval_pathologies):
        super().__init__()
        self.base_model = base_model
        self.target_indices = [base_model.pathologies.index(p) for p in eval_pathologies]

    def forward(self, x):
        return self.base_model(x)[:, self.target_indices]


# ==========================================
# Evaluation & Loss Utilities
# ==========================================
def evaluate_dataset(model, dataset, batch_size=32, num_workers=8, device="cuda"):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    dataset_indices = [dataset.pathologies.index(p) for p in EVAL_PATHOLOGIES]

    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for batch in loader:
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
    for idx in range(len(EVAL_PATHOLOGIES)):
        true_col = y_true[:, idx]
        pred_col = y_pred[:, idx]

        valid_mask = (~np.isnan(true_col)) & (true_col >= 0)
        clean_true = (true_col[valid_mask] > 0.5).astype(np.int32)
        clean_pred = pred_col[valid_mask]

        if len(np.unique(clean_true)) < 2:
            continue

        auroc = roc_auc_score(clean_true, clean_pred)
        fpr, tpr, threshs = roc_curve(clean_true, clean_pred)
        best_tau = threshs[np.argmax(tpr - fpr)]
        bacc = balanced_accuracy_score(clean_true, (clean_pred >= best_tau).astype(int))

        aurocs.append(auroc)
        baccs.append(bacc)

    return float(np.nanmean(aurocs)), float(np.nanmean(baccs))


def train_epoch(model, loader, optimizer, criterion, scaler, device, target_indices):
    model.train()
    total_loss = 0.0
    for batch in loader:
        imgs = batch["img"].to(device, non_blocking=True)
        labs = batch["lab"][:, target_indices].to(device, non_blocking=True)

        valid_mask = ((~torch.isnan(labs)) & (labs >= 0)).float()
        clean_labs = torch.nan_to_num(labs, nan=0.0).clamp(min=0.0)

        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(imgs)
            raw_loss = criterion(logits, clean_labs)
            loss = (raw_loss * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
    return total_loss / len(loader)


def compute_pos_weights(dataset, target_indices, device):
    labels = dataset.csv[dataset.pathologies].values[:, target_indices]
    num_pos = np.nansum(labels == 1, axis=0)
    num_neg = len(labels) - num_pos
    weights = num_neg / np.clip(num_pos, 1, None)
    return torch.tensor(weights, dtype=torch.float32).to(device)


# ==========================================
# Main Execution Loop
# ==========================================
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    transform = transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(224)
    ])

    print("\n--- Loading Evaluation Test Sets ---")
    test_sets = {
        "CheXpert (A)": xrv.datasets.CheX_Dataset(imgpath=args.chex_img_dir, csvpath=args.chex_csv, transform=transform, views=["PA", "AP"], unique_patients=False),
        "NIH-14 (B)": xrv.datasets.NIH_Dataset(imgpath=args.nih_img_dir, csvpath=args.nih_test_csv, transform=transform, views=["PA", "AP"], unique_patients=False),
        "PadChest (C)": xrv.datasets.PC_Dataset(imgpath=args.pc_img_dir, csvpath=args.pc_test_csv, transform=transform, views=["PA", "AP"], unique_patients=False)
    }

    results = []

    # 1. Baseline Zero-Shot Evaluation (Model trained on A)
    print("\n" + "=" * 60)
    print("PHASE 1: BASELINE ZERO-SHOT EVALUATION (SOURCE A)")
    print("=" * 60)
    base_model = xrv.models.DenseNet(weights="densenet121-res224-chex").to(device)
    zs_model = BaseZeroShotWrapper(base_model, EVAL_PATHOLOGIES)

    for test_name, ds in test_sets.items():
        auc, bacc = evaluate_dataset(zs_model, ds, args.batch_size, args.num_workers, device)
        results.append({"Trained On": "CheXpert (A)", "Method": "Zero-Shot", "Tested On": test_name, "Macro_AUROC": auc, "Macro_BAcc": bacc})
        print(f"Zero-Shot -> {test_name:<15} | AUC: {auc:.4f} | BAcc: {bacc:.4f}")

    # 2. Adaptation Stages for Target B and Target C
    adaptation_targets = [
        {"name": "NIH-14 (B)", "img_dir": args.nih_img_dir, "csv": args.nih_adapt_csv, "ds_cls": xrv.datasets.NIH_Dataset},
        {"name": "PadChest (C)", "img_dir": args.pc_img_dir, "csv": args.pc_adapt_csv, "ds_cls": xrv.datasets.PC_Dataset}
    ]

    for target in adaptation_targets:
        target_name = target["name"]
        print("\n" + "=" * 60)
        print(f"PHASE: ADAPTATION ON TARGET {target_name}")
        print("=" * 60)

        # Build adaptation dataset
        full_adapt_ds = target["ds_cls"](imgpath=target["img_dir"], csvpath=target["csv"], transform=transform, views=["PA", "AP"], unique_patients=False)
        target_indices = [full_adapt_ds.pathologies.index(p) for p in EVAL_PATHOLOGIES]

        # 80/20 train/val split
        train_size = int(0.8 * len(full_adapt_ds))
        val_size = len(full_adapt_ds) - train_size
        train_ds, val_ds = torch.utils.data.random_split(full_adapt_ds, [train_size, val_size], generator=torch.Generator().manual_seed(42))

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
        pos_weights = compute_pos_weights(full_adapt_ds, target_indices, device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights, reduction="none")

        # ---------------------------------------------------------------------
        # Strategy 1: Linear Probing
        # ---------------------------------------------------------------------
        print(f"\n[1/2] Training Linear Probe on {target_name}...")
        probe_base = xrv.models.DenseNet(weights="densenet121-res224-chex")
        probe_model = DenseNetLinearProbe(probe_base, EVAL_PATHOLOGIES).to(device)
        optimizer = torch.optim.AdamW(probe_model.classifier.parameters(), lr=args.probe_lr, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler(enabled=True)

        best_val_auc = -1.0
        best_probe_state = None
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(probe_model, train_loader, optimizer, criterion, scaler, device, target_indices)
            val_auc, _ = evaluate_dataset(probe_model, val_ds, args.batch_size, args.num_workers, device)
            scheduler.step()
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_probe_state = {k: v.cpu() for k, v in probe_model.state_dict().items()}

        probe_model.load_state_dict({k: v.to(device) for k, v in best_probe_state.items()})

        # Evaluate Linear Probe across all 3 test domains
        for test_name, ds in test_sets.items():
            auc, bacc = evaluate_dataset(probe_model, ds, args.batch_size, args.num_workers, device)
            results.append({"Trained On": target_name, "Method": "Linear Probe", "Tested On": test_name, "Macro_AUROC": auc, "Macro_BAcc": bacc})
            print(f"Probe ({target_name}) -> {test_name:<15} | AUC: {auc:.4f} | BAcc: {bacc:.4f}")

        # ---------------------------------------------------------------------
        # Strategy 2: LoRA Fine-Tuning
        # ---------------------------------------------------------------------
        print(f"\n[2/2] Training LoRA on {target_name}...")
        lora_base = xrv.models.DenseNet(weights="densenet121-res224-chex")
        lora_wrapped = DenseNetLoRAWrapped(lora_base, EVAL_PATHOLOGIES)
        lora_config = LoraConfig(r=args.lora_rank, lora_alpha=16, target_modules=["conv1", "conv2"], lora_dropout=0.05, bias="none")
        lora_model = get_peft_model(lora_wrapped, lora_config).to(device)

        for param in lora_model.base_model.model.base_model.classifier.parameters():
            param.requires_grad = True

        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, lora_model.parameters()), lr=args.lora_lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        scaler = torch.amp.GradScaler(enabled=True)

        best_val_auc = -1.0
        best_lora_path = os.path.join(args.output_dir, f"best_lora_{target_name.split()[0].lower()}")
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(lora_model, train_loader, optimizer, criterion, scaler, device, target_indices)
            val_auc, _ = evaluate_dataset(lora_model, val_ds, args.batch_size, args.num_workers, device)
            scheduler.step()
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                lora_model.save_pretrained(best_lora_path)

        eval_base = xrv.models.DenseNet(weights="densenet121-res224-chex")
        eval_wrapped = DenseNetLoRAWrapped(eval_base, EVAL_PATHOLOGIES)
        best_lora_model = PeftModel.from_pretrained(eval_wrapped, best_lora_path).to(device)

        # Evaluate LoRA across all 3 test domains
        for test_name, ds in test_sets.items():
            auc, bacc = evaluate_dataset(best_lora_model, ds, args.batch_size, args.num_workers, device)
            results.append({"Trained On": target_name, "Method": "LoRA", "Tested On": test_name, "Macro_AUROC": auc, "Macro_BAcc": bacc})
            print(f"LoRA ({target_name})  -> {test_name:<15} | AUC: {auc:.4f} | BAcc: {bacc:.4f}")

    # ==========================================
    # Matrix Aggregation & Output
    # ==========================================
    res_df = pd.DataFrame(results)
    csv_path = os.path.join(args.output_dir, "cross_domain_matrix_summary.csv")
    res_df.to_csv(csv_path, index=False)

    print("\n" + "=" * 80)
    print("FINAL 3x3 CROSS-DOMAIN MACRO AUROC BENCHMARK MATRIX")
    print("=" * 80)
    pivot_auc = res_df.pivot(index=["Trained On", "Method"], columns="Tested On", values="Macro_AUROC")
    print(pivot_auc.round(4).to_string())

    print("\n" + "=" * 80)
    print("FINAL 3x3 CROSS-DOMAIN BALANCED ACCURACY BENCHMARK MATRIX")
    print("=" * 80)
    pivot_bacc = res_df.pivot(index=["Trained On", "Method"], columns="Tested On", values="Macro_BAcc")
    print(pivot_bacc.round(4).to_string())


if __name__ == "__main__":
    main()
