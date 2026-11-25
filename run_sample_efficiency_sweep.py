#!/usr/bin/env python3
"""
run_sample_efficiency_sweep.py
Runs sample efficiency benchmarks across adaptation cohort sizes:
Evaluates Zero-Shot, Linear Probing, and LoRA against nih_test_split_20k.csv.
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

EVAL_PATHOLOGIES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion"]

def parse_args():
    parser = argparse.ArgumentParser(description="Multi-Scale Adaptation Efficiency Sweep")
    parser.add_argument("--nih_img_dir", type=str, default=os.path.expanduser("~/cxr_project/data/nih/images"))
    parser.add_argument("--data_dir", type=str, default=os.path.expanduser("~/cxr_project/data/nih"))
    parser.add_argument("--test_csv", type=str, default=os.path.expanduser("~/cxr_project/data/nih/nih_test_split_20k.csv"))
    parser.add_argument("--output_dir", type=str, default=os.path.expanduser("~/cxr_project/experiments/efficiency_sweep"))
    parser.add_argument("--sizes", nargs="+", type=int, default=[500, 1000, 2500, 5000, 10000, 25000, 50000])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--probe_lr", type=float, default=1e-3)
    parser.add_argument("--lora_lr", type=float, default=5e-5)
    parser.add_argument("--num_workers", type=int, default=8)
    return parser.parse_args()


# ==========================================
# Models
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


# ==========================================
# Metrics & Evaluation
# ==========================================
def evaluate_model(model, dataset, eval_pathologies, batch_size=32, num_workers=8, device="cuda"):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    dataset_indices = [dataset.pathologies.index(p) for p in eval_pathologies]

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
    for idx in range(len(eval_pathologies)):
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


def split_adapt_patient_disjoint(csv_path, val_ratio=0.20):
    df = pd.read_csv(csv_path)
    patient_ids = df["Patient ID"].unique()
    np.random.seed(42)
    np.random.shuffle(patient_ids)

    n_val = int(len(patient_ids) * val_ratio)
    val_pids = set(patient_ids[:n_val])
    train_pids = set(patient_ids[n_val:])

    train_df = df[df["Patient ID"].isin(train_pids)].reset_index(drop=True)
    val_df = df[df["Patient ID"].isin(val_pids)].reset_index(drop=True)

    base = os.path.splitext(csv_path)[0]
    train_csv = f"{base}_train.csv"
    val_csv = f"{base}_val.csv"

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    return train_csv, val_csv, train_df


def compute_pos_weights(train_df, eval_pathologies, device):
    pos_weights = []
    total = len(train_df)
    for p in eval_pathologies:
        pos = train_df["Finding Labels"].str.contains(p, regex=False).sum()
        neg = total - pos
        pos_weights.append(neg / max(pos, 1))
    return torch.tensor(pos_weights, dtype=torch.float32).to(device)


# ==========================================
# Main Runner
# ==========================================
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    transform = transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(224)
    ])

    test_ds = xrv.datasets.NIH_Dataset(
        imgpath=args.nih_img_dir,
        csvpath=args.test_csv,
        transform=transform,
        views=["PA", "AP"],
        unique_patients=False
    )

    results = []

    # 1. Zero-Shot Benchmark
    print("=" * 70)
    print("EVALUATING ZERO-SHOT BASELINE (CHEXPERT PRETRAINED)")
    print("=" * 70)
    base_model = xrv.models.DenseNet(weights="densenet121-res224-chex").to(device)
    zs_model = DenseNetLoRAWrapped(base_model, EVAL_PATHOLOGIES)
    zs_auc, zs_bacc = evaluate_model(zs_model, test_ds, EVAL_PATHOLOGIES, args.batch_size, args.num_workers, device)
    print(f"Zero-Shot Baseline -> Macro AUROC: {zs_auc:.4f} | Macro BAcc: {zs_bacc:.4f}\n")

    results.append({"Cohort_Size": 0, "Method": "Zero-Shot", "Macro_AUROC": zs_auc, "Macro_BAcc": zs_bacc, "Delta_AUROC": 0.0})

    # 2. Adaptation Sweeps
    for size in args.sizes:
        print("=" * 70)
        print(f"BENCHMARKING ADAPTATION WITH COHORT SIZE: {size}")
        print("=" * 70)
        adapt_csv = os.path.join(args.data_dir, f"nih_adapt_split_{size}.csv")
        train_csv, val_csv, train_df = split_adapt_patient_disjoint(adapt_csv, val_ratio=0.20)
        pos_weights = compute_pos_weights(train_df, EVAL_PATHOLOGIES, device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights, reduction="none")

        train_ds = xrv.datasets.NIH_Dataset(imgpath=args.nih_img_dir, csvpath=train_csv, transform=transform, views=["PA", "AP"], unique_patients=False)
        val_ds = xrv.datasets.NIH_Dataset(imgpath=args.nih_img_dir, csvpath=val_csv, transform=transform, views=["PA", "AP"], unique_patients=False)
        target_indices = [train_ds.pathologies.index(p) for p in EVAL_PATHOLOGIES]

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)

        # ----------------------------------------------------
        # Method A: Linear Probing
        # ----------------------------------------------------
        print(f"\n--- [1/2] Linear Probing (N={size}) ---")
        probe_base = xrv.models.DenseNet(weights="densenet121-res224-chex")
        probe_model = DenseNetLinearProbe(probe_base, EVAL_PATHOLOGIES).to(device)
        optimizer = torch.optim.AdamW(probe_model.classifier.parameters(), lr=args.probe_lr, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler(enabled=True)

        best_auc = -1.0
        best_state = None
        patience_counter = 0

        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(probe_model, train_loader, optimizer, criterion, scaler, device, target_indices)
            val_auc, val_bacc = evaluate_model(probe_model, val_ds, EVAL_PATHOLOGIES, args.batch_size, args.num_workers, device)
            scheduler.step()

            if val_auc > best_auc:
                best_auc = val_auc
                best_state = {k: v.cpu() for k, v in probe_model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    break

        probe_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        probe_test_auc, probe_test_bacc = evaluate_model(probe_model, test_ds, EVAL_PATHOLOGIES, args.batch_size, args.num_workers, device)
        delta = probe_test_auc - zs_auc
        print(f"Linear Probe (N={size:>5}) -> Test AUROC: {probe_test_auc:.4f} (Δ: {delta:+.4f}) | BAcc: {probe_test_bacc:.4f}")
        results.append({"Cohort_Size": size, "Method": "Linear Probe", "Macro_AUROC": probe_test_auc, "Macro_BAcc": probe_test_bacc, "Delta_AUROC": delta})

        # ----------------------------------------------------
        # Method B: LoRA Adaptation
        # ----------------------------------------------------
        print(f"\n--- [2/2] LoRA Adaptation (N={size}) ---")
        lora_base = xrv.models.DenseNet(weights="densenet121-res224-chex")
        lora_wrapped = DenseNetLoRAWrapped(lora_base, EVAL_PATHOLOGIES)
        lora_config = LoraConfig(r=8, lora_alpha=16, target_modules=["conv1", "conv2"], lora_dropout=0.05, bias="none")
        lora_model = get_peft_model(lora_wrapped, lora_config).to(device)

        for param in lora_model.base_model.model.base_model.classifier.parameters():
            param.requires_grad = True

        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, lora_model.parameters()), lr=args.lora_lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        scaler = torch.amp.GradScaler(enabled=True)

        best_auc = -1.0
        best_lora_dir = os.path.join(args.output_dir, f"lora_ckpt_{size}")
        patience_counter = 0

        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(lora_model, train_loader, optimizer, criterion, scaler, device, target_indices)
            val_auc, val_bacc = evaluate_model(lora_model, val_ds, EVAL_PATHOLOGIES, args.batch_size, args.num_workers, device)
            scheduler.step()

            if val_auc > best_auc:
                best_auc = val_auc
                lora_model.save_pretrained(best_lora_dir)
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    break

        eval_base = xrv.models.DenseNet(weights="densenet121-res224-chex")
        eval_wrapped = DenseNetLoRAWrapped(eval_base, EVAL_PATHOLOGIES)
        eval_lora_model = PeftModel.from_pretrained(eval_wrapped, best_lora_dir).to(device)

        lora_test_auc, lora_test_bacc = evaluate_model(eval_lora_model, test_ds, EVAL_PATHOLOGIES, args.batch_size, args.num_workers, device)
        delta = lora_test_auc - zs_auc
        print(f"LoRA         (N={size:>5}) -> Test AUROC: {lora_test_auc:.4f} (Δ: {delta:+.4f}) | BAcc: {lora_test_bacc:.4f}\n")
        results.append({"Cohort_Size": size, "Method": "LoRA", "Macro_AUROC": lora_test_auc, "Macro_BAcc": lora_test_bacc, "Delta_AUROC": delta})

        # Clean up temporary split CSVs
        for f in [train_csv, val_csv]:
            if os.path.exists(f):
                os.remove(f)

    # 3. Final Summary Table
    df_results = pd.DataFrame(results)
    summary_path = os.path.join(args.output_dir, "sample_efficiency_results.csv")
    df_results.to_csv(summary_path, index=False)

    print("\n" + "=" * 80)
    print("FINAL SAMPLE EFFICIENCY SUMMARY TABLE (20K TEST SET)")
    print("=" * 80)
    pivot = df_results.pivot(index="Cohort_Size", columns="Method", values=["Macro_AUROC", "Delta_AUROC"])
    print(pivot.round(4).to_string())
    print(f"\nSaved full results to: {summary_path}")


if __name__ == "__main__":
    main()
