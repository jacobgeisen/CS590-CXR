#!/usr/bin/env python3
"""
run_multidomain_joint_sweep.py
Trains balanced 3-domain joint models (CheXpert + NIH + PadChest simultaneously)
across cohort sizes N=[500..50000] per domain using:
  1) Joint Linear Probe (frozen backbone + frozen BatchNorm stats)
  2) Joint Warm-Started Linear Probe + Regularized Low-LR LoRA

Evaluates across CheXpert Valid, CheXpert 20k Test, NIH 20k Test, and PadChest 20k Test.
"""

import os
import re
import time
import argparse
import itertools
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchxrayvision as xrv
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, roc_curve

EVAL_PATHOLOGIES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion"]


def parse_args():
    base_data = os.path.expanduser("~/cxr_project/data")
    parser = argparse.ArgumentParser(description="Multi-Domain Joint Fine-Tuning Sweep")
    parser.add_argument("--data_root", type=str, default=base_data)
    parser.add_argument("--output_dir", type=str, default=os.path.expanduser("~/cxr_project/experiments/multidomain_joint_sweep"))
    parser.add_argument("--sizes", nargs="+", type=int, default=[500, 1000, 2500, 5000, 10000, 25000, 50000])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--train_batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--probe_lr", type=float, default=1e-3)
    parser.add_argument("--lora_lr", type=float, default=1e-5)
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

        # Warm-start weights from pretrained CheXpert classifier head
        target_indices = [base_model.pathologies.index(p) for p in eval_pathologies]
        with torch.no_grad():
            self.classifier.weight.copy_(base_model.classifier.weight[target_indices])
            self.classifier.bias.copy_(base_model.classifier.bias[target_indices])

    def train(self, mode=True):
        super().train(mode)
        # Keep frozen backbone & BatchNorm running stats completely locked
        self.features.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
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

    def train(self, mode=True):
        super().train(mode)
        # Freeze BatchNorm running stats across multi-domain batches to prevent covariate drift
        for m in self.base_model.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.eval()
        return self

    def forward(self, x):
        return self.base_model(x)[:, self.target_indices]


# ==========================================
# Dataset & Split Helpers
# ==========================================
def resolve_chex_imgpath(chex_root, csv_path):
    first_path = str(pd.read_csv(csv_path, nrows=1)["Path"].iloc[0])
    if os.path.exists(os.path.join(chex_root, first_path)):
        return chex_root
    sub_root = os.path.join(chex_root, "CheXpert-v1.0-small")
    if os.path.exists(os.path.join(sub_root, first_path)):
        return sub_root
    return chex_root


def build_chex_dataset(chex_root, csv_path, transform):
    img_dir = resolve_chex_imgpath(chex_root, csv_path)
    return xrv.datasets.CheX_Dataset(
        imgpath=img_dir, csvpath=csv_path, transform=transform,
        views=["PA", "AP"], unique_patients=False
    )


def split_adapt_patient_disjoint(csv_path, domain, val_ratio=0.20):
    base = os.path.splitext(csv_path)[0]
    train_csv = f"{base}_train.csv"
    val_csv = f"{base}_train_val.csv"
    if os.path.exists(train_csv) and os.path.exists(val_csv):
        return train_csv, val_csv

    df = pd.read_csv(csv_path, low_memory=False)
    if domain == "NIH":
        pids = df["Patient ID"].astype(str)
    elif domain == "PadChest":
        pids = df["PatientID"].astype(str)
    elif domain == "CheXpert":
        pids = df["Path"].apply(lambda p: re.search(r"(patient\d+)", str(p)).group(1))
    else:
        raise ValueError(f"Unknown domain: {domain}")

    unique_pids = pids.unique()
    rng = np.random.RandomState(42)
    rng.shuffle(unique_pids)

    n_val = max(1, int(len(unique_pids) * val_ratio))
    val_pids = set(unique_pids[:n_val])

    is_val = pids.isin(val_pids)
    df[~is_val].reset_index(drop=True).to_csv(train_csv, index=False)
    df[is_val].reset_index(drop=True).to_csv(val_csv, index=False)
    return train_csv, val_csv


def compute_pos_weights_from_dataset(dataset, target_indices, device):
    labs = dataset.labels[:, target_indices]
    pos_weights = []
    for col_idx in range(labs.shape[1]):
        col = labs[:, col_idx]
        valid = (~np.isnan(col)) & (col >= 0)
        clean = col[valid]
        pos = (clean > 0.5).sum()
        neg = (clean <= 0.5).sum()
        pos_weights.append(neg / max(pos, 1))
    return torch.tensor(pos_weights, dtype=torch.float32).to(device)


# ==========================================
# Evaluation & Multi-Domain Training
# ==========================================
def evaluate_model(model, loader, dataset_indices, eval_pathologies, device="cuda"):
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
    per_class_auc = {}

    for idx, p_name in enumerate(eval_pathologies):
        true_col = y_true[:, idx]
        pred_col = y_pred[:, idx]

        valid_mask = (~np.isnan(true_col)) & (true_col >= 0)
        clean_true = (true_col[valid_mask] > 0.5).astype(np.int32)
        clean_pred = pred_col[valid_mask]

        if len(np.unique(clean_true)) < 2:
            per_class_auc[p_name] = np.nan
            continue

        auroc = roc_auc_score(clean_true, clean_pred)
        fpr, tpr, threshs = roc_curve(clean_true, clean_pred)
        best_tau = threshs[np.argmax(tpr - fpr)]
        bacc = balanced_accuracy_score(clean_true, (clean_pred >= best_tau).astype(int))

        aurocs.append(auroc)
        baccs.append(bacc)
        per_class_auc[p_name] = float(auroc)

    return float(np.nanmean(aurocs)), float(np.nanmean(baccs)), per_class_auc


def evaluate_all_domains(model, test_loaders, eval_pathologies, device):
    domain_metrics = {}
    for domain_name, (loader, ds_indices) in test_loaders.items():
        auc, bacc, per_cls = evaluate_model(model, loader, ds_indices, eval_pathologies, device)
        domain_metrics[domain_name] = (auc, bacc, per_cls)
    return domain_metrics


def train_multidomain_epoch(model, domain_train_info, optimizer, scaler, device):
    """
    Interleaves minibatches equally across CheXpert, NIH, and PadChest so each domain
    contributes identical gradient steps per epoch with its own class-imbalance weights.
    """
    model.train()
    loaders = [info["loader"] for info in domain_train_info]
    max_steps = max(len(ldr) for ldr in loaders)
    iters = [itertools.cycle(ldr) if len(ldr) < max_steps else iter(ldr) for ldr in loaders]

    total_loss = 0.0
    step_count = 0

    for _ in range(max_steps):
        optimizer.zero_grad()
        batch_loss_val = 0.0
        # Accumulate normalized gradients across all 3 domains before stepping
        for info, it in zip(domain_train_info, iters):
            batch = next(it)
            imgs = batch["img"].to(device, non_blocking=True)
            labs = batch["lab"][:, info["indices"]].to(device, non_blocking=True)

            valid_mask = ((~torch.isnan(labs)) & (labs >= 0)).float()
            clean_labs = torch.nan_to_num(labs, nan=0.0).clamp(min=0.0)

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(imgs)
                raw_loss = info["criterion"](logits, clean_labs)
                loss = ((raw_loss * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)) / len(domain_train_info)

            scaler.scale(loss).backward()
            batch_loss_val += loss.item()

        scaler.step(optimizer)
        scaler.update()
        total_loss += batch_loss_val
        step_count += 1

    return total_loss / max(step_count, 1)


def main():
    args = parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    summary_path = os.path.join(args.output_dir, "multidomain_joint_results.csv")

    transform = transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(224)
    ])

    # 1. Build All 4 Test Datasets & Loaders
    print("=" * 80)
    print("INITIALIZING TEST SETS (CHEXPERT VALID, CHEXPERT 20K, NIH 20K, PADCHEST 20K)")
    print("=" * 80)

    chex_root = os.path.join(args.data_root, "chexpert")
    chex_valid_csv = os.path.join(chex_root, "valid.csv")
    if not os.path.exists(chex_valid_csv):
        chex_valid_csv = os.path.join(chex_root, "CheXpert-v1.0-small", "valid.csv")
    chex_valid_ds = build_chex_dataset(chex_root, chex_valid_csv, transform)

    chex_test20k_csv = os.path.join(chex_root, "chexpert_train_holdout_20k.csv")
    chex_test20k_ds = build_chex_dataset(chex_root, chex_test20k_csv, transform)

    nih_img_dir = os.path.join(args.data_root, "nih", "images")
    nih_test_csv = os.path.join(args.data_root, "nih", "nih_test_split_20k.csv")
    nih_test_ds = xrv.datasets.NIH_Dataset(
        imgpath=nih_img_dir, csvpath=nih_test_csv, transform=transform,
        views=["PA", "AP"], unique_patients=False
    )

    pc_img_dir = os.path.join(args.data_root, "padchest", "images")
    pc_test_csv = os.path.join(args.data_root, "padchest", "padchest_test_split_20k.csv")
    pc_test_ds = xrv.datasets.PC_Dataset(
        imgpath=pc_img_dir, csvpath=pc_test_csv, transform=transform,
        views=["PA", "AP"], unique_patients=False
    )

    test_loaders = {
        "CheXpert_Valid": (
            DataLoader(chex_valid_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True),
            [chex_valid_ds.pathologies.index(p) for p in EVAL_PATHOLOGIES]
        ),
        "CheXpert_20k": (
            DataLoader(chex_test20k_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True),
            [chex_test20k_ds.pathologies.index(p) for p in EVAL_PATHOLOGIES]
        ),
        "NIH_20k": (
            DataLoader(nih_test_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True),
            [nih_test_ds.pathologies.index(p) for p in EVAL_PATHOLOGIES]
        ),
        "PadChest_20k": (
            DataLoader(pc_test_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True),
            [pc_test_ds.pathologies.index(p) for p in EVAL_PATHOLOGIES]
        ),
    }

    results_rows = []

    def record_result(method, size_per_domain, metrics_dict):
        c_val_auc, c_val_bacc, _ = metrics_dict["CheXpert_Valid"]
        c_20k_auc, c_20k_bacc, _ = metrics_dict["CheXpert_20k"]
        n_auc, n_bacc, _ = metrics_dict["NIH_20k"]
        p_auc, p_bacc, _ = metrics_dict["PadChest_20k"]

        mean_auc_valid = float(np.mean([c_val_auc, n_auc, p_auc]))
        mean_bacc_valid = float(np.mean([c_val_bacc, n_bacc, p_bacc]))
        mean_auc_20k = float(np.mean([c_20k_auc, n_auc, p_auc]))
        mean_bacc_20k = float(np.mean([c_20k_bacc, n_bacc, p_bacc]))

        row = {
            "Method": method,
            "Cohort_Size_Per_Domain": size_per_domain,
            "Total_Train_Pool": size_per_domain * 3,
            "CheXpert_Valid_AUROC": round(c_val_auc, 4),
            "CheXpert_20k_AUROC": round(c_20k_auc, 4),
            "NIH_20k_AUROC": round(n_auc, 4),
            "PadChest_20k_AUROC": round(p_auc, 4),
            "Mean_AUROC_3Domain_Valid": round(mean_auc_valid, 4),
            "Mean_AUROC_3Domain_20k": round(mean_auc_20k, 4),
            "CheXpert_Valid_BAcc": round(c_val_bacc, 4),
            "CheXpert_20k_BAcc": round(c_20k_bacc, 4),
            "NIH_20k_BAcc": round(n_bacc, 4),
            "PadChest_20k_BAcc": round(p_bacc, 4),
            "Mean_BAcc_3Domain_Valid": round(mean_bacc_valid, 4),
            "Mean_BAcc_3Domain_20k": round(mean_bacc_20k, 4),
        }
        results_rows.append(row)
        pd.DataFrame(results_rows).to_csv(summary_path, index=False)
        print(
            f"[{method} | N={size_per_domain}/dom] "
            f"AUROC (CheX_V={c_val_auc:.4f}, CheX_20k={c_20k_auc:.4f}, NIH={n_auc:.4f}, PC={p_auc:.4f}) "
            f"-> Mean_20k={mean_auc_20k:.4f} | Mean_BAcc_20k={mean_bacc_20k:.4f}"
        )

    # 2. Zero-Shot Baseline
    print("\nEvaluating Zero-Shot Pretrained CheXpert Baseline...")
    zs_base = xrv.models.DenseNet(weights="densenet121-res224-chex").to(device)
    zs_model = DenseNetLoRAWrapped(zs_base, EVAL_PATHOLOGIES).to(device)
    record_result("Zero-Shot", 0, evaluate_all_domains(zs_model, test_loaders, EVAL_PATHOLOGIES, device))
    del zs_base, zs_model
    torch.cuda.empty_cache()

    # 3. Sweep Cohort Sizes Per Domain
    for size in args.sizes:
        print("\n" + "=" * 80)
        print(f"JOINT 3-DOMAIN ADAPTATION | N = {size:,} PER DOMAIN (TOTAL = {size*3:,})")
        print("=" * 80)

        chex_split = os.path.join(chex_root, f"chexpert_adapt_split_{size}.csv")
        nih_split = os.path.join(args.data_root, "nih", f"nih_adapt_split_{size}.csv")
        pc_split = os.path.join(args.data_root, "padchest", f"padchest_adapt_split_{size}.csv")

        c_tr_csv, c_va_csv = split_adapt_patient_disjoint(chex_split, "CheXpert")
        n_tr_csv, n_va_csv = split_adapt_patient_disjoint(nih_split, "NIH")
        p_tr_csv, p_va_csv = split_adapt_patient_disjoint(pc_split, "PadChest")

        c_tr_ds = build_chex_dataset(chex_root, c_tr_csv, transform)
        c_va_ds = build_chex_dataset(chex_root, c_va_csv, transform)
        n_tr_ds = xrv.datasets.NIH_Dataset(imgpath=nih_img_dir, csvpath=n_tr_csv, transform=transform, views=["PA", "AP"], unique_patients=False)
        n_va_ds = xrv.datasets.NIH_Dataset(imgpath=nih_img_dir, csvpath=n_va_csv, transform=transform, views=["PA", "AP"], unique_patients=False)
        p_tr_ds = xrv.datasets.PC_Dataset(imgpath=pc_img_dir, csvpath=p_tr_csv, transform=transform, views=["PA", "AP"], unique_patients=False)
        p_va_ds = xrv.datasets.PC_Dataset(imgpath=pc_img_dir, csvpath=p_va_csv, transform=transform, views=["PA", "AP"], unique_patients=False)

        domain_train_info = []
        val_loaders = {}
        for d_name, tr_ds, va_ds in [("CheXpert", c_tr_ds, c_va_ds), ("NIH", n_tr_ds, n_va_ds), ("PadChest", p_tr_ds, p_va_ds)]:
            idx = [tr_ds.pathologies.index(p) for p in EVAL_PATHOLOGIES]
            pos_w = compute_pos_weights_from_dataset(tr_ds, idx, device)
            domain_train_info.append({
                "name": d_name,
                "loader": DataLoader(tr_ds, batch_size=args.train_batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True),
                "indices": idx,
                "criterion": nn.BCEWithLogitsLoss(pos_weight=pos_w, reduction="none"),
            })
            val_loaders[d_name] = (
                DataLoader(va_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True),
                [va_ds.pathologies.index(p) for p in EVAL_PATHOLOGIES]
            )

        # --- Method A: Joint Multi-Domain Linear Probe ---
        base_lp = xrv.models.DenseNet(weights="densenet121-res224-chex").to(device)
        lp_model = DenseNetLinearProbe(base_lp, EVAL_PATHOLOGIES).to(device)
        optimizer_lp = torch.optim.AdamW(lp_model.classifier.parameters(), lr=args.probe_lr, weight_decay=1e-2)
        scaler = torch.amp.GradScaler("cuda")

        best_val_auc = -1.0
        best_lp_state = None
        no_improve = 0

        for epoch in range(1, args.epochs + 1):
            loss = train_multidomain_epoch(lp_model, domain_train_info, optimizer_lp, scaler, device)
            val_metrics = evaluate_all_domains(lp_model, val_loaders, EVAL_PATHOLOGIES, device)
            mean_val_auc = float(np.mean([val_metrics[d][0] for d in val_loaders]))
            if mean_val_auc > best_val_auc:
                best_val_auc = mean_val_auc
                best_lp_state = {k: v.cpu().clone() for k, v in lp_model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    break

        lp_model.load_state_dict(best_lp_state)
        torch.save(best_lp_state, os.path.join(args.output_dir, f"joint_lp_n{size}.pt"))
        record_result("Joint_Linear_Probe", size, evaluate_all_domains(lp_model, test_loaders, EVAL_PATHOLOGIES, device))

        # --- Method B: Joint Warm-Started Linear Probe + Low-LR LoRA ---
        base_lora = xrv.models.DenseNet(weights="densenet121-res224-chex").to(device)
        target_idx = [base_lora.pathologies.index(p) for p in EVAL_PATHOLOGIES]
        with torch.no_grad():
            base_lora.classifier.weight[target_idx].copy_(lp_model.classifier.weight.detach())
            base_lora.classifier.bias[target_idx].copy_(lp_model.classifier.bias.detach())

        lora_cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["conv1", "conv2"],
            lora_dropout=0.1,
            bias="none",
        )
        peft_base = get_peft_model(base_lora, lora_cfg)
        for p in peft_base.base_model.model.classifier.parameters():
            p.requires_grad = True

        lora_model = DenseNetLoRAWrapped(peft_base, EVAL_PATHOLOGIES).to(device)
        optimizer_lora = torch.optim.AdamW(
            [p for p in lora_model.parameters() if p.requires_grad],
            lr=args.lora_lr,
            weight_decay=1e-2,
        )

        best_val_auc_lora = -1.0
        best_lora_state = None
        no_improve = 0

        for epoch in range(1, args.epochs + 1):
            loss = train_multidomain_epoch(lora_model, domain_train_info, optimizer_lora, scaler, device)
            val_metrics = evaluate_all_domains(lora_model, val_loaders, EVAL_PATHOLOGIES, device)
            mean_val_auc = float(np.mean([val_metrics[d][0] for d in val_loaders]))
            if mean_val_auc > best_val_auc_lora:
                best_val_auc_lora = mean_val_auc
                best_lora_state = {k: v.cpu().clone() for k, v in lora_model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    break

        lora_model.load_state_dict(best_lora_state)
        torch.save(best_lora_state, os.path.join(args.output_dir, f"joint_lora_n{size}.pt"))
        record_result("Joint_WarmLP+LoRA", size, evaluate_all_domains(lora_model, test_loaders, EVAL_PATHOLOGIES, device))

        del base_lp, lp_model, base_lora, peft_base, lora_model
        torch.cuda.empty_cache()

    print(f"\nCompleted full multi-domain joint sweep in {(time.time() - t0)/60:.1f} mins.")
    print(f"Results saved to: {summary_path}")


if __name__ == "__main__":
    main()
