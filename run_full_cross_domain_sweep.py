#!/usr/bin/env python3
"""
run_full_cross_domain_sweep.py
Evaluates Pretrained Zero-Shot, NIH-adapted (LP & LoRA, N=500..50000), and
PadChest-adapted (LP & LoRA, N=500..50000) models across all 3 test sets:
CheXpert Validation, NIH 20k Test, and PadChest 20k Test.
"""

import os
import time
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
    base_data = os.path.expanduser("~/cxr_project/data")
    parser = argparse.ArgumentParser(description="Cross-Domain Multi-Scale Adaptation Efficiency Sweep")
    parser.add_argument("--data_root", type=str, default=base_data)
    parser.add_argument("--output_dir", type=str, default=os.path.expanduser("~/cxr_project/experiments/full_cross_domain_sweep"))
    parser.add_argument("--sizes", nargs="+", type=int, default=[500, 1000, 2500, 5000, 10000, 25000, 50000])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--train_batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=128)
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
# Evaluation & Training Utilities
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

    return total_loss / max(len(loader), 1)


def split_adapt_patient_disjoint(csv_path, pid_col, val_ratio=0.20):
    df = pd.read_csv(csv_path, low_memory=False)
    patient_ids = df[pid_col].astype(str).unique()
    np.random.seed(42)
    np.random.shuffle(patient_ids)

    n_val = int(len(patient_ids) * val_ratio)
    val_pids = set(patient_ids[:n_val])
    train_pids = set(patient_ids[n_val:])

    pid_series = df[pid_col].astype(str)
    train_df = df[pid_series.isin(train_pids)].reset_index(drop=True)
    val_df = df[pid_series.isin(val_pids)].reset_index(drop=True)

    base = os.path.splitext(csv_path)[0]
    train_csv = f"{base}_train.csv"
    val_csv = f"{base}_val.csv"

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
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


def build_domain_dataset(domain, img_dir, csv_path, transform):
    if domain == "NIH":
        return xrv.datasets.NIH_Dataset(
            imgpath=img_dir, csvpath=csv_path, transform=transform,
            views=["PA", "AP"], unique_patients=False
        )
    elif domain == "PadChest":
        return xrv.datasets.PC_Dataset(
            imgpath=img_dir, csvpath=csv_path, transform=transform,
            views=["PA", "AP"], unique_patients=False
        )
    else:
        raise ValueError(f"Unsupported adaptation domain: {domain}")


# ==========================================
# Main Runner
# ==========================================
def main():
    args = parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    summary_path = os.path.join(args.output_dir, "cross_domain_sweep_results.csv")

    transform = transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(224)
    ])

    # 1. Build All 3 Test Datasets & Loaders
    print("=" * 80)
    print("INITIALIZING TEST SETS (CHEXPERT VALID, NIH 20K, PADCHEST 20K)")
    print("=" * 80)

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

    chex_root = os.path.join(args.data_root, "chexpert")
    chex_csv = os.path.join(chex_root, "CheXpert-v1.0-small", "valid.csv")
    if not os.path.exists(chex_csv):
        chex_csv = os.path.join(chex_root, "valid.csv")
    first_path = str(pd.read_csv(chex_csv, nrows=1)["Path"].iloc[0])
    chex_imgpath = chex_root if first_path.startswith("CheXpert-v1.0-small") else os.path.dirname(chex_csv)
    chex_test_ds = xrv.datasets.CheX_Dataset(
        imgpath=chex_imgpath, csvpath=chex_csv, transform=transform,
        views=["PA", "AP"], unique_patients=False
    )

    test_datasets = {
        "CheXpert": chex_test_ds,
        "NIH": nih_test_ds,
        "PadChest": pc_test_ds
    }

    test_loaders = {}
    for d_name, ds in test_datasets.items():
        ds_indices = [ds.pathologies.index(p) for p in EVAL_PATHOLOGIES]
        loader = DataLoader(
            ds, batch_size=args.eval_batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True
        )
        test_loaders[d_name] = (loader, ds_indices)
        print(f"  Loaded {d_name:<10} Test Set: {len(ds):>6,} frontal scans")

    results = []

    def record_and_save(adapt_domain, size, method, domain_metrics, zs_baselines):
        for eval_domain, (auc, bacc, per_cls) in domain_metrics.items():
            row = {
                "Adapt_Domain": adapt_domain,
                "Cohort_Size": size,
                "Method": method,
                "Eval_Domain": eval_domain,
                "Macro_AUROC": auc,
                "Macro_BAcc": bacc,
                "Delta_AUROC": auc - zs_baselines[eval_domain]
            }
            for p_name, p_auc in per_cls.items():
                row[f"AUROC_{p_name}"] = p_auc
            results.append(row)
        pd.DataFrame(results).to_csv(summary_path, index=False)

    # 2. Evaluate Pretrained Zero-Shot Baseline Across All 3 Domains
    print("\n" + "=" * 80)
    print("EVALUATING PRETRAINED ZERO-SHOT BASELINE (CHEXPERT WEIGHTS)")
    print("=" * 80)
    base_model = xrv.models.DenseNet(weights="densenet121-res224-chex").to(device)
    zs_model = DenseNetLoRAWrapped(base_model, EVAL_PATHOLOGIES)
    zs_metrics = evaluate_all_domains(zs_model, test_loaders, EVAL_PATHOLOGIES, device)
    zs_baselines = {d: m[0] for d, m in zs_metrics.items()}

    for d_name, (auc, bacc, _) in zs_metrics.items():
        print(f"  Zero-Shot -> {d_name:<10} | Macro AUROC: {auc:.4f} | Macro BAcc: {bacc:.4f}")
    record_and_save("None", 0, "Zero-Shot", zs_metrics, zs_baselines)

    # 3. Run Multi-Scale Adaptation Sweeps for Both NIH & PadChest
    domain_configs = [
        {
            "name": "NIH",
            "img_dir": nih_img_dir,
            "data_dir": os.path.join(args.data_root, "nih"),
            "prefix": "nih",
            "pid_col": "Patient ID"
        },
        {
            "name": "PadChest",
            "img_dir": pc_img_dir,
            "data_dir": os.path.join(args.data_root, "padchest"),
            "prefix": "padchest",
            "pid_col": "PatientID"
        }
    ]

    for cfg in domain_configs:
        adapt_domain = cfg["name"]
        for size in args.sizes:
            step_t0 = time.time()
            print("\n" + "=" * 80)
            print(f"ADAPTING ON {adapt_domain.upper()} | COHORT SIZE N = {size}")
            print("=" * 80)

            adapt_csv = os.path.join(cfg["data_dir"], f"{cfg['prefix']}_adapt_split_{size}.csv")
            train_csv, val_csv = split_adapt_patient_disjoint(adapt_csv, cfg["pid_col"], val_ratio=0.20)

            train_ds = build_domain_dataset(adapt_domain, cfg["img_dir"], train_csv, transform)
            val_ds = build_domain_dataset(adapt_domain, cfg["img_dir"], val_csv, transform)

            target_indices = [train_ds.pathologies.index(p) for p in EVAL_PATHOLOGIES]
            val_target_indices = [val_ds.pathologies.index(p) for p in EVAL_PATHOLOGIES]

            pos_weights = compute_pos_weights_from_dataset(train_ds, target_indices, device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights, reduction="none")

            train_loader = DataLoader(
                train_ds, batch_size=args.train_batch_size, shuffle=True,
                num_workers=args.num_workers, pin_memory=True, drop_last=True
            )
            val_loader = DataLoader(
                val_ds, batch_size=args.eval_batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True
            )

            # ----------------------------------------------------
            # Method A: Linear Probing
            # ----------------------------------------------------
            print(f"--- [1/2] Linear Probing ({adapt_domain}, N={size}) ---")
            probe_base = xrv.models.DenseNet(weights="densenet121-res224-chex")
            probe_model = DenseNetLinearProbe(probe_base, EVAL_PATHOLOGIES).to(device)
            optimizer = torch.optim.AdamW(probe_model.classifier.parameters(), lr=args.probe_lr, weight_decay=1e-3)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
            scaler = torch.amp.GradScaler(enabled=True)

            best_auc = -1.0
            best_state = None
            patience_counter = 0

            for epoch in range(1, args.epochs + 1):
                _ = train_epoch(probe_model, train_loader, optimizer, criterion, scaler, device, target_indices)
                val_auc, _, _ = evaluate_model(probe_model, val_loader, val_target_indices, EVAL_PATHOLOGIES, device)
                scheduler.step()

                if val_auc > best_auc:
                    best_auc = val_auc
                    best_state = {k: v.cpu() for k, v in probe_model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= args.patience:
                        break

            probe_ckpt_path = os.path.join(args.output_dir, f"lp_{cfg['prefix']}_{size}.pt")
            torch.save(best_state, probe_ckpt_path)

            probe_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            probe_metrics = evaluate_all_domains(probe_model, test_loaders, EVAL_PATHOLOGIES, device)
            for d_name, (auc, bacc, _) in probe_metrics.items():
                delta = auc - zs_baselines[d_name]
                print(f"  LP ({adapt_domain} N={size:>5}) -> Eval {d_name:<8} | AUROC: {auc:.4f} (Δ: {delta:+.4f}) | BAcc: {bacc:.4f}")
            record_and_save(adapt_domain, size, "Linear Probe", probe_metrics, zs_baselines)

            # ----------------------------------------------------
            # Method B: LoRA Adaptation
            # ----------------------------------------------------
            print(f"\n--- [2/2] LoRA Adaptation ({adapt_domain}, N={size}) ---")
            lora_base = xrv.models.DenseNet(weights="densenet121-res224-chex")
            lora_wrapped = DenseNetLoRAWrapped(lora_base, EVAL_PATHOLOGIES)
            lora_config = LoraConfig(
                r=8, lora_alpha=16, target_modules=["conv1", "conv2"],
                lora_dropout=0.05, bias="none"
            )
            lora_model = get_peft_model(lora_wrapped, lora_config).to(device)

            for param in lora_model.base_model.model.base_model.classifier.parameters():
                param.requires_grad = True

            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, lora_model.parameters()),
                lr=args.lora_lr, weight_decay=1e-2
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
            scaler = torch.amp.GradScaler(enabled=True)

            best_auc = -1.0
            best_lora_dir = os.path.join(args.output_dir, f"lora_{cfg['prefix']}_{size}")
            patience_counter = 0

            for epoch in range(1, args.epochs + 1):
                _ = train_epoch(lora_model, train_loader, optimizer, criterion, scaler, device, target_indices)
                val_auc, _, _ = evaluate_model(lora_model, val_loader, val_target_indices, EVAL_PATHOLOGIES, device)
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

            lora_metrics = evaluate_all_domains(eval_lora_model, test_loaders, EVAL_PATHOLOGIES, device)
            for d_name, (auc, bacc, _) in lora_metrics.items():
                delta = auc - zs_baselines[d_name]
                print(f"  LoRA ({adapt_domain} N={size:>5}) -> Eval {d_name:<8} | AUROC: {auc:.4f} (Δ: {delta:+.4f}) | BAcc: {bacc:.4f}")
            record_and_save(adapt_domain, size, "LoRA", lora_metrics, zs_baselines)

            # Clean up temporary 80/20 split CSVs
            for f in [train_csv, val_csv]:
                if os.path.exists(f):
                    os.remove(f)

            elapsed_step = (time.time() - step_t0) / 60.0
            print(f"\n[Completed {adapt_domain} N={size} in {elapsed_step:.1f} min | Total elapsed: {(time.time() - t0)/60.0:.1f} min]")

    # 4. Final Cross-Domain Pivot Summary
    df_results = pd.DataFrame(results)
    print("\n" + "=" * 90)
    print("FINAL CROSS-DOMAIN SAMPLE EFFICIENCY MATRIX (MACRO AUROC)")
    print("=" * 90)
    pivot = df_results.pivot_table(
        index=["Adapt_Domain", "Cohort_Size", "Method"],
        columns="Eval_Domain",
        values="Macro_AUROC"
    )
    print(pivot.round(4).to_string())
    print(f"\nSaved full results (including per-pathology AUROCs & Δ AUROC) to: {summary_path}")


if __name__ == "__main__":
    main()
