from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import ExperimentConfig
from src.dataset import ScanObjectNNDataset
from src.metrics import compute_classification_metrics
from src.model import DGCNNClassifier, count_parameters


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    num_classes: int,
) -> Tuple[float, Dict[str, object], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_targets = []
    all_preds = []
    all_probs = []

    for pts, labels in loader:
        pts = pts.to(device, non_blocking=(device == "cuda"))
        labels = labels.to(device, non_blocking=(device == "cuda"))
        logits = model(pts)
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_items += bs
        all_targets.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    y_probs = np.concatenate(all_probs, axis=0)
    avg_loss = total_loss / max(1, total_items)
    metrics = compute_classification_metrics(y_true, y_pred, num_classes=num_classes)
    return avg_loss, metrics, y_true, y_pred, y_probs


def train_single_run(
    train_data: np.ndarray,
    train_labels: np.ndarray,
    val_data: np.ndarray,
    val_labels: np.ndarray,
    aug_mode: str,
    seed: int,
    cfg: ExperimentConfig,
    checkpoint_path: Path,
    device: str,
) -> Dict[str, object]:
    """Train DGCNN for one (aug_mode, seed) and save best checkpoint by validation OA."""
    set_reproducible_seed(seed)

    train_ds = ScanObjectNNDataset(
        data=train_data,
        labels=train_labels,
        num_points=cfg.num_points,
        split="train",
        aug_mode=aug_mode,
        vertical_axis=cfg.vertical_axis,
        subsample_seed=seed,
    )
    val_ds = ScanObjectNNDataset(
        data=val_data,
        labels=val_labels,
        num_points=cfg.num_points,
        split="val",
        aug_mode=aug_mode,
        vertical_axis=cfg.vertical_axis,
        subsample_seed=cfg.split_seed + 10_000,
    )

    drop_last_train = len(train_ds) >= cfg.batch_size
    train_loader = DataLoader(
        train_ds,
        batch_size=min(cfg.batch_size, len(train_ds)),
        shuffle=True,
        drop_last=drop_last_train,
        num_workers=cfg.num_workers,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(cfg.batch_size, len(val_ds)),
        shuffle=False,
        drop_last=False,
        num_workers=cfg.num_workers,
        pin_memory=(device == "cuda"),
    )

    model = DGCNNClassifier(
        num_classes=cfg.num_classes,
        k=cfg.k,
        emb_dims=cfg.emb_dims,
        dropout=cfg.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, cfg.epochs),
        eta_min=cfg.eta_min,
    )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history = {
        "epoch": [],
        "lr": [],
        "train_loss": [],
        "train_oa": [],
        "val_loss": [],
        "val_oa": [],
        "val_macc": [],
        "val_macro_f1": [],
    }

    best_val_oa = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    t_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        total_train = 0
        correct_train = 0

        for pts, labels in train_loader:
            pts = pts.to(device, non_blocking=(device == "cuda"))
            labels = labels.to(device, non_blocking=(device == "cuda"))

            optimizer.zero_grad(set_to_none=True)
            logits = model(pts)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            total_train += bs
            correct_train += int((logits.argmax(dim=1) == labels).sum().item())

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        train_loss = running_loss / max(1, total_train)
        train_oa = correct_train / max(1, total_train)

        val_loss, val_metrics, _, _, _ = evaluate_loader(
            model, val_loader, criterion, device=device, num_classes=cfg.num_classes
        )
        val_oa = float(val_metrics["overall_accuracy"])

        history["epoch"].append(epoch)
        history["lr"].append(current_lr)
        history["train_loss"].append(train_loss)
        history["train_oa"].append(train_oa)
        history["val_loss"].append(val_loss)
        history["val_oa"].append(val_oa)
        history["val_macc"].append(float(val_metrics["mean_class_accuracy"]))
        history["val_macro_f1"].append(float(val_metrics["macro_f1"]))

        improved = (val_oa > best_val_oa + 1e-9) or (
            abs(val_oa - best_val_oa) <= 1e-9 and val_loss < best_val_loss
        )
        if improved:
            best_val_oa = val_oa
            best_val_loss = val_loss
            best_epoch = epoch
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "aug_mode": aug_mode,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_val_oa": best_val_oa,
                    "best_val_loss": best_val_loss,
                    "config": cfg.to_dict(),
                },
                checkpoint_path,
            )

        if epoch == 1 or epoch % 25 == 0 or epoch == cfg.epochs:
            print(
                f"  [{aug_mode} | seed={seed}] Epoch {epoch:3d}/{cfg.epochs} | "
                f"train_loss={train_loss:.4f} train_oa={train_oa:.4f} | "
                f"val_loss={val_loss:.4f} val_oa={val_oa:.4f} (best={best_val_oa:.4f}@{best_epoch})"
            )

    train_wall_sec = time.perf_counter() - t_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        if device == "cuda"
        else 0.0
    )

    return {
        "aug_mode": aug_mode,
        "seed": seed,
        "num_parameters": count_parameters(model),
        "best_epoch": best_epoch,
        "best_val_oa": best_val_oa,
        "best_val_loss": best_val_loss,
        "train_wall_sec": train_wall_sec,
        "peak_vram_mb": peak_vram_mb,
        "checkpoint_path": str(checkpoint_path),
        "history": history,
    }
