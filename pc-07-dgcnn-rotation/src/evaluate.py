from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import ExperimentConfig
from src.dataset import ScanObjectNNDataset
from src.model import DGCNNClassifier
from src.train import evaluate_loader


def evaluate_checkpoint_rotations(
    checkpoint_path: Path,
    test_data: np.ndarray,
    test_labels: np.ndarray,
    cfg: ExperimentConfig,
    device: str,
    save_predictions_dir: Path | None = None,
) -> Dict[str, object]:
    """Evaluate a saved checkpoint across all configured rotation angles on the test set."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = DGCNNClassifier(
        num_classes=cfg.num_classes,
        k=cfg.k,
        emb_dims=cfg.emb_dims,
        dropout=cfg.dropout,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    criterion = nn.CrossEntropyLoss()

    angle_results: Dict[str, Dict[str, object]] = {}
    latencies_ms = []

    for angle in cfg.angles:
        test_ds = ScanObjectNNDataset(
            data=test_data,
            labels=test_labels,
            num_points=cfg.num_points,
            split="test",
            aug_mode=ckpt.get("aug_mode", "no_rot_aug"),
            vertical_axis=cfg.vertical_axis,
            eval_angle_deg=float(angle),
            subsample_seed=cfg.split_seed + 20_000,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=min(cfg.batch_size, len(test_ds)),
            shuffle=False,
            drop_last=False,
            num_workers=cfg.num_workers,
            pin_memory=(device == "cuda"),
        )

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        test_loss, metrics, y_true, y_pred, y_probs = evaluate_loader(
            model, test_loader, criterion, device=device, num_classes=cfg.num_classes
        )
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ms_per_sample = (dt * 1000.0) / max(1, len(test_ds))
        latencies_ms.append(ms_per_sample)

        angle_key = str(angle)
        angle_results[angle_key] = {
            "angle_deg": angle,
            "test_loss": float(test_loss),
            "overall_accuracy": float(metrics["overall_accuracy"]),
            "mean_class_accuracy": float(metrics["mean_class_accuracy"]),
            "macro_f1": float(metrics["macro_f1"]),
            "per_class_accuracy": metrics["per_class_accuracy"],
            "per_class_f1": metrics["per_class_f1"],
            "confusion_matrix": metrics["confusion_matrix"],
            "inference_ms_per_sample": float(ms_per_sample),
        }

        if save_predictions_dir is not None:
            save_predictions_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                save_predictions_dir / f"preds_angle{angle}.npz",
                y_true=y_true,
                y_pred=y_pred,
                y_probs=y_probs,
            )

    return {
        "angles": angle_results,
        "mean_inference_ms_per_sample": float(np.mean(latencies_ms)),
    }
