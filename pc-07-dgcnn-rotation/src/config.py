from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List


SCANOBJECTNN_CLASSES: List[str] = [
    "bag",
    "bed",
    "bin",
    "box",
    "cabinet",
    "chair",
    "desk",
    "display",
    "door",
    "pillow",
    "shelf",
    "sink",
    "sofa",
    "table",
    "toilet",
]

SMOKE_TEST_CLASSES: List[str] = [
    "cube",
    "sphere",
    "cylinder",
    "pyramid",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ExperimentConfig:
    """Central experiment configuration for Variant 7 (DGCNN on ScanObjectNN)."""

    # Dataset
    dataset_name: str = "ScanObjectNN_OBJ_ONLY"
    data_dir: str = str(PROJECT_ROOT / "data" / "h5_files" / "main_split_nobg")
    train_h5: str = "training_objectdataset.h5"
    test_h5: str = "test_objectdataset.h5"
    num_classes: int = 15
    num_points: int = 1024
    val_ratio: float = 0.15
    split_seed: int = 42

    # Coordinate system & rotation protocol
    vertical_axis: str = "y"
    angles: List[int] = field(default_factory=lambda: [0, 30, 60, 90, 180])
    modes: List[str] = field(default_factory=lambda: ["no_rot_aug", "with_rot_aug"])

    # DGCNN architecture
    k: int = 20
    emb_dims: int = 1024
    dropout: float = 0.5

    # Training
    seeds: List[int] = field(default_factory=lambda: [42, 123, 2026])
    epochs: int = 150
    batch_size: int = 32
    lr: float = 1e-3
    eta_min: float = 1e-5
    weight_decay: float = 1e-4
    optimizer: str = "AdamW"
    scheduler: str = "CosineAnnealingLR"
    num_workers: int = 0

    # Output directories
    out_dir: str = str(PROJECT_ROOT)

    def to_dict(self) -> dict:
        return asdict(self)


def get_output_paths(out_dir: str | Path) -> dict[str, Path]:
    base = Path(out_dir)
    checkpoints_dir = base / "checkpoints"
    results_dir = base / "results"
    figures_dir = base / "figures"
    for p in (checkpoints_dir, results_dir, figures_dir):
        p.mkdir(parents=True, exist_ok=True)
    return {
        "base": base,
        "checkpoints": checkpoints_dir,
        "results": results_dir,
        "figures": figures_dir,
    }


def resolve_device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
