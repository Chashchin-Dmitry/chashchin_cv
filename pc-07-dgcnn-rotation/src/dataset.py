from __future__ import annotations

from pathlib import Path
from typing import Tuple

import h5py
import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset


def normalize_point_cloud(points: np.ndarray) -> np.ndarray:
    """Center point cloud at origin and scale into unit sphere."""
    pts = points.astype(np.float32, copy=True)
    centroid = np.mean(pts, axis=0, keepdims=True)
    pts -= centroid
    max_norm = float(np.max(np.linalg.norm(pts, axis=1)))
    if max_norm > 1e-8:
        pts /= max_norm
    return pts


def rotate_point_cloud(points: np.ndarray, angle_deg: float, axis: str = "y") -> np.ndarray:
    """Rotate point cloud around specified vertical axis ('y' or 'z') by angle_deg."""
    if abs(angle_deg) < 1e-9:
        return points.astype(np.float32, copy=True)
    theta = np.deg2rad(angle_deg)
    c, s = float(np.cos(theta)), float(np.sin(theta))
    axis_l = axis.lower()
    if axis_l == "y":
        rot = np.array(
            [
                [c, 0.0, s],
                [0.0, 1.0, 0.0],
                [-s, 0.0, c],
            ],
            dtype=np.float32,
        )
    elif axis_l == "z":
        rot = np.array(
            [
                [c, -s, 0.0],
                [s, c, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    else:
        raise ValueError(f"Unsupported vertical axis '{axis}'. Expected 'y' or 'z'.")
    return (points @ rot.T).astype(np.float32)


def canonicalize_yaw(points: np.ndarray, axis: str = "y") -> np.ndarray:
    """Put the horizontal principal axis on +X by a rotation around the vertical axis.

    ScanObjectNN objects stand upright, but their heading in the room is arbitrary.
    A later yaw is then not a new pose relative to training, and a model trained
    without rotation augmentation does not lose accuracy. This frame is shared by
    train and test. The 180-degree PCA flip is fixed by the sign of the third
    moment, so the heading is unique. The protocol rotation is applied afterwards.
    """
    pts = points.astype(np.float32, copy=True)
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    axis_l = axis.lower()
    if axis_l == "y":
        horizontal = centered[:, [0, 2]]
    elif axis_l == "z":
        horizontal = centered[:, [0, 1]]
    else:
        raise ValueError(f"Unsupported vertical axis '{axis}'. Expected 'y' or 'z'.")

    cov = horizontal.T @ horizontal
    eigenvalues, eigenvectors = np.linalg.eigh(cov.astype(np.float64))
    principal = eigenvectors[:, int(np.argmax(eigenvalues))].astype(np.float64)
    if axis_l == "y":
        theta = float(np.degrees(np.arctan2(principal[1], principal[0])))
    else:
        # Z-rotation sends (x, y) to (c x - s y, s x + c y). Align (vx, vy) to +X.
        theta = float(np.degrees(np.arctan2(-principal[1], principal[0])))
    aligned = rotate_point_cloud(pts, theta, axis=axis_l)
    proj = aligned[:, 0] - float(np.mean(aligned[:, 0]))
    if float(np.mean(proj ** 3)) < 0.0:
        aligned = rotate_point_cloud(aligned, 180.0, axis=axis_l)
    return aligned


def load_h5_split(h5_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load point clouds and integer labels from a ScanObjectNN .h5 file."""
    path = Path(h5_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    with h5py.File(path, "r") as f:
        data = np.asarray(f["data"][:], dtype=np.float32)
        labels = np.asarray(f["label"][:], dtype=np.int64).reshape(-1)
    if data.ndim != 3 or data.shape[2] != 3:
        raise ValueError(f"Unexpected data shape {data.shape} in {path}; expected (N, P, 3)")
    return data, labels


def make_stratified_split(
    labels: np.ndarray,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create deterministic stratified train_sub / val indices from official train labels."""
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    indices = np.arange(len(labels))
    train_idx, val_idx = next(splitter.split(indices, labels))
    return train_idx.astype(np.int64), val_idx.astype(np.int64)


class ScanObjectNNDataset(Dataset):
    """Point cloud dataset supporting deterministic eval subsampling and rotation control."""

    def __init__(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        num_points: int = 1024,
        split: str = "train",
        aug_mode: str = "no_rot_aug",
        vertical_axis: str = "y",
        eval_angle_deg: float = 0.0,
        subsample_seed: int = 42,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split '{split}'")
        if aug_mode not in {"no_rot_aug", "with_rot_aug"}:
            raise ValueError(f"Invalid aug_mode '{aug_mode}'")

        raw = np.asarray(data, dtype=np.float32)
        self.data = np.stack([canonicalize_yaw(cloud, vertical_axis) for cloud in raw], axis=0)
        self.labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        self.num_points = int(num_points)
        self.split = split
        self.aug_mode = aug_mode
        self.vertical_axis = vertical_axis.lower()
        self.eval_angle_deg = float(eval_angle_deg)

        # Deterministic fixed subsampling indices for val and test so every angle & model
        # sees the exact same point clouds.
        self.fixed_indices: np.ndarray | None = None
        if self.split in {"val", "test"}:
            n_samples, total_pts, _ = self.data.shape
            fixed = np.empty((n_samples, self.num_points), dtype=np.int64)
            for i in range(n_samples):
                rng = np.random.default_rng(subsample_seed + i)
                replace = total_pts < self.num_points
                fixed[i] = rng.choice(total_pts, size=self.num_points, replace=replace)
            self.fixed_indices = fixed

    def __len__(self) -> int:
        return len(self.labels)

    def _subsample(self, pts: np.ndarray, idx: int) -> np.ndarray:
        total_pts = pts.shape[0]
        if self.fixed_indices is not None:
            choice = self.fixed_indices[idx]
            return pts[choice]
        replace = total_pts < self.num_points
        choice = np.random.choice(total_pts, size=self.num_points, replace=replace)
        return pts[choice]

    def _augment_train(self, pts: np.ndarray) -> np.ndarray:
        if self.aug_mode == "with_rot_aug":
            angle = float(np.random.uniform(0.0, 360.0))
            pts = rotate_point_cloud(pts, angle_deg=angle, axis=self.vertical_axis)

        # Mild scale + shift + jitter (no rotation in no_rot_aug)
        scale = float(np.random.uniform(0.85, 1.15))
        shift = np.random.uniform(-0.1, 0.1, size=(1, 3)).astype(np.float32)
        jitter = np.clip(
            np.random.normal(0.0, 0.01, size=pts.shape),
            -0.03,
            0.03,
        ).astype(np.float32)
        pts = pts * scale + shift + jitter
        return pts.astype(np.float32)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pts = self._subsample(self.data[idx], idx)
        pts = normalize_point_cloud(pts)

        if self.split == "train":
            pts = self._augment_train(pts)
        elif abs(self.eval_angle_deg) > 1e-9:
            pts = rotate_point_cloud(pts, angle_deg=self.eval_angle_deg, axis=self.vertical_axis)

        # Return (3, N) for DGCNN
        pts_tensor = torch.from_numpy(pts.T.copy()).float()
        label_tensor = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return pts_tensor, label_tensor


def make_smoke_test_data(
    n_train: int = 64,
    n_test: int = 24,
    num_points: int = 512,
    num_classes: int = 4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate small asymmetric 3D shapes (broken symmetry in X/Z) for fast smoke tests."""
    rng = np.random.default_rng(seed)

    def sample_shape(cls_id: int) -> np.ndarray:
        # Each synthetic class is intentionally asymmetric in the horizontal plane (X vs Z)
        # so that 90/180 deg rotations create a real signal in smoke tests too.
        pts = np.zeros((num_points, 3), dtype=np.float32)
        if cls_id == 0:
            # L-bracket along +X and +Y
            half = num_points // 2
            pts[:half, 0] = rng.uniform(0.0, 1.0, half)
            pts[:half, 1] = rng.uniform(-0.2, 0.2, half)
            pts[:half, 2] = rng.uniform(-0.1, 0.1, half)
            pts[half:, 0] = rng.uniform(-0.1, 0.1, num_points - half)
            pts[half:, 1] = rng.uniform(0.0, 1.0, num_points - half)
            pts[half:, 2] = rng.uniform(-0.1, 0.1, num_points - half)
        elif cls_id == 1:
            # Asymmetric tall slab shifted in +X
            pts[:, 0] = rng.uniform(0.2, 0.9, num_points)
            pts[:, 1] = rng.uniform(-0.9, 0.9, num_points)
            pts[:, 2] = rng.uniform(-0.15, 0.15, num_points)
        elif cls_id == 2:
            # Tilted wedge along +Z
            t = rng.uniform(0.0, 1.0, num_points)
            pts[:, 0] = rng.uniform(-0.2, 0.2, num_points)
            pts[:, 1] = t - 0.5
            pts[:, 2] = 0.7 * t + rng.normal(0.0, 0.05, num_points)
        else:
            # Offset ellipsoid in -X, +Y
            u = rng.normal(0.0, 1.0, (num_points, 3))
            u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-8
            pts = u * np.array([0.35, 0.75, 0.25], dtype=np.float32)
            pts += np.array([-0.5, 0.25, 0.0], dtype=np.float32)
        pts += rng.normal(0.0, 0.02, size=pts.shape).astype(np.float32)
        return pts.astype(np.float32)

    train_data = np.stack([sample_shape(i % num_classes) for i in range(n_train)], axis=0)
    train_labels = np.array([i % num_classes for i in range(n_train)], dtype=np.int64)
    test_data = np.stack([sample_shape(i % num_classes) for i in range(n_test)], axis=0)
    test_labels = np.array([i % num_classes for i in range(n_test)], dtype=np.int64)
    return train_data, train_labels, test_data, test_labels
