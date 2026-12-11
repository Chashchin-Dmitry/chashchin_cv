from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import ExperimentConfig, SCANOBJECTNN_CLASSES, get_output_paths
from src.dataset import load_h5_split, normalize_point_cloud


def compute_axis_extents(
    data: np.ndarray,
    labels: np.ndarray,
    target_classes: list[str],
) -> dict[str, dict[str, float]]:
    extents: dict[str, dict[str, float]] = {}
    for cls_name in target_classes:
        if cls_name not in SCANOBJECTNN_CLASSES:
            continue
        cls_id = SCANOBJECTNN_CLASSES.index(cls_name)
        mask = labels == cls_id
        if not np.any(mask):
            continue
        pts = data[mask]
        spans = np.ptp(pts, axis=1)  # (M, 3)
        extents[cls_name] = {
            "count": int(mask.sum()),
            "mean_span_x": float(np.mean(spans[:, 0])),
            "mean_span_y": float(np.mean(spans[:, 1])),
            "mean_span_z": float(np.mean(spans[:, 2])),
        }
    return extents


def plot_axis_verification(
    data: np.ndarray,
    labels: np.ndarray,
    out_path: Path,
    vertical_axis: str = "y",
) -> None:
    target_classes = ["chair", "door", "table", "cabinet", "toilet"]
    chosen_indices = []
    for cname in target_classes:
        cid = SCANOBJECTNN_CLASSES.index(cname)
        matches = np.where(labels == cid)[0]
        if len(matches) > 0:
            chosen_indices.append((cname, int(matches[0])))

    fig, axes = plt.subplots(len(chosen_indices), 3, figsize=(12, 3.0 * len(chosen_indices)))
    if len(chosen_indices) == 1:
        axes = axes[np.newaxis, :]

    projections = [
        ("XY (X vs Y)", 0, 1, "X", "Y"),
        ("XZ (X vs Z)", 0, 2, "X", "Z"),
        ("ZY (Z vs Y)", 2, 1, "Z", "Y"),
    ]

    for row_idx, (cname, sample_idx) in enumerate(chosen_indices):
        pts = normalize_point_cloud(data[sample_idx])
        for col_idx, (title, ax_i, ax_j, xl, yl) in enumerate(projections):
            ax = axes[row_idx, col_idx]
            color_coord = pts[:, 1] if vertical_axis == "y" else pts[:, 2]
            ax.scatter(pts[:, ax_i], pts[:, ax_j], c=color_coord, cmap="viridis", s=4, alpha=0.8)
            ax.set_aspect("equal")
            ax.set_xlim(-1.05, 1.05)
            ax.set_ylim(-1.05, 1.05)
            ax.grid(alpha=0.25, linestyle="--")
            if row_idx == 0:
                ax.set_title(title, fontsize=11, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(f"{cname}\n{yl}", fontsize=10, fontweight="bold")
            else:
                ax.set_ylabel(yl, fontsize=9)
            ax.set_xlabel(xl, fontsize=9)

    fig.suptitle(
        f"ScanObjectNN OBJ_ONLY Orthographic Projections (colored by '{vertical_axis}' axis)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_samples(
    data: np.ndarray,
    labels: np.ndarray,
    out_path: Path,
    vertical_axis: str = "y",
) -> None:
    sample_classes = ["chair", "table", "sofa", "bed", "display", "bag"]
    fig = plt.figure(figsize=(13, 8))
    for i, cname in enumerate(sample_classes, start=1):
        cid = SCANOBJECTNN_CLASSES.index(cname)
        matches = np.where(labels == cid)[0]
        idx = int(matches[0]) if len(matches) > 0 else i
        pts = normalize_point_cloud(data[idx])[:1024]

        ax = fig.add_subplot(2, 3, i, projection="3d")
        if vertical_axis == "y":
            # Map data (x, z, y) -> mpl (X, Y, Z) so vertical axis Y points up visually
            ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1], c=pts[:, 1], cmap="plasma", s=5, alpha=0.85)
            ax.set_xlabel("X")
            ax.set_ylabel("Z")
            ax.set_zlabel("Y (up)")
        else:
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=pts[:, 2], cmap="plasma", s=5, alpha=0.85)
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z (up)")
        ax.set_title(f"{cname} (n={len(matches)})", fontsize=11, fontweight="bold")
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        ax.view_init(elev=22, azim=42)

    fig.suptitle("ScanObjectNN (OBJ_ONLY) — Sample Point Clouds (1024 pts)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = ExperimentConfig()
    parser = argparse.ArgumentParser(description="Inspect ScanObjectNN OBJ_ONLY dataset and vertical axis")
    parser.add_argument("--data-dir", type=Path, default=Path(cfg.data_dir))
    parser.add_argument("--out-dir", type=Path, default=Path(cfg.out_dir))
    parser.add_argument("--vertical-axis", choices=["y", "z"], default=cfg.vertical_axis)
    args = parser.parse_args()

    paths = get_output_paths(args.out_dir)
    train_data, train_labels = load_h5_split(args.data_dir / cfg.train_h5)
    test_data, test_labels = load_h5_split(args.data_dir / cfg.test_h5)

    train_counts = {
        SCANOBJECTNN_CLASSES[i]: int((train_labels == i).sum())
        for i in range(len(SCANOBJECTNN_CLASSES))
    }
    test_counts = {
        SCANOBJECTNN_CLASSES[i]: int((test_labels == i).sum())
        for i in range(len(SCANOBJECTNN_CLASSES))
    }

    extents = compute_axis_extents(
        train_data, train_labels, ["chair", "door", "table", "cabinet", "toilet", "bed"]
    )

    stats = {
        "dataset": cfg.dataset_name,
        "train_count": int(len(train_labels)),
        "test_count": int(len(test_labels)),
        "points_per_object_raw": int(train_data.shape[1]),
        "num_classes": len(SCANOBJECTNN_CLASSES),
        "configured_vertical_axis": args.vertical_axis,
        "train_class_counts": train_counts,
        "test_class_counts": test_counts,
        "upright_class_spans_raw": extents,
    }

    stats_path = paths["results"] / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_axis_verification(
        train_data,
        train_labels,
        paths["figures"] / "axis_verification.png",
        vertical_axis=args.vertical_axis,
    )
    plot_dataset_samples(
        train_data,
        train_labels,
        paths["figures"] / "dataset_samples.png",
        vertical_axis=args.vertical_axis,
    )

    print(f"Train samples: {len(train_labels)}, Test samples: {len(test_labels)}")
    print(f"Configured vertical axis: {args.vertical_axis}")
    print("Mean coordinate spans for upright classes (raw units):")
    for cname, vals in extents.items():
        print(
            f"  {cname:8s} (n={vals['count']:3d}): "
            f"X={vals['mean_span_x']:.3f}, Y={vals['mean_span_y']:.3f}, Z={vals['mean_span_z']:.3f}"
        )
    print(f"Saved stats -> {stats_path}")
    print(f"Saved axis verification -> {paths['figures'] / 'axis_verification.png'}")
    print(f"Saved sample objects -> {paths['figures'] / 'dataset_samples.png'}")


if __name__ == "__main__":
    main()
