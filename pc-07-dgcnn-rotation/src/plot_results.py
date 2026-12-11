from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import ExperimentConfig, get_output_paths
from src.dataset import canonicalize_yaw, rotate_point_cloud


MODE_LABELS = {
    "no_rot_aug": "DGCNN (no rotation aug)",
    "with_rot_aug": "DGCNN (vertical rotation aug)",
}
MODE_COLORS = {
    "no_rot_aug": "#1f77b4",
    "with_rot_aug": "#d62728",
}


def load_run_records(results_dir: Path, modes: List[str], seeds: List[int]) -> Dict[str, List[dict]]:
    grouped: Dict[str, List[dict]] = {}
    for mode in modes:
        runs = []
        for seed in seeds:
            p = results_dir / f"run_{mode}_seed{seed}.json"
            if p.exists():
                runs.append(json.loads(p.read_text(encoding="utf-8")))
        if runs:
            grouped[mode] = runs
    return grouped


def plot_learning_curves(grouped_runs: Dict[str, List[dict]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax_loss, ax_oa = axes

    for mode, runs in grouped_runs.items():
        color = MODE_COLORS.get(mode, "#333333")
        label_base = MODE_LABELS.get(mode, mode)
        epochs = np.array(runs[0]["history"]["epoch"])

        tr_loss = np.array([r["history"]["train_loss"] for r in runs])
        va_loss = np.array([r["history"]["val_loss"] for r in runs])
        tr_oa = np.array([r["history"]["train_oa"] for r in runs])
        va_oa = np.array([r["history"]["val_oa"] for r in runs])

        ax_loss.plot(epochs, tr_loss.mean(axis=0), linestyle="--", color=color, alpha=0.65, label=f"{label_base} (train)")
        ax_loss.plot(epochs, va_loss.mean(axis=0), linewidth=2.2, color=color, label=f"{label_base} (val)")
        ax_loss.fill_between(
            epochs,
            va_loss.mean(axis=0) - va_loss.std(axis=0),
            va_loss.mean(axis=0) + va_loss.std(axis=0),
            color=color,
            alpha=0.15,
        )

        ax_oa.plot(epochs, tr_oa.mean(axis=0), linestyle="--", color=color, alpha=0.65, label=f"{label_base} (train)")
        ax_oa.plot(epochs, va_oa.mean(axis=0), linewidth=2.2, color=color, label=f"{label_base} (val)")
        ax_oa.fill_between(
            epochs,
            np.clip(va_oa.mean(axis=0) - va_oa.std(axis=0), 0, 1),
            np.clip(va_oa.mean(axis=0) + va_oa.std(axis=0), 0, 1),
            color=color,
            alpha=0.15,
        )

    ax_loss.set_title("Cross-Entropy Loss (Train & Validation)", fontsize=12, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend(fontsize=8.5)

    ax_oa.set_title("Overall Accuracy (Train & Validation)", fontsize=12, fontweight="bold")
    ax_oa.set_xlabel("Epoch")
    ax_oa.set_ylabel("Overall Accuracy")
    ax_oa.set_ylim(0.0, 1.02)
    ax_oa.grid(alpha=0.3)
    ax_oa.legend(fontsize=8.5)

    fig.suptitle("DGCNN Training Dynamics on ScanObjectNN (mean ± std across seeds)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_rotation_metrics(summary: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    metric_specs = [
        ("overall_accuracy", "Overall Accuracy (OA)"),
        ("mean_class_accuracy", "Mean Class Accuracy (mAcc)"),
        ("macro_f1", "Macro F1-score"),
    ]

    for ax, (m_key, m_title) in zip(axes, metric_specs):
        for mode, mdata in summary["modes"].items():
            angles = [int(k) for k in mdata["angles"].keys()]
            means = [mdata["angles"][str(a)][f"{m_key}_mean"] for a in angles]
            stds = [mdata["angles"][str(a)][f"{m_key}_std"] for a in angles]
            color = MODE_COLORS.get(mode, "#333333")
            ax.errorbar(
                angles,
                means,
                yerr=stds,
                marker="o",
                linewidth=2.2,
                capsize=4,
                color=color,
                label=MODE_LABELS.get(mode, mode),
            )
            y_offset = -13 if mode == "no_rot_aug" else 7
            for a, val in zip(angles, means):
                ax.annotate(f"{val:.2f}", (a, val), textcoords="offset points", xytext=(0, y_offset), ha="center", fontsize=8)

        ax.set_title(m_title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel(f"Rotation around '{summary['vertical_axis']}' axis (deg)")
        ax.set_ylabel("Score")
        ax.set_xticks([0, 30, 60, 90, 180])
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower left")

    fig.suptitle(
        f"Test Classification Quality vs Rotation Angle ({summary['dataset']})",
        fontsize=13.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    out_path: Path,
) -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.maximum(row_sums, 1e-8))

    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(7, 0.6 * n + 2), max(6, 0.55 * n + 1.5)))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted class", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("True class", fontsize=10.5, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold")

    for i in range(n):
        for j in range(n):
            val = cm_norm[i, j]
            if val >= 0.05 or i == j:
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color="white" if val > 0.5 else "black",
                    fontsize=7.5,
                )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_drop(summary: dict, out_path: Path) -> None:
    mode_key = "no_rot_aug" if "no_rot_aug" in summary["modes"] else next(iter(summary["modes"]))
    mdata = summary["modes"][mode_key]
    acc0 = np.array(mdata["angles"]["0"]["per_class_accuracy_mean"])
    acc90 = np.array(mdata["angles"]["90"]["per_class_accuracy_mean"])
    class_names = summary["class_names"]

    order = np.argsort(acc0 - acc90)
    y_pos = np.arange(len(class_names))
    height = 0.38

    fig, ax = plt.subplots(figsize=(10, max(5, 0.45 * len(class_names))))
    ax.barh(y_pos + height / 2, acc0[order], height=height, color="#1f77b4", label="0° (canonical)")
    ax.barh(y_pos - height / 2, acc90[order], height=height, color="#ff7f0e", label="90° rotated")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([class_names[i] for i in order], fontsize=9.5)
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Per-class Accuracy")
    ax.set_title(f"Per-Class Accuracy Drop from 0° to 90° ({MODE_LABELS.get(mode_key, mode_key)})", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_predictions_gallery(
    results_dir: Path,
    summary: dict,
    out_path: Path,
    seed0: int,
) -> None:
    bundle_path = results_dir / "test_points_1024.npz"
    p0_path = results_dir / f"predictions_no_rot_aug_seed{seed0}" / "preds_angle0.npz"
    p90_path = results_dir / f"predictions_no_rot_aug_seed{seed0}" / "preds_angle90.npz"
    p90_rot_path = results_dir / f"predictions_with_rot_aug_seed{seed0}" / "preds_angle90.npz"

    if not (bundle_path.exists() and p0_path.exists() and p90_path.exists()):
        print("[warn] Prediction archives missing; skipping predictions_gallery.png")
        return

    bundle = np.load(bundle_path)
    points_all = bundle["points"]
    labels_all = bundle["labels"]
    p0 = np.load(p0_path)
    p90 = np.load(p90_path)
    p90_rot = np.load(p90_rot_path) if p90_rot_path.exists() else None

    y_true = p0["y_true"]
    pred0 = p0["y_pred"]
    prob0 = p0["y_probs"]
    pred90 = p90["y_pred"]
    prob90 = p90["y_probs"]

    class_names = summary["class_names"]
    axis = summary["vertical_axis"]

    # Pick 8 diverse showcase items:
    # 4 correctly classified at 0° from distinct classes,
    # 4 rotated 90° from distinct classes where no_rot_aug fails (ideally fixed by with_rot_aug)
    correct_0 = np.where(pred0 == y_true)[0]
    if p90_rot is not None:
        fixed_90 = np.where((pred0 == y_true) & (pred90 != y_true) & (p90_rot["y_pred"] == y_true))[0]
    else:
        fixed_90 = np.array([], dtype=np.int64)
    failed_90 = np.where((pred0 == y_true) & (pred90 != y_true))[0]
    if len(failed_90) < 4:
        failed_90 = np.where(pred90 != y_true)[0]

    chosen_cards = []
    used_classes_0 = set()
    # Prefer expressive shapes first if available in correct_0
    preferred_0 = ["chair", "display", "table", "toilet", "bag", "sofa"]
    ordered_correct_0 = sorted(
        [int(i) for i in correct_0],
        key=lambda i: (
            preferred_0.index(class_names[int(y_true[i])])
            if class_names[int(y_true[i])] in preferred_0
            else 99,
            -float(prob0[i, pred0[i]]),
        ),
    )
    for idx in ordered_correct_0:
        c = int(y_true[idx])
        if c not in used_classes_0:
            chosen_cards.append((int(idx), 0, "no_rot_aug @ 0°", int(pred0[idx]), float(prob0[idx, pred0[idx]])))
            used_classes_0.add(c)
        if len(chosen_cards) == 4:
            break
    while len(chosen_cards) < 4 and len(correct_0) > len(chosen_cards):
        idx = int(correct_0[len(chosen_cards)])
        chosen_cards.append((idx, 0, "no_rot_aug @ 0°", int(pred0[idx]), float(prob0[idx, pred0[idx]])))

    used_idx_90 = set()
    used_classes_90 = set()
    candidates_90 = list(fixed_90) + [int(i) for i in failed_90 if int(i) not in set(fixed_90.tolist())]
    for idx in candidates_90:
        idx = int(idx)
        c = int(y_true[idx])
        if idx in used_idx_90 or c in used_classes_90:
            continue
        used_idx_90.add(idx)
        used_classes_90.add(c)
        chosen_cards.append((idx, 90, "no_rot_aug @ 90°", int(pred90[idx]), float(prob90[idx, pred90[idx]])))
        if len(chosen_cards) == 8:
            break

    # Fallback if fewer than 4 distinct failed classes
    for idx in candidates_90:
        if len(chosen_cards) == 8:
            break
        idx = int(idx)
        if idx in used_idx_90:
            continue
        used_idx_90.add(idx)
        chosen_cards.append((idx, 90, "no_rot_aug @ 90°", int(pred90[idx]), float(prob90[idx, pred90[idx]])))

    cursor = 0
    while len(chosen_cards) < 8 and cursor < len(labels_all):
        chosen_cards.append((cursor, 90, "no_rot_aug @ 90°", int(pred90[cursor]), float(prob90[cursor, pred90[cursor]])))
        cursor += 1

    fig = plt.figure(figsize=(16, 8.2))
    for i, (idx, angle, tag, pr, conf) in enumerate(chosen_cards[:8], start=1):
        aligned = canonicalize_yaw(points_all[idx], axis=axis)
        pts = rotate_point_cloud(aligned, angle_deg=float(angle), axis=axis)
        t_cls = int(y_true[idx])
        ok = pr == t_cls
        title_color = "#1b7837" if ok else "#b2182b"

        extra = ""
        if angle == 90 and p90_rot is not None:
            pr_aug = int(p90_rot["y_pred"][idx])
            extra = f"\nw/ rot_aug: {class_names[pr_aug]}"

        ax = fig.add_subplot(2, 4, i, projection="3d")
        if axis == "y":
            ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1], c=pts[:, 1], cmap="viridis", s=5, alpha=0.85)
        else:
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=pts[:, 2], cmap="viridis", s=5, alpha=0.85)

        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.view_init(elev=22, azim=42)
        ax.set_title(
            f"[{tag}]\nTrue: {class_names[t_cls]} | Pred: {class_names[pr]} ({conf:.2f}){extra}",
            fontsize=9.2,
            fontweight="bold",
            color=title_color,
        )

    fig.suptitle(
        "3D Point Cloud Classification Gallery — True vs Predicted Classes (0° vs 90°)",
        fontsize=13.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(description="Generate all plots for Variant 7")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path(defaults.out_dir))
    args = parser.parse_args()

    paths = get_output_paths(args.out_dir)
    summary_path = paths["results"] / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}. Run src.run_all first.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    modes = list(summary["modes"].keys())
    first_mode = modes[0]
    seeds = summary["modes"][first_mode]["seeds"]
    grouped_runs = load_run_records(paths["results"], modes=modes, seeds=seeds)

    plot_learning_curves(grouped_runs, paths["figures"] / "learning_curves.png")
    plot_rotation_metrics(summary, paths["figures"] / "rotation_metrics.png")

    cm_mode = "no_rot_aug" if "no_rot_aug" in summary["modes"] else first_mode
    cm0 = np.array(summary["modes"][cm_mode]["angles"]["0"]["confusion_matrix_mean"])
    cm90 = np.array(summary["modes"][cm_mode]["angles"]["90"]["confusion_matrix_mean"])
    plot_confusion_matrix(
        cm0,
        summary["class_names"],
        f"Normalized Confusion Matrix — {cm_mode} @ 0°",
        paths["figures"] / "confusion_matrix_0deg.png",
    )
    plot_confusion_matrix(
        cm90,
        summary["class_names"],
        f"Normalized Confusion Matrix — {cm_mode} @ 90°",
        paths["figures"] / "confusion_matrix_90deg.png",
    )
    plot_per_class_drop(summary, paths["figures"] / "per_class_rotation_drop.png")
    plot_predictions_gallery(
        paths["results"],
        summary,
        paths["figures"] / "predictions_gallery.png",
        seed0=int(seeds[0]),
    )

    print(f"Generated figures in {paths['figures']}:")
    for p in sorted(paths["figures"].glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
