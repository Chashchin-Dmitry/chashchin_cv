from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.config import (
    ExperimentConfig,
    SCANOBJECTNN_CLASSES,
    SMOKE_TEST_CLASSES,
    get_output_paths,
    resolve_device,
)
from src.dataset import (
    ScanObjectNNDataset,
    load_h5_split,
    make_smoke_test_data,
    make_stratified_split,
    normalize_point_cloud,
)
from src.evaluate import evaluate_checkpoint_rotations
from src.train import train_single_run


def collect_environment_info(device: str, cfg: ExperimentConfig) -> Dict[str, object]:
    git_hash = "unknown"
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        pass

    gpu_name = None
    gpu_total_vram_mb = None
    if device == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        gpu_total_vram_mb = round(props.total_memory / (1024 ** 2), 1)

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_used": device,
        "gpu_name": gpu_name,
        "gpu_total_vram_mb": gpu_total_vram_mb,
        "git_commit": git_hash,
        "config": cfg.to_dict(),
    }


def save_gallery_samples_bundle(
    test_data: np.ndarray,
    test_labels: np.ndarray,
    cfg: ExperimentConfig,
    out_path: Path,
) -> None:
    """Save deterministic 1024-pt normalized test clouds so plots work without raw .h5."""
    ds = ScanObjectNNDataset(
        data=test_data,
        labels=test_labels,
        num_points=cfg.num_points,
        split="test",
        aug_mode="no_rot_aug",
        vertical_axis=cfg.vertical_axis,
        eval_angle_deg=0.0,
        subsample_seed=cfg.split_seed + 20_000,
    )
    sampled = np.stack([normalize_point_cloud(ds._subsample(ds.data[i], i)) for i in range(len(test_labels))], axis=0)
    np.savez_compressed(
        out_path,
        points=sampled.astype(np.float32),
        labels=test_labels.astype(np.int64),
    )


def aggregate_summary(
    runs: List[Dict[str, object]],
    cfg: ExperimentConfig,
    class_names: List[str],
) -> Dict[str, object]:
    summary_modes: Dict[str, object] = {}

    for mode in cfg.modes:
        mode_runs = [r for r in runs if r["aug_mode"] == mode]
        if not mode_runs:
            continue

        val_oas = [r["best_val_oa"] for r in mode_runs]
        train_secs = [r["train_wall_sec"] for r in mode_runs]
        peak_vrams = [r["peak_vram_mb"] for r in mode_runs]
        inf_ms = [r["evaluation"]["mean_inference_ms_per_sample"] for r in mode_runs]

        angles_agg: Dict[str, object] = {}
        for angle in cfg.angles:
            ak = str(angle)
            oas = [r["evaluation"]["angles"][ak]["overall_accuracy"] for r in mode_runs]
            maccs = [r["evaluation"]["angles"][ak]["mean_class_accuracy"] for r in mode_runs]
            f1s = [r["evaluation"]["angles"][ak]["macro_f1"] for r in mode_runs]
            per_cls_acc = np.array(
                [r["evaluation"]["angles"][ak]["per_class_accuracy"] for r in mode_runs],
                dtype=np.float64,
            )
            cms = np.array(
                [r["evaluation"]["angles"][ak]["confusion_matrix"] for r in mode_runs],
                dtype=np.float64,
            )

            angles_agg[ak] = {
                "angle_deg": angle,
                "overall_accuracy_mean": float(np.mean(oas)),
                "overall_accuracy_std": float(np.std(oas)),
                "mean_class_accuracy_mean": float(np.mean(maccs)),
                "mean_class_accuracy_std": float(np.std(maccs)),
                "macro_f1_mean": float(np.mean(f1s)),
                "macro_f1_std": float(np.std(f1s)),
                "per_class_accuracy_mean": [float(v) for v in np.mean(per_cls_acc, axis=0)],
                "per_class_accuracy_std": [float(v) for v in np.std(per_cls_acc, axis=0)],
                "confusion_matrix_mean": np.mean(cms, axis=0).tolist(),
            }

        oa_0 = angles_agg["0"]["overall_accuracy_mean"]
        for ak, avals in angles_agg.items():
            avals["oa_drop_from_0deg"] = float(oa_0 - avals["overall_accuracy_mean"])

        summary_modes[mode] = {
            "num_seeds": len(mode_runs),
            "seeds": [r["seed"] for r in mode_runs],
            "num_parameters": mode_runs[0]["num_parameters"],
            "best_val_oa_mean": float(np.mean(val_oas)),
            "best_val_oa_std": float(np.std(val_oas)),
            "train_wall_sec_mean": float(np.mean(train_secs)),
            "train_wall_sec_total": float(np.sum(train_secs)),
            "peak_vram_mb_max": float(np.max(peak_vrams)),
            "inference_ms_per_sample_mean": float(np.mean(inf_ms)),
            "angles": angles_agg,
        }

    return {
        "dataset": cfg.dataset_name,
        "vertical_axis": cfg.vertical_axis,
        "num_points": cfg.num_points,
        "k": cfg.k,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "optimizer": cfg.optimizer,
        "lr": cfg.lr,
        "weight_decay": cfg.weight_decay,
        "class_names": class_names,
        "modes": summary_modes,
    }


def format_summary_tables(summary: Dict[str, object]) -> str:
    lines = [
        f"# Summary Tables — {summary['dataset']} (vertical_axis={summary['vertical_axis']})",
        "",
        "| Mode | Angle | Overall Accuracy | Mean Class Accuracy | Macro F1-score | Drop vs 0° (OA) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, mdata in summary["modes"].items():
        for ak, avals in mdata["angles"].items():
            lines.append(
                f"| `{mode}` | {avals['angle_deg']}° | "
                f"{avals['overall_accuracy_mean']:.4f} ± {avals['overall_accuracy_std']:.4f} | "
                f"{avals['mean_class_accuracy_mean']:.4f} ± {avals['mean_class_accuracy_std']:.4f} | "
                f"{avals['macro_f1_mean']:.4f} ± {avals['macro_f1_std']:.4f} | "
                f"{avals['oa_drop_from_0deg']:+.4f} |"
            )

    lines.extend(["", "## Resource & Validation Summary", ""])
    lines.append("| Mode | Params | Val OA (mean ± std) | Mean Train Time (s) | Peak VRAM (MB) | Inference (ms/obj) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for mode, mdata in summary["modes"].items():
        lines.append(
            f"| `{mode}` | {mdata['num_parameters']:,} | "
            f"{mdata['best_val_oa_mean']:.4f} ± {mdata['best_val_oa_std']:.4f} | "
            f"{mdata['train_wall_sec_mean']:.1f} | "
            f"{mdata['peak_vram_mb_max']:.1f} | "
            f"{mdata['inference_ms_per_sample_mean']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(description="Run full Variant 7 DGCNN rotation experiments")
    parser.add_argument("--smoke-test", action="store_true", help="Fast synthetic smoke test")
    parser.add_argument("--resume", action="store_true", help="Skip completed (mode, seed) runs")
    parser.add_argument("--vertical-axis", choices=["y", "z"], default=defaults.vertical_axis)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--out-dir", type=Path, default=Path(defaults.out_dir))
    parser.add_argument("--data-dir", type=Path, default=Path(defaults.data_dir))
    args = parser.parse_args()

    cfg = ExperimentConfig()
    cfg.vertical_axis = args.vertical_axis
    cfg.out_dir = str(args.out_dir)
    cfg.data_dir = str(args.data_dir)
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size

    if args.smoke_test:
        cfg.dataset_name = "SyntheticSmokeTest"
        cfg.num_classes = 4
        cfg.num_points = 128
        cfg.k = 10
        cfg.emb_dims = 256
        cfg.epochs = args.epochs if args.epochs is not None else 4
        cfg.batch_size = args.batch_size if args.batch_size is not None else 8
        cfg.seeds = [42, 123]
        class_names = SMOKE_TEST_CLASSES
        train_raw, train_labels_raw, test_data, test_labels = make_smoke_test_data(
            n_train=48, n_test=24, num_points=256, num_classes=4, seed=42
        )
    else:
        class_names = SCANOBJECTNN_CLASSES
        train_raw, train_labels_raw = load_h5_split(Path(cfg.data_dir) / cfg.train_h5)
        test_data, test_labels = load_h5_split(Path(cfg.data_dir) / cfg.test_h5)

    device = resolve_device(args.device)
    paths = get_output_paths(args.out_dir)

    env_info = collect_environment_info(device=device, cfg=cfg)
    (paths["results"] / "environment.json").write_text(
        json.dumps(env_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Device: {device} | GPU: {env_info['gpu_name']} | Dataset: {cfg.dataset_name}")

    train_idx, val_idx = make_stratified_split(
        train_labels_raw, val_ratio=cfg.val_ratio, seed=cfg.split_seed
    )
    train_data, train_labels = train_raw[train_idx], train_labels_raw[train_idx]
    val_data, val_labels = train_raw[val_idx], train_labels_raw[val_idx]
    print(f"Split sizes -> train_sub: {len(train_labels)}, val: {len(val_labels)}, test: {len(test_labels)}")

    save_gallery_samples_bundle(
        test_data, test_labels, cfg, paths["results"] / "test_points_1024.npz"
    )

    all_runs: List[Dict[str, object]] = []
    for mode in cfg.modes:
        for seed in cfg.seeds:
            ckpt_path = paths["checkpoints"] / f"dgcnn_{mode}_seed{seed}_best.pt"
            run_json_path = paths["results"] / f"run_{mode}_seed{seed}.json"

            if args.resume and ckpt_path.exists() and run_json_path.exists():
                print(f"[resume] Skipping completed run: mode={mode}, seed={seed}")
                run_record = json.loads(run_json_path.read_text(encoding="utf-8"))
                all_runs.append(run_record)
                continue

            print(f"\n=== Training mode={mode}, seed={seed}, vertical_axis={cfg.vertical_axis} ===")
            train_res = train_single_run(
                train_data=train_data,
                train_labels=train_labels,
                val_data=val_data,
                val_labels=val_labels,
                aug_mode=mode,
                seed=seed,
                cfg=cfg,
                checkpoint_path=ckpt_path,
                device=device,
            )

            preds_dir = (
                paths["results"] / f"predictions_{mode}_seed{seed}"
                if seed == cfg.seeds[0]
                else None
            )
            eval_res = evaluate_checkpoint_rotations(
                checkpoint_path=ckpt_path,
                test_data=test_data,
                test_labels=test_labels,
                cfg=cfg,
                device=device,
                save_predictions_dir=preds_dir,
            )

            run_record = {**train_res, "evaluation": eval_res}
            run_json_path.write_text(
                json.dumps(run_record, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            all_runs.append(run_record)

            print(f"  [eval {mode} | seed={seed}]")
            for ak, av in eval_res["angles"].items():
                print(
                    f"    angle={av['angle_deg']:3d}° | OA={av['overall_accuracy']:.4f} "
                    f"mAcc={av['mean_class_accuracy']:.4f} F1={av['macro_f1']:.4f}"
                )

    summary = aggregate_summary(all_runs, cfg=cfg, class_names=class_names)
    (paths["results"] / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    tables_md = format_summary_tables(summary)
    (paths["results"] / "summary_tables.md").write_text(tables_md, encoding="utf-8")
    print("\n" + tables_md)


if __name__ == "__main__":
    main()
