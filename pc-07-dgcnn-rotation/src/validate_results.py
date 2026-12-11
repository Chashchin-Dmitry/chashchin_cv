from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import ExperimentConfig, get_output_paths


def main() -> None:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(description="Validate generated checkpoints, metrics, and figures")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path(defaults.out_dir))
    args = parser.parse_args()

    paths = get_output_paths(args.out_dir)
    errors = []

    env_path = paths["results"] / "environment.json"
    summary_path = paths["results"] / "summary.json"
    tables_path = paths["results"] / "summary_tables.md"

    for p in (env_path, summary_path, tables_path):
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty required result file: {p}")

    required_figures = [
        "learning_curves.png",
        "rotation_metrics.png",
        "confusion_matrix_0deg.png",
        "confusion_matrix_90deg.png",
        "per_class_rotation_drop.png",
        "predictions_gallery.png",
    ]
    if not args.smoke_test:
        required_figures.extend(["axis_verification.png", "dataset_samples.png"])

    for fname in required_figures:
        fp = paths["figures"] / fname
        if not fp.exists() or fp.stat().st_size < 1024:
            errors.append(f"Missing or invalid figure: {fp}")

    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for mode in ("no_rot_aug", "with_rot_aug"):
            if mode not in summary.get("modes", {}):
                errors.append(f"Missing mode '{mode}' in summary.json")
                continue
            mdata = summary["modes"][mode]
            for seed in mdata.get("seeds", []):
                ckpt = paths["checkpoints"] / f"dgcnn_{mode}_seed{seed}_best.pt"
                run_json = paths["results"] / f"run_{mode}_seed{seed}.json"
                if not ckpt.exists() or ckpt.stat().st_size < 10_000:
                    errors.append(f"Missing or tiny checkpoint: {ckpt}")
                if not run_json.exists() or run_json.stat().st_size == 0:
                    errors.append(f"Missing run JSON: {run_json}")

            for angle in (0, 30, 60, 90, 180):
                if str(angle) not in mdata.get("angles", {}):
                    errors.append(f"Missing angle {angle} for mode '{mode}'")

        if not args.smoke_test and "no_rot_aug" in summary.get("modes", {}) and "with_rot_aug" in summary.get("modes", {}):
            no_rot = summary["modes"]["no_rot_aug"]["angles"]
            with_rot = summary["modes"]["with_rot_aug"]["angles"]

            oa_0 = no_rot["0"]["overall_accuracy_mean"]
            oa_90 = no_rot["90"]["overall_accuracy_mean"]
            oa_180 = no_rot["180"]["overall_accuracy_mean"]

            if oa_0 < 0.75:
                errors.append(
                    f"Sanity check failed: no_rot_aug @ 0° OA={oa_0:.4f} < 0.75. "
                    "Check dataset split (should be OBJ_ONLY) and training convergence."
                )
            if (oa_0 - min(oa_90, oa_180)) < 0.15:
                errors.append(
                    f"Sanity check failed: no_rot_aug did not degrade meaningfully on rotation "
                    f"(0°={oa_0:.4f}, 90°={oa_90:.4f}, 180°={oa_180:.4f}). "
                    "Verify OBJ_ONLY split was used (not PB_T50_RS) and rotation aug was OFF."
                )

            aug_oas = [with_rot[str(a)]["overall_accuracy_mean"] for a in (0, 30, 60, 90, 180)]
            if min(aug_oas) < 0.72:
                errors.append(
                    f"Sanity check failed: with_rot_aug min OA={min(aug_oas):.4f} < 0.72."
                )
            if (max(aug_oas) - min(aug_oas)) > 0.08:
                errors.append(
                    f"Sanity check failed: with_rot_aug spread across angles is too large "
                    f"({max(aug_oas) - min(aug_oas):.4f} > 0.08)."
                )

    if errors:
        print("VALIDATION FAILED:")
        for e in errors:
            print(f"  [FAIL] {e}")
        sys.exit(1)

    print("VALIDATION PASSED: all checkpoints, metrics, and figures verified.")


if __name__ == "__main__":
    main()
