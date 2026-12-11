from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.config import ExperimentConfig
from src.dataset import rotate_point_cloud


def main() -> None:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(description="Render or view sample 3D predictions with Open3D")
    parser.add_argument("--out-dir", type=Path, default=Path(defaults.out_dir))
    parser.add_argument("--save-dir", type=Path, default=None, help="Directory for offscreen PNG captures")
    parser.add_argument("--count", type=int, default=6)
    args = parser.parse_args()

    try:
        import open3d as o3d
    except ImportError:
        print(
            "Open3D is not installed in this environment. "
            "Install optional extra with `uv sync --extra viz3d` to use Open3D visualization."
        )
        return

    results_dir = args.out_dir / "results"
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    bundle = np.load(results_dir / "test_points_1024.npz")
    points = bundle["points"]
    seed0 = summary["modes"]["no_rot_aug"]["seeds"][0]
    p0 = np.load(results_dir / f"predictions_no_rot_aug_seed{seed0}" / "preds_angle0.npz")

    class_names = summary["class_names"]
    axis = summary["vertical_axis"]

    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(min(args.count, len(points))):
        pts = rotate_point_cloud(points[idx], angle_deg=0.0, axis=axis)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
        t_lbl = class_names[int(p0["y_true"][idx])]
        p_lbl = class_names[int(p0["y_pred"][idx])]
        color = [0.1, 0.7, 0.3] if t_lbl == p_lbl else [0.85, 0.2, 0.2]
        pcd.paint_uniform_color(color)

        title = f"obj{idx}_true-{t_lbl}_pred-{p_lbl}"
        if args.save_dir is not None:
            vis = o3d.visualization.Visualizer()
            vis.create_window(window_name=title, width=800, height=600, visible=False)
            vis.add_geometry(pcd)
            vis.poll_events()
            vis.update_renderer()
            vis.capture_screen_image(str(args.save_dir / f"{title}.png"))
            vis.destroy_window()
            print(f"Saved Open3D capture -> {args.save_dir / f'{title}.png'}")
        else:
            o3d.visualization.draw_geometries([pcd], window_name=title)


if __name__ == "__main__":
    main()
