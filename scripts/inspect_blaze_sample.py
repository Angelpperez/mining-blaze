from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mining_ssl.io_utils import (  # noqa: E402
    ensure_dir,
    find_blaze_file,
    load_optional_yaml,
    normalize_to_uint8,
    read_pointcloud_xyz,
    read_tiff,
    required_path_arg,
    save_grayscale_png,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a Basler Blaze ToF rock sample.")
    parser.add_argument("--raw_dir", type=str, default=None, help="Directory with intensity, confidence and PLY files.")
    parser.add_argument("--out_dir", type=str, default=None, help="Root output directory.")
    parser.add_argument("--config", type=str, default=None, help="YAML file with raw_dir and output_dir.")
    parser.add_argument("--confidence_threshold", type=float, default=20.0)
    parser.add_argument("--recursive", action="store_true", help="Search input files recursively under raw_dir.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_optional_yaml(args.config)
    raw_dir = required_path_arg(args.raw_dir, config, "raw_dir", "--raw_dir")
    out_root = required_path_arg(args.out_dir, config, "output_dir", "--out_dir")

    intensity_path = find_blaze_file(raw_dir, "intensity", recursive=args.recursive)
    confidence_path = find_blaze_file(raw_dir, "confidence", recursive=args.recursive)
    pointcloud_path = find_blaze_file(raw_dir, "pointcloud", recursive=args.recursive)

    intensity = _as_2d(read_tiff(intensity_path), "intensity")
    confidence = _as_2d(read_tiff(confidence_path), "confidence")
    points = read_pointcloud_xyz(pointcloud_path)

    previews_dir = ensure_dir(out_root / "processed" / "previews")
    masks_dir = ensure_dir(out_root / "processed" / "masks")

    intensity_preview = normalize_to_uint8(intensity)
    confidence_preview = normalize_to_uint8(confidence)
    confidence_mask = confidence > args.confidence_threshold

    save_grayscale_png(previews_dir / "intensity_preview.png", intensity_preview)
    save_grayscale_png(previews_dir / "confidence_preview.png", confidence_preview)
    save_grayscale_png(masks_dir / "confidence_mask.png", (confidence_mask.astype(np.uint8) * 255))
    _save_pointcloud_xz(points, previews_dir / "pointcloud_xz_preview.png")

    _print_stats(intensity_path, confidence_path, pointcloud_path, intensity, confidence, points)


def _as_2d(array: np.ndarray, name: str) -> np.ndarray:
    squeezed = np.squeeze(array)
    if squeezed.ndim == 2:
        return squeezed
    if squeezed.ndim == 3:
        return squeezed[..., 0]
    raise ValueError(f"{name} TIFF must be 2D or image-like after squeeze, got shape {array.shape}")


def _print_stats(
    intensity_path: Path,
    confidence_path: Path,
    pointcloud_path: Path,
    intensity: np.ndarray,
    confidence: np.ndarray,
    points: np.ndarray,
) -> None:
    print(f"intensity_file: {intensity_path}")
    print(f"confidence_file: {confidence_path}")
    print(f"pointcloud_file: {pointcloud_path}")
    print(f"intensity_shape: {intensity.shape}")
    print(f"confidence_shape: {confidence.shape}")
    print(f"intensity_min_max: {float(np.nanmin(intensity)):.6g}, {float(np.nanmax(intensity)):.6g}")
    print(f"confidence_min_max: {float(np.nanmin(confidence)):.6g}, {float(np.nanmax(confidence)):.6g}")
    print(f"point_count: {len(points)}")
    if len(points):
        mins = np.nanmin(points, axis=0)
        maxs = np.nanmax(points, axis=0)
        print(f"x_min_max: {mins[0]:.6g}, {maxs[0]:.6g}")
        print(f"y_min_max: {mins[1]:.6g}, {maxs[1]:.6g}")
        print(f"z_min_max: {mins[2]:.6g}, {maxs[2]:.6g}")


def _save_pointcloud_xz(points: np.ndarray, output_path: Path, max_points: int = 100_000) -> None:
    if len(points) == 0:
        raise ValueError("Point cloud has no points.")

    if len(points) > max_points:
        rng = np.random.default_rng(0)
        points = points[rng.choice(len(points), size=max_points, replace=False)]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 5))
    plt.scatter(points[:, 0], points[:, 2], s=0.3, c=points[:, 2], cmap="viridis", alpha=0.8)
    plt.xlabel("X")
    plt.ylabel("Z")
    plt.title("Point cloud XZ preview")
    plt.tight_layout()
    plt.savefig(output_path, dpi=170)
    plt.close()


if __name__ == "__main__":
    main()
