from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mining_ssl.augmentations import random_ssl_view, to_pil_grayscale  # noqa: E402
from mining_ssl.io_utils import (  # noqa: E402
    ensure_dir,
    find_blaze_file,
    load_optional_yaml,
    normalize_to_uint8,
    read_tiff,
    required_path_arg,
)


METADATA_COLUMNS = [
    "filename",
    "crop_x",
    "crop_y",
    "crop_w",
    "crop_h",
    "brightness_factor",
    "contrast_factor",
    "dust_level",
    "blur_kernel",
    "occlusion",
    "rotation_deg",
    "mean_confidence",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build augmented self-supervised views from a Blaze sample.")
    parser.add_argument("--raw_dir", type=str, default=None, help="Directory with intensity and confidence TIFF files.")
    parser.add_argument("--out_dir", type=str, default=None, help="Root output directory.")
    parser.add_argument("--config", type=str, default=None, help="YAML file with raw_dir and output_dir.")
    parser.add_argument("--num_images", type=int, default=3000)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--min_confidence", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--recursive", action="store_true", help="Search input files recursively under raw_dir.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_optional_yaml(args.config)
    raw_dir = required_path_arg(args.raw_dir, config, "raw_dir", "--raw_dir")
    out_root = required_path_arg(args.out_dir, config, "output_dir", "--out_dir")

    intensity_path = find_blaze_file(raw_dir, "intensity", recursive=args.recursive)
    confidence_path = find_blaze_file(raw_dir, "confidence", recursive=args.recursive)
    intensity = _as_2d(read_tiff(intensity_path), "intensity")
    confidence = _as_2d(read_tiff(confidence_path), "confidence")

    valid_mask = confidence > args.min_confidence
    intensity_uint8 = normalize_to_uint8(intensity, valid_mask=valid_mask)

    dataset_dir = ensure_dir(out_root / "ssl_dataset")
    images_dir = ensure_dir(dataset_dir / "images")
    metadata_path = dataset_dir / "metadata.csv"

    rng = np.random.default_rng(args.seed)
    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        for index in tqdm(range(args.num_images), desc="building ssl dataset"):
            view = random_ssl_view(
                intensity_uint8=intensity_uint8,
                confidence=confidence,
                image_size=args.image_size,
                min_confidence=args.min_confidence,
                rng=rng,
            )
            filename = f"img_{index:06d}.png"
            to_pil_grayscale(view.image).save(images_dir / filename)
            row = {"filename": filename}
            row.update({column: view.metadata[column] for column in METADATA_COLUMNS[1:]})
            writer.writerow(row)

    print(f"images_dir: {images_dir}")
    print(f"metadata: {metadata_path}")


def _as_2d(array: np.ndarray, name: str) -> np.ndarray:
    squeezed = np.squeeze(array)
    if squeezed.ndim == 2:
        return squeezed
    if squeezed.ndim == 3:
        return squeezed[..., 0]
    raise ValueError(f"{name} TIFF must be 2D or image-like after squeeze, got shape {array.shape}")


if __name__ == "__main__":
    main()
