from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import tifffile
import yaml
from PIL import Image
from plyfile import PlyData


BLAZE_FILE_PATTERNS = {
    "intensity": ("*intensity.tif", "*intensity.tiff"),
    "confidence": ("*confidence.tif", "*confidence.tiff"),
    "pointcloud": ("*points_color.ply", "*.ply"),
}


def resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def ensure_dir(path: str | Path) -> Path:
    resolved = resolve_path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def load_optional_yaml(path: str | Path | None) -> dict:
    if path is None:
        return {}
    yaml_path = resolve_path(path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Config file not found: {yaml_path}")
    with yaml_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must contain a mapping: {yaml_path}")
    return data


def required_path_arg(cli_value: str | None, config: dict, key: str, arg_name: str) -> Path:
    value = cli_value or config.get(key)
    if not value:
        raise ValueError(f"Missing {arg_name}. Pass it by CLI or set '{key}' in the config file.")
    return resolve_path(value)


def _iter_candidates(root: Path, patterns: Iterable[str], recursive: bool) -> list[Path]:
    candidates: list[Path] = []
    for pattern in patterns:
        iterator = root.rglob(pattern) if recursive else root.glob(pattern)
        candidates.extend(path for path in iterator if path.is_file())
    return sorted(set(candidates))


def find_blaze_file(raw_dir: str | Path, kind: str, recursive: bool = False) -> Path:
    root = resolve_path(raw_dir)
    if not root.exists():
        raise FileNotFoundError(f"Input directory not found: {root}")
    patterns = BLAZE_FILE_PATTERNS[kind]
    candidates = _iter_candidates(root, patterns, recursive=recursive)
    if not candidates:
        mode = "recursively" if recursive else "directly"
        raise FileNotFoundError(f"No {kind} file found {mode} under {root}")
    return candidates[0]


def read_tiff(path: str | Path) -> np.ndarray:
    return np.asarray(tifffile.imread(resolve_path(path)))


def read_pointcloud_xyz(path: str | Path) -> np.ndarray:
    ply = PlyData.read(str(resolve_path(path)))
    vertices = ply["vertex"].data
    names = vertices.dtype.names or ()
    missing = [field for field in ("x", "y", "z") if field not in names]
    if missing:
        raise ValueError(f"PLY vertex data is missing coordinate fields: {missing}")
    return np.column_stack([vertices["x"], vertices["y"], vertices["z"]]).astype(np.float32)


def normalize_to_uint8(array: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(values)
    if valid_mask is not None:
        finite &= np.asarray(valid_mask, dtype=bool)
    if not np.any(finite):
        finite = np.isfinite(values)
    if not np.any(finite):
        return np.zeros(values.shape, dtype=np.uint8)

    low, high = np.percentile(values[finite], [1, 99])
    if high <= low:
        low = float(np.min(values[finite]))
        high = float(np.max(values[finite]))
    if high <= low:
        return np.zeros(values.shape, dtype=np.uint8)

    normalized = (values - low) / (high - low)
    normalized = np.clip(normalized, 0.0, 1.0)
    return (normalized * 255.0).astype(np.uint8)


def save_grayscale_png(path: str | Path, image: np.ndarray) -> Path:
    target = resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="L").save(target)
    return target
