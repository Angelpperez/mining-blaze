from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mining_ssl.io_utils import ensure_dir, load_optional_yaml, required_path_arg, resolve_path  # noqa: E402
from mining_ssl.plotting import save_neighbor_grid  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create nearest-neighbor grids from embedding vectors.")
    parser.add_argument("--out_dir", type=str, default=None, help="Root output directory.")
    parser.add_argument("--config", type=str, default=None, help="YAML file with output_dir.")
    parser.add_argument("--embeddings", type=str, default=None)
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--num_queries", type=int, default=8)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_optional_yaml(args.config)
    out_root = required_path_arg(args.out_dir, config, "output_dir", "--out_dir")

    embeddings_path = resolve_path(args.embeddings) if args.embeddings else out_root / "results" / "embeddings" / "embeddings.csv"
    image_dir = resolve_path(args.image_dir) if args.image_dir else out_root / "ssl_dataset" / "images"
    figures_dir = ensure_dir(out_root / "results" / "figures")

    frame = pd.read_csv(embeddings_path)
    embedding_columns = [column for column in frame.columns if column.startswith("emb_")]
    if not embedding_columns:
        raise ValueError(f"No embedding columns with prefix 'emb_' found in {embeddings_path}")
    if "filename" not in frame.columns:
        raise ValueError(f"Missing filename column in {embeddings_path}")

    vectors = frame[embedding_columns].to_numpy(dtype=np.float32)
    vectors = _l2_normalize(vectors)

    query_count = min(args.num_queries, len(frame))
    if query_count == 0:
        raise ValueError("Embeddings table is empty.")

    rng = np.random.default_rng(args.seed)
    query_indices = rng.choice(len(frame), size=query_count, replace=False)

    for output_index, query_index in enumerate(query_indices):
        similarities = vectors @ vectors[query_index]
        similarities[query_index] = -np.inf
        neighbor_indices = np.argsort(similarities)[::-1][: args.k]

        query_path = _image_path(image_dir, str(frame.iloc[query_index]["filename"]))
        neighbor_paths = [_image_path(image_dir, str(frame.iloc[index]["filename"])) for index in neighbor_indices]
        output_path = figures_dir / f"nearest_neighbors_query_{output_index:03d}.png"
        save_neighbor_grid(query_path, neighbor_paths, output_path)

    print(f"figures_dir: {figures_dir}")


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def _image_path(image_dir: Path, filename: str) -> Path:
    candidate = image_dir / filename
    if candidate.exists():
        return candidate
    path = Path(filename)
    if path.is_absolute() and path.exists():
        return path
    raise FileNotFoundError(f"Image not found for embedding row: {filename}")


if __name__ == "__main__":
    main()
