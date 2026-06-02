from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mining_ssl.augmentations import make_eval_transform  # noqa: E402
from mining_ssl.io_utils import ensure_dir, load_optional_yaml, required_path_arg, resolve_path  # noqa: E402
from mining_ssl.models import SimCLRModel  # noqa: E402
from mining_ssl.plotting import save_embedding_scatter  # noqa: E402


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class ImageEmbeddingDataset(Dataset):
    def __init__(self, data_dir: Path, image_size: int) -> None:
        self.paths = sorted(path for path in data_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
        if not self.paths:
            raise FileNotFoundError(f"No images found in {data_dir}")
        self.transform = make_eval_transform(image_size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        path = self.paths[index]
        image = Image.open(path).convert("L")
        return self.transform(image), path.name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract and visualize SimCLR embeddings.")
    parser.add_argument("--out_dir", type=str, default=None, help="Root output directory.")
    parser.add_argument("--config", type=str, default=None, help="YAML file with output_dir.")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--metadata", type=str, default=None)
    parser.add_argument("--method", choices=["pca", "tsne"], default="pca")
    parser.add_argument("--encoder", choices=["resnet18", "tinycnn"], default=None)
    parser.add_argument("--image_size", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_optional_yaml(args.config)
    out_root = required_path_arg(args.out_dir, config, "output_dir", "--out_dir")

    checkpoint_path = resolve_path(args.checkpoint) if args.checkpoint else out_root / "checkpoints" / "simclr_best.pt"
    data_dir = resolve_path(args.data_dir) if args.data_dir else out_root / "ssl_dataset" / "images"
    metadata_path = resolve_path(args.metadata) if args.metadata else out_root / "ssl_dataset" / "metadata.csv"
    embeddings_dir = ensure_dir(out_root / "results" / "embeddings")
    figures_dir = ensure_dir(out_root / "results" / "figures")

    device = _select_device(args.device)
    payload = torch.load(checkpoint_path, map_location=device)
    encoder_name = args.encoder or payload.get("encoder_name", "resnet18")
    image_size = args.image_size or int(payload.get("image_size", 128))

    model = SimCLRModel(encoder_name).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    dataset = ImageEmbeddingDataset(data_dir, image_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    filenames: list[str] = []
    embedding_batches: list[np.ndarray] = []
    with torch.no_grad():
        for batch, batch_names in tqdm(loader, desc="extracting embeddings"):
            batch = batch.to(device, non_blocking=True)
            embeddings = model.encode(batch)
            embeddings = torch.nn.functional.normalize(embeddings, dim=1)
            embedding_batches.append(embeddings.cpu().numpy())
            filenames.extend(list(batch_names))

    embeddings = np.concatenate(embedding_batches, axis=0)
    if len(embeddings) < 2:
        raise ValueError("At least two images are required to visualize embeddings.")

    coords = _reduce_embeddings(embeddings, args.method)
    frame = pd.DataFrame({"filename": filenames, "x": coords[:, 0], "y": coords[:, 1]})
    for index in range(embeddings.shape[1]):
        frame[f"emb_{index:03d}"] = embeddings[:, index]

    if metadata_path.exists():
        metadata = pd.read_csv(metadata_path)
        frame = frame.merge(metadata, on="filename", how="left")

    embeddings_csv = embeddings_dir / "embeddings.csv"
    frame.to_csv(embeddings_csv, index=False)

    scatter_specs = {
        "dust_level": "pca_by_dust.png",
        "mean_confidence": "pca_by_confidence.png",
        "brightness_factor": "pca_by_brightness.png",
        "occlusion": "pca_by_occlusion.png",
    }
    for column, filename in scatter_specs.items():
        save_embedding_scatter(frame, column, figures_dir / filename)

    print(f"embeddings: {embeddings_csv}")
    print(f"figures_dir: {figures_dir}")


def _reduce_embeddings(embeddings: np.ndarray, method: str) -> np.ndarray:
    if method == "pca":
        return PCA(n_components=2, random_state=13).fit_transform(embeddings)

    perplexity = min(30, max(2, len(embeddings) // 4))
    return TSNE(n_components=2, random_state=13, init="pca", learning_rate="auto", perplexity=perplexity).fit_transform(
        embeddings
    )


def _select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


if __name__ == "__main__":
    main()
