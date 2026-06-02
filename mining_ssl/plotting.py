from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def save_loss_curve(log_csv: str | Path, output_path: str | Path) -> None:
    log = pd.read_csv(log_csv)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.plot(log["epoch"], log["loss"], marker="o", linewidth=1.5)
    plt.xlabel("Epoch")
    plt.ylabel("NT-Xent loss")
    plt.title("SimCLR training loss")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def save_embedding_scatter(frame: pd.DataFrame, color_column: str, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 5))
    values = frame[color_column] if color_column in frame.columns else np.zeros(len(frame))
    scatter = plt.scatter(frame["x"], frame["y"], c=values, s=14, cmap="viridis", alpha=0.85)
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.title(f"Embeddings colored by {color_column}")
    plt.colorbar(scatter, label=color_column)
    plt.tight_layout()
    plt.savefig(output, dpi=170)
    plt.close()


def save_neighbor_grid(query_path: Path, neighbor_paths: list[Path], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    paths = [query_path] + neighbor_paths
    titles = ["query"] + [f"nn {index}" for index in range(1, len(paths))]
    fig, axes = plt.subplots(1, len(paths), figsize=(2.2 * len(paths), 2.7))
    if len(paths) == 1:
        axes = [axes]

    for axis, path, title in zip(axes, paths, titles):
        image = Image.open(path).convert("L")
        axis.imshow(image, cmap="gray")
        axis.set_title(title, fontsize=9)
        axis.axis("off")

    plt.tight_layout()
    plt.savefig(output, dpi=170)
    plt.close(fig)
