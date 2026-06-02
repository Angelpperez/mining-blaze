from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mining_ssl.augmentations import make_simclr_transform  # noqa: E402
from mining_ssl.io_utils import ensure_dir, load_optional_yaml, required_path_arg, resolve_path  # noqa: E402
from mining_ssl.losses import NTXentLoss  # noqa: E402
from mining_ssl.models import SimCLRModel  # noqa: E402
from mining_ssl.plotting import save_loss_curve  # noqa: E402


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class ContrastiveImageDataset(Dataset):
    def __init__(self, data_dir: Path, image_size: int) -> None:
        self.paths = sorted(path for path in data_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
        if not self.paths:
            raise FileNotFoundError(f"No images found in {data_dir}")
        self.transform = make_simclr_transform(image_size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = Image.open(self.paths[index]).convert("L")
        return self.transform(image), self.transform(image)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small SimCLR model on Blaze SSL views.")
    parser.add_argument("--out_dir", type=str, default=None, help="Root output directory.")
    parser.add_argument("--config", type=str, default=None, help="YAML file with output_dir.")
    parser.add_argument("--data_dir", type=str, default=None, help="Directory with SSL PNG images.")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Optional absolute checkpoint directory.")
    parser.add_argument("--metrics_dir", type=str, default=None, help="Optional absolute metrics directory.")
    parser.add_argument("--figures_dir", type=str, default=None, help="Optional absolute figures directory.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--encoder", choices=["resnet18", "tinycnn"], default="resnet18")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _set_seed(args.seed)

    config = load_optional_yaml(args.config)
    out_root = required_path_arg(args.out_dir, config, "output_dir", "--out_dir")
    data_dir = resolve_path(args.data_dir) if args.data_dir else out_root / "ssl_dataset" / "images"
    checkpoint_dir = ensure_dir(args.checkpoint_dir or out_root / "checkpoints")
    metrics_dir = ensure_dir(args.metrics_dir or out_root / "results" / "metrics")
    figures_dir = ensure_dir(args.figures_dir or out_root / "results" / "figures")

    device = _select_device(args.device)
    dataset = ContrastiveImageDataset(data_dir, args.image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=len(dataset) >= args.batch_size,
    )

    model = SimCLRModel(args.encoder).to(device)
    criterion = NTXentLoss(temperature=args.temperature)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    log_path = metrics_dir / "training_log.csv"
    best_loss = float("inf")

    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "loss", "lr", "encoder", "batch_size", "image_size"])
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            model.train()
            losses: list[float] = []
            progress = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}")
            for view_1, view_2 in progress:
                view_1 = view_1.to(device, non_blocking=True)
                view_2 = view_2.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    z1 = model(view_1)
                    z2 = model(view_2)
                    loss = criterion(z1, z2)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                losses.append(float(loss.detach().cpu()))
                progress.set_postfix(loss=f"{losses[-1]:.4f}")

            epoch_loss = float(np.mean(losses))
            row = {
                "epoch": epoch,
                "loss": epoch_loss,
                "lr": args.lr,
                "encoder": args.encoder,
                "batch_size": args.batch_size,
                "image_size": args.image_size,
            }
            writer.writerow(row)
            handle.flush()

            checkpoint = {
                "epoch": epoch,
                "loss": epoch_loss,
                "encoder_name": args.encoder,
                "image_size": args.image_size,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }
            torch.save(checkpoint, checkpoint_dir / "simclr_last.pt")
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                torch.save(checkpoint, checkpoint_dir / "simclr_best.pt")

    save_loss_curve(log_path, figures_dir / "loss_curve.png")
    print(f"checkpoint_dir: {checkpoint_dir}")
    print(f"training_log: {log_path}")
    print(f"loss_curve: {figures_dir / 'loss_curve.png'}")


def _select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
