from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.segmentation_dataset import SegmentationDataset
from src.losses.weighted_cross_entropy import center_crop_target, segmentation_cross_entropy
from src.metrics.segmentation_metrics import dice_score, iou_score, pixel_accuracy
from src.models.unet_valid import UNetValid


def choose_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the valid-convolution U-Net.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Project/data root.")
    parser.add_argument("--image-dir", type=Path, default=Path("data/images"))
    parser.add_argument("--mask-dir", type=Path, default=Path("data/masks"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, mps, or cuda:0.")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("outputs/checkpoints"))
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint path to resume training from.")
    parser.add_argument("--loss-curve", type=Path, default=Path("outputs/loss_curve.png"))
    return parser.parse_args()


def save_loss_curve(losses: list[float], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(losses) + 1), losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def train() -> None:
    args = parse_args()
    root = args.root
    device = choose_device(args.device)

    dataset = SegmentationDataset(root=root, image_dir=args.image_dir, mask_dir=args.mask_dir)
    if len(dataset) == 0:
        raise ValueError("No image-mask pairs found.")

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )

    model = UNetValid(in_channels=1, num_classes=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    checkpoint_dir = root / args.checkpoint_dir if not args.checkpoint_dir.is_absolute() else args.checkpoint_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    loss_curve_path = root / args.loss_curve if not args.loss_curve.is_absolute() else args.loss_curve

    start_epoch = 1
    end_epoch = args.epochs
    if args.resume is not None:
        resume_path = root / args.resume if not args.resume.is_absolute() else args.resume
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        last_epoch = int(checkpoint.get("epoch", 0))
        start_epoch = last_epoch + 1
        end_epoch = last_epoch + args.epochs
        print(f"Resumed from {resume_path} at epoch {last_epoch}")

    epoch_losses: list[float] = []
    print(f"Device: {device}")
    print(f"Samples: {len(dataset)}")

    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        running_dice = 0.0
        running_iou = 0.0

        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = segmentation_cross_entropy(logits, masks)
            loss.backward()
            optimizer.step()

            cropped_masks = center_crop_target(masks, logits.shape[-2:])
            with torch.no_grad():
                running_acc += pixel_accuracy(logits, cropped_masks)
                running_dice += dice_score(logits, cropped_masks)
                running_iou += iou_score(logits, cropped_masks)
            running_loss += loss.item()

        num_batches = len(dataloader)
        avg_loss = running_loss / num_batches
        avg_acc = running_acc / num_batches
        avg_dice = running_dice / num_batches
        avg_iou = running_iou / num_batches
        epoch_losses.append(avg_loss)

        checkpoint_path = checkpoint_dir / f"unet_valid_epoch_{epoch:03d}.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
            },
            checkpoint_path,
        )

        print(
            f"Epoch {epoch:03d}/{end_epoch:03d} "
            f"loss={avg_loss:.4f} "
            f"acc={avg_acc:.4f} "
            f"dice={avg_dice:.4f} "
            f"iou={avg_iou:.4f}"
        )

    save_loss_curve(epoch_losses, loss_curve_path)
    print(f"Saved checkpoints to {checkpoint_dir}")
    print(f"Saved loss curve to {loss_curve_path}")


if __name__ == "__main__":
    train()
