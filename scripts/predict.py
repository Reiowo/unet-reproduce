from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
    parser = argparse.ArgumentParser(description="Run prediction with the valid-convolution U-Net.")
    parser.add_argument("--image", type=Path, required=True, help="Input image path.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Training checkpoint path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/predictions"),
        help="Output mask path or directory. Defaults to outputs/predictions/.",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, mps, or cuda:0.")
    return parser.parse_args()


def load_image(image_path: Path) -> torch.Tensor:
    image = Image.open(image_path).convert("L")
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(image_array).unsqueeze(0).unsqueeze(0)


def resolve_output_path(output: Path, image_path: Path) -> Path:
    if output.suffix:
        return output
    return output / f"{image_path.stem}_mask.png"


def load_model(checkpoint_path: Path, device: torch.device) -> UNetValid:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint

    model = UNetValid(in_channels=1, num_classes=2).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict() -> None:
    args = parse_args()
    device = choose_device(args.device)

    image_path = args.image
    checkpoint_path = args.checkpoint
    output_path = resolve_output_path(args.output, image_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = load_model(checkpoint_path, device)
    image_tensor = load_image(image_path).to(device)

    with torch.no_grad():
        logits = model(image_tensor)
        prediction = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

    mask = (prediction.astype(np.uint8) * 255)
    Image.fromarray(mask, mode="L").save(output_path)

    print(f"Saved prediction mask to {output_path}")


if __name__ == "__main__":
    predict()
