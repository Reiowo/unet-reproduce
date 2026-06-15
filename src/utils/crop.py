from __future__ import annotations

import torch


def center_crop(tensor: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
    """Center-crop a BCHW tensor to the requested spatial size."""
    if tensor.ndim != 4:
        raise ValueError(f"Expected a 4D tensor [B, C, H, W], got shape {tuple(tensor.shape)}")

    target_h, target_w = target_size
    _, _, height, width = tensor.shape

    if target_h > height or target_w > width:
        raise ValueError(
            f"Target size {(target_h, target_w)} must fit inside input size {(height, width)}"
        )

    top = (height - target_h) // 2
    left = (width - target_w) // 2
    return tensor[:, :, top : top + target_h, left : left + target_w]

