from __future__ import annotations

import torch
import torch.nn.functional as F


def center_crop_target(target: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """Center-crop a target mask tensor to [H, W]."""
    if target.ndim not in (2, 3):
        raise ValueError(f"Expected target shape [H, W] or [B, H, W], got {tuple(target.shape)}")

    target_h, target_w = target_hw
    height, width = target.shape[-2:]
    if target_h > height or target_w > width:
        raise ValueError(
            f"Target crop size {(target_h, target_w)} must fit inside target size {(height, width)}"
        )

    top = (height - target_h) // 2
    left = (width - target_w) // 2
    return target[..., top : top + target_h, left : left + target_w]


def segmentation_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross entropy for valid-convolution segmentation logits and full-size targets."""
    if logits.ndim != 4:
        raise ValueError(f"Expected logits shape [B, C, H, W], got {tuple(logits.shape)}")
    if target.ndim != 3:
        raise ValueError(f"Expected target shape [B, H, W], got {tuple(target.shape)}")
    if logits.shape[0] != target.shape[0]:
        raise ValueError(
            f"Batch size mismatch: logits batch {logits.shape[0]}, target batch {target.shape[0]}"
        )

    cropped_target = center_crop_target(target, logits.shape[-2:]).long()
    return F.cross_entropy(logits, cropped_target)

