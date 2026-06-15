from __future__ import annotations

import torch


def _predicted_labels(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 4:
        raise ValueError(f"Expected logits shape [B, C, H, W], got {tuple(logits.shape)}")
    return logits.argmax(dim=1)


def _validate_prediction_and_target(pred: torch.Tensor, target: torch.Tensor) -> None:
    if pred.shape != target.shape:
        raise ValueError(f"Prediction and target shapes must match, got {pred.shape} and {target.shape}")


def pixel_accuracy(logits: torch.Tensor, target: torch.Tensor) -> float:
    """Pixel accuracy for logits [B, C, H, W] and target [B, H, W]."""
    pred = _predicted_labels(logits)
    _validate_prediction_and_target(pred, target)
    return (pred == target).float().mean().item()


def dice_score(logits: torch.Tensor, target: torch.Tensor, class_index: int = 1, eps: float = 1e-7) -> float:
    """Dice score for one foreground class, defaulting to class 1."""
    pred = _predicted_labels(logits)
    _validate_prediction_and_target(pred, target)

    pred_fg = pred == class_index
    target_fg = target == class_index
    intersection = (pred_fg & target_fg).sum().float()
    denominator = pred_fg.sum().float() + target_fg.sum().float()
    return ((2 * intersection + eps) / (denominator + eps)).item()


def iou_score(logits: torch.Tensor, target: torch.Tensor, class_index: int = 1, eps: float = 1e-7) -> float:
    """Intersection over union for one foreground class, defaulting to class 1."""
    pred = _predicted_labels(logits)
    _validate_prediction_and_target(pred, target)

    pred_fg = pred == class_index
    target_fg = target == class_index
    intersection = (pred_fg & target_fg).sum().float()
    union = (pred_fg | target_fg).sum().float()
    return ((intersection + eps) / (union + eps)).item()

