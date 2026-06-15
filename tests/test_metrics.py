import pytest
import torch

from src.metrics.segmentation_metrics import dice_score, iou_score, pixel_accuracy


def test_segmentation_metrics_for_perfect_prediction() -> None:
    logits = torch.tensor(
        [
            [
                [[5.0, 0.0], [0.0, 5.0]],
                [[0.0, 5.0], [5.0, 0.0]],
            ]
        ]
    )
    target = torch.tensor([[[0, 1], [1, 0]]])

    assert pixel_accuracy(logits, target) == pytest.approx(1.0)
    assert dice_score(logits, target) == pytest.approx(1.0)
    assert iou_score(logits, target) == pytest.approx(1.0)


def test_segmentation_metrics_for_partial_prediction() -> None:
    logits = torch.tensor(
        [
            [
                [[0.0, 0.0], [5.0, 5.0]],
                [[5.0, 5.0], [0.0, 0.0]],
            ]
        ]
    )
    target = torch.tensor([[[1, 0], [0, 0]]])

    assert pixel_accuracy(logits, target) == pytest.approx(0.75)
    assert dice_score(logits, target) == pytest.approx(2 / 3)
    assert iou_score(logits, target) == pytest.approx(0.5)


def test_segmentation_metrics_require_matching_shapes() -> None:
    logits = torch.randn(1, 2, 2, 2)
    target = torch.zeros(1, 3, 3, dtype=torch.long)

    with pytest.raises(ValueError, match="shapes must match"):
        pixel_accuracy(logits, target)

