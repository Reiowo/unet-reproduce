import torch
import torch.nn.functional as F

from src.losses.weighted_cross_entropy import center_crop_target, segmentation_cross_entropy


def test_center_crop_target_crops_batched_mask_to_requested_size() -> None:
    target = torch.arange(1 * 5 * 5).reshape(1, 5, 5)

    cropped = center_crop_target(target, (3, 3))

    expected = torch.tensor([[[6, 7, 8], [11, 12, 13], [16, 17, 18]]])
    assert torch.equal(cropped, expected)


def test_segmentation_cross_entropy_crops_target_to_logits_size() -> None:
    logits = torch.tensor(
        [
            [
                [[3.0, 0.0], [0.0, 3.0]],
                [[0.0, 3.0], [3.0, 0.0]],
            ]
        ]
    )
    target = torch.tensor(
        [
            [
                [0, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 0],
            ]
        ]
    )

    loss = segmentation_cross_entropy(logits, target)

    expected_target = torch.tensor([[[0, 1], [1, 0]]])
    assert torch.equal(center_crop_target(target, logits.shape[-2:]), expected_target)
    assert torch.equal(loss, F.cross_entropy(logits, expected_target))

