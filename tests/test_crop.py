import pytest
import torch

from src.utils.crop import center_crop


def test_center_crop_returns_requested_spatial_size() -> None:
    x = torch.randn(2, 3, 10, 12)

    cropped = center_crop(x, (6, 8))

    assert cropped.shape == (2, 3, 6, 8)


def test_center_crop_uses_center_pixels() -> None:
    x = torch.arange(1 * 1 * 5 * 5).reshape(1, 1, 5, 5)

    cropped = center_crop(x, (3, 3))

    expected = torch.tensor(
        [
            [
                [
                    [6, 7, 8],
                    [11, 12, 13],
                    [16, 17, 18],
                ]
            ]
        ]
    )
    assert torch.equal(cropped, expected)


def test_center_crop_rejects_too_large_target() -> None:
    x = torch.randn(1, 1, 8, 8)

    with pytest.raises(ValueError):
        center_crop(x, (9, 8))


def test_center_crop_requires_bchw_tensor() -> None:
    x = torch.randn(8, 8)

    with pytest.raises(ValueError):
        center_crop(x, (4, 4))

