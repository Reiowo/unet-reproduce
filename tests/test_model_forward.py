import torch

from src.models.unet_valid import UNetValid


def test_unet_valid_forward_shape_for_original_input_size() -> None:
    model = UNetValid(in_channels=1, num_classes=2)
    x = torch.randn(1, 1, 572, 572)

    with torch.no_grad():
        y = model(x)

    assert y.shape == (1, 2, 388, 388)


def test_unet_valid_forward_shape_with_batch_size_two() -> None:
    model = UNetValid(in_channels=1, num_classes=2)
    x = torch.randn(2, 1, 572, 572)

    with torch.no_grad():
        y = model(x)

    assert y.shape == (2, 2, 388, 388)

