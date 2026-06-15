from __future__ import annotations

import torch
from torch import nn

from src.utils.crop import center_crop


class DoubleConv(nn.Module):
    """Two valid 3x3 convolutions, each followed by ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Down(nn.Module):
    """Contracting-path block: max pool followed by two valid convolutions."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Up(nn.Module):
    """Expansive-path block with up-convolution, crop-and-concat, and valid convolutions."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
        )
        self.conv = DoubleConv(skip_channels + out_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        cropped_skip = center_crop(skip, x.shape[-2:])
        x = torch.cat([cropped_skip, x], dim=1)
        return self.conv(x)


class UNetValid(nn.Module):
    """Original valid-convolution U-Net for biomedical image segmentation."""

    def __init__(self, in_channels: int = 1, num_classes: int = 2) -> None:
        super().__init__()
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024)

        self.up1 = Up(1024, 512, 512)
        self.up2 = Up(512, 256, 256)
        self.up3 = Up(256, 128, 128)
        self.up4 = Up(128, 64, 64)
        self.outc = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder features are intentionally larger than decoder features because convs are valid.
        x1 = self.inc(x)  # [B, 64, 568, 568] for input [B, 1, 572, 572]
        x2 = self.down1(x1)  # [B, 128, 280, 280]
        x3 = self.down2(x2)  # [B, 256, 136, 136]
        x4 = self.down3(x3)  # [B, 512, 64, 64]
        x5 = self.down4(x4)  # [B, 1024, 28, 28]

        x = self.up1(x5, x4)  # [B, 512, 52, 52]
        x = self.up2(x, x3)  # [B, 256, 100, 100]
        x = self.up3(x, x2)  # [B, 128, 196, 196]
        x = self.up4(x, x1)  # [B, 64, 388, 388]
        return self.outc(x)

