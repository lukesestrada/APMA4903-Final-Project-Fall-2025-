from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn


class IOBLinearBottleneck(nn.Module):
    """Placeholder for the Information-Ordered Bottleneck."""

    def __init__(self, in_features: int, latent_dim: int) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.fc_latent = nn.Linear(in_features, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, in_features)

    def forward(
        self, x: torch.Tensor, k: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns latent vector and decoded reconstruction."""

        latent = self.fc_latent(x)
        latent_order = torch.arange(latent.shape[-1], device=latent.device)

        if k is not None:
            keep = max(0, min(int(k), latent.shape[-1]))
            if keep < latent.shape[-1]:
                mask = torch.zeros_like(latent)
                mask[:, :keep] = 1.0
                latent = latent * mask

        decoded = self.fc_decode(latent)
        return latent, latent_order, decoded


def _double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two Conv2d + BN + ReLU blocks."""

    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def _center_crop(skip: torch.Tensor, target_shape: Tuple[int, int]) -> torch.Tensor:
    """Center crop a tensor spatially to target height and width."""

    h, w = skip.shape[-2:]
    target_h, target_w = target_shape
    if (h, w) == (target_h, target_w):
        return skip

    dh = max(h - target_h, 0)
    dw = max(w - target_w, 0)
    top = dh // 2
    left = dw // 2
    return skip[..., top : top + target_h, left : left + target_w]


class UNetIOB2D(nn.Module):
    """2D U-Net with an Information-Ordered Bottleneck placeholder layer."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 2,
        features: Optional[List[int]] = None,
        latent_dim: int = 64,
    ) -> None:
        super().__init__()
        if features is None:
            features = [32, 64, 128]

        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        current_channels = in_channels
        for feature in features:
            self.downs.append(_double_conv(current_channels, feature))
            current_channels = feature

        bottleneck_channels = features[-1] * 2
        self.bottleneck = _double_conv(features[-1], bottleneck_channels)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.iob = IOBLinearBottleneck(bottleneck_channels, latent_dim)

        decoder_channels = bottleneck_channels
        for feature in reversed(features):
            self.ups.append(nn.ConvTranspose2d(decoder_channels, feature, kernel_size=2, stride=2))
            self.ups.append(_double_conv(feature * 2, feature))
            decoder_channels = feature

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(
        self, x: torch.Tensor, k: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning prediction, latent code, and ordering."""

        skips: List[torch.Tensor] = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        pooled = self.global_pool(x).flatten(1)
        latent, latent_order, decoded = self.iob(pooled, k=k)
        decoded = decoded.view(x.shape[0], x.shape[1], 1, 1)
        x = x + decoded

        skips = skips[::-1]
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skips[idx // 2]
            skip_connection = _center_crop(skip_connection, (x.shape[-2], x.shape[-1]))
            x = torch.cat([skip_connection, x], dim=1)
            x = self.ups[idx + 1](x)

        out = self.final_conv(x)
        return out, latent, latent_order


if __name__ == "__main__":
    model = UNetIOB2D(in_channels=1, out_channels=2, latent_dim=16)
    dummy = torch.randn(2, 1, 128, 128)
    y_pred, latent, order = model(dummy, k=8)
    print("Output:", y_pred.shape, "Latent:", latent.shape, "Order:", order.shape)
