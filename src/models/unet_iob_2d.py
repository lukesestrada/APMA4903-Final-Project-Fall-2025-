from typing import Optional
import torch
import torch.nn as nn


class UNetIOB2D(nn.Module):
    """Minimal UNet-like stub for Input-Output-Bypass 2D model.

    This implementation is intentionally small — it's a placeholder so the
    model can be imported and instantiated. Replace with full architecture
    for real training.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 1, features: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.MaxPool2d(2)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(features, features, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, bypass: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass. Accepts optional bypass tensor for IOB-style connections.

        Args:
            x: input tensor of shape (B, C, H, W)
            bypass: optional tensor to concatenate or add (not used in stub)
        """
        enc = self.encoder(x)
        pooled = self.pool(enc)
        out = self.decoder(pooled)

        # If bypass provided, try to broadcast-add as a simple placeholder
        if bypass is not None:
            try:
                out = out + bypass
            except Exception:
                # ignore shape mismatches in stub
                pass

        return out


if __name__ == "__main__":
    model = UNetIOB2D(in_channels=3, out_channels=1)
    x = torch.randn(1, 3, 64, 64)
    y = model(x)
    print("UNetIOB2D output shape:", y.shape)
