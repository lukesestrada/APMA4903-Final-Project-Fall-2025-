from __future__ import annotations

import argparse
import time

import torch
from torch.utils.data import DataLoader

from ..data.camels_2d import DummyCamels2DMapDataset
from ..models.unet_iob_2d import UNetIOB2D


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train UNetIOB2D on dummy CAMELS-style maps.")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Training batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Optimizer learning rate.")
    parser.add_argument("--num-samples", type=int, default=128, help="Number of dummy samples to draw.")
    parser.add_argument("--image-size", type=int, default=128, help="Height/width of synthetic maps.")
    parser.add_argument("--in-channels", type=int, default=1, help="Input channel count.")
    parser.add_argument("--out-channels", type=int, default=2, help="Target channel count.")
    parser.add_argument("--latent-dim", type=int, default=64, help="Latent dimension of the IOB layer.")
    parser.add_argument("--k-latent", type=int, default=None, help="Optional number of latent units to keep.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g., cuda:0).")
    return parser.parse_args()


def train_one_epoch(
    model: UNetIOB2D,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    k_latent: int | None,
) -> float:
    model.train()
    running_loss = 0.0
    for batch in loader:
        inputs = batch["x"].to(device)
        targets = batch["y"].to(device)

        optimizer.zero_grad(set_to_none=True)
        predictions, _, _ = model(inputs, k=k_latent)
        loss = loss_fn(predictions, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / max(len(loader), 1)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = DummyCamels2DMapDataset(
        num_samples=args.num_samples,
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        height=args.image_size,
        width=args.image_size,
        seed=args.seed,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )

    model = UNetIOB2D(
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        latent_dim=args.latent_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = torch.nn.L1Loss()

    print(f"Training on device: {device} | params: {sum(p.numel() for p in model.parameters()):,}")
    start_time = time.time()
    for epoch in range(args.epochs):
        loss = train_one_epoch(model, loader, optimizer, criterion, device, args.k_latent)
        elapsed = time.time() - start_time
        print(f"Epoch {epoch + 1:02d}/{args.epochs} | loss={loss:.4f} | elapsed={elapsed:.1f}s")


if __name__ == "__main__":
    main()
