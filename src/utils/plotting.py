from __future__ import annotations

from typing import Optional, Sequence

import matplotlib.pyplot as plt
import torch


def _to_numpy(arr: torch.Tensor) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu()
    return arr.squeeze()


def plot_map(
    data: torch.Tensor,
    *,
    title: Optional[str] = None,
    cmap: str = "viridis",
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot a single 2D map with a colorbar."""

    if ax is None:
        _, ax = plt.subplots()

    arr = _to_numpy(data)
    im = ax.imshow(arr, cmap=cmap, origin="lower")
    ax.set_title(title or "")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return ax


def plot_triplet(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    predictions: torch.Tensor,
    titles: Optional[Sequence[str]] = None,
    cmap: str = "magma",
) -> plt.Figure:
    """Plot input, target, and prediction side-by-side for quick inspection."""

    if titles is None:
        titles = ("Input", "Target", "Prediction")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for tensor, ax, title in zip((inputs, targets, predictions), axes, titles):
        plot_map(tensor, ax=ax, title=title, cmap=cmap)

    fig.tight_layout()
    return fig


__all__ = ["plot_map", "plot_triplet"]
