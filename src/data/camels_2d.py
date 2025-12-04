from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from ..config import PROCESSED_ROOT


def _identity(sample: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Default transform that returns the sample unchanged."""

    return sample


@dataclass
class MapMetadata:
    """Lightweight container that stores bookkeeping for a processed map."""

    dm_path: Path
    hydro_path: Path
    projection_axis: str
    cosmology_id: str
    sim_type: str  # e.g. "TNG" or "SIMBA"


class Camels2DMapDataset(Dataset):
    """Dataset shell for CAMELS 2D map inputs and targets.

    The dataset is intentionally skeletal — it records paths and metadata but
    defers the heavy lifting (HDF5 IO, gridding, projections) to future work.
    This lets the rest of the pipeline import the dataset without crashing.
    """

    def __init__(
        self,
        root: Optional[Path] = None,
        transforms: Optional[Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]] = None,
    ) -> None:
        self.root = Path(root) if root is not None else Path(PROCESSED_ROOT)
        self.transforms = transforms or _identity

        # Placeholder index — in the real implementation this should scan self.root
        # and populate metadata for each (dm, hydro) pair.
        self._samples: List[MapMetadata] = []

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        raise NotImplementedError(
            "Camels2DMapDataset is a stub. Replace with real loading logic once processed maps exist."
        )


class DummyCamels2DMapDataset(Dataset):
    """Simple dataset that returns random DM / hydro maps for smoke tests."""

    def __init__(
        self,
        num_samples: int = 128,
        in_channels: int = 1,
        out_channels: int = 2,
        height: int = 128,
        width: int = 128,
        transforms: Optional[Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.height = height
        self.width = width
        self.transforms = transforms or _identity

        # Use a generator so repeated epochs are deterministic when a seed is set.
        self._rng = torch.Generator()
        if seed is not None:
            self._rng.manual_seed(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        del idx  # idx is unused because we generate on the fly
        dm_map = torch.randn(self.in_channels, self.height, self.width, generator=self._rng)
        hydro_signal = torch.randn(self.out_channels, self.height, self.width, generator=self._rng)

        # Encourage the network to learn something non-trivial by correlating targets with inputs.
        hydro_target = hydro_signal + 0.3 * torch.nn.functional.avg_pool2d(
            dm_map.unsqueeze(0), kernel_size=3, stride=1, padding=1
        ).squeeze(0)

        sample = {"x": dm_map, "y": hydro_target}
        return self.transforms(sample)


def load_processed_map_pair(dm_path: Path, hydro_path: Path) -> Tuple[torch.Tensor, torch.Tensor]:
    """Placeholder for real data loading."""

    raise NotImplementedError("Implement HDF5/NumPy loading for processed CAMELS map pairs.")


__all__ = [
    "Camels2DMapDataset",
    "DummyCamels2DMapDataset",
    "MapMetadata",
    "load_processed_map_pair",
]
