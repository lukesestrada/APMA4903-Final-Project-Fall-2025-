from typing import Any, Callable, Optional
from pathlib import Path
from torch.utils.data import Dataset
import torch
from ..config import PROCESSED_ROOT


class Camels2DMapDataset(Dataset):
    """Stub dataset for CAMELS 2D map inputs.

    This is a minimal, importable stub. Replace with real loading logic.

    Args:
        root: optional path to processed data (defaults to PROCESSED_ROOT)
        transforms: optional callable applied to samples
    """

    def __init__(self, root: Optional[Path] = None, transforms: Optional[Callable] = None):
        self.root = Path(root) if root is not None else Path(PROCESSED_ROOT)
        self.transforms = transforms

        # Placeholder: in a real implementation you'd scan the root for files
        # and build an index of examples. We'll create an empty index here.
        self._samples = []

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Any:
        # For now raise to indicate not implemented when used
        raise NotImplementedError("Camels2DMapDataset.__getitem__ is not implemented yet")


if __name__ == "__main__":
    # Quick smoke import test
    ds = Camels2DMapDataset()
    print("Created Camels2DMapDataset with length", len(ds))
