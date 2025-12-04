from pathlib import Path
import os

# Root path for the raw CAMELS dataset. Can be overridden with the CAMELS_ROOT env var.
CAMELS_ROOT = Path(os.getenv("CAMELS_ROOT", "./data/camels"))

# Root path for processed data. Can be overridden with the PROCESSED_ROOT env var.
PROCESSED_ROOT = Path(os.getenv("PROCESSED_ROOT", "./data/processed"))

__all__ = ["CAMELS_ROOT", "PROCESSED_ROOT"]
