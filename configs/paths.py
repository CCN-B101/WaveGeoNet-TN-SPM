import os
from pathlib import Path

# Project root defaults to the repository root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Set WAVEGEONET_DATA_ROOT to your local datasets folder (defaults to ./data)
DATA_ROOT = Path(os.environ.get("WAVEGEONET_DATA_ROOT", PROJECT_ROOT / "data"))

DATASETS = {
    "Crack500":  DATA_ROOT / "Crack500",
    "DeepCrack": DATA_ROOT / "DeepCrack",
    "CTC":       DATA_ROOT / "CTC",
}
