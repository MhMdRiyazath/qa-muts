"""All settings in one place. Paths come from environment variables, never hard-coded."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Dataset (Electricity Load Diagrams) is large and lives outside the repo.
DATA_ENV = "QAMUTS_DATA_DIR"
RUNS_ENV = "QAMUTS_RUNS_DIR"


def data_dir() -> Path:
    """Folder holding the raw dataset. Raises if the env var is not set."""
    value = os.environ.get(DATA_ENV)
    if not value:
        raise EnvironmentError(f"Set {DATA_ENV} to the dataset folder.")
    return Path(value)


def runs_dir() -> Path:
    """Where run results are written (default: ./runs, git-ignored)."""
    return Path(os.environ.get(RUNS_ENV, ROOT / "runs"))


@dataclass(frozen=True)
class TaskConfig:
    """Forecasting task: hourly electricity, look-back one week, forecast next 24 h."""
    lookback: int = 168
    horizon: int = 24


@dataclass(frozen=True)
class QuantConfig:
    bits: int = 8                 # 8, 6 or 4
    technique: str = "channel"    # channel | tensor | clip
