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
    id_dim: int = 0               # customer-ID code width appended to every window (0 = none). See data.customer_codes


@dataclass(frozen=True)
class SplitConfig:
    """How the data is cut (decided by the user, MUTS-19): 70% train, 10% validation, 20% test in time.
    The gap between blocks is look-back + forecast length, set in data.py."""
    train_frac: float = 0.7
    val_frac: float = 0.1
    never_seen_frac: float = 0.1      # share of customers never used for training
    min_active_frac: float = 0.9      # customers mostly zero in the training block are dropped (not started yet)


@dataclass(frozen=True)
class QuantConfig:
    bits: int = 8                 # 8, 6 or 4
    technique: str = "channel"    # channel | tensor | clip
