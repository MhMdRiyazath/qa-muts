"""Data: load the Electricity dataset and split it (FR1, MUTS-19).

Plain-English picture
---------------------
The dataset is 370 customers (one meter each), one reading per hour. We cut it two ways:

* by CUSTOMER: forget customers (the ones we will ask the model to forget), kept customers
  (everyone else in training) and never-seen customers (never used to train anything);
* by TIME: a training block, then a validation block, then a test block, with an empty gap
  between blocks so that no window of data ever touches two blocks.

A "window" is one week of history (x) plus the next 24 hours (y) that the model must guess.
A window only counts as belonging to a block if ALL of it lies inside that block.

"Forget data" = the whole training-block series of the chosen forget customers (decision D3).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config

ELECTRICITY_FILE = "LD2011_2014.txt"
GROUPS = ("forget", "kept", "never_seen")
PERIODS = ("train", "val", "test")


# --------------------------------------------------------------------------- tiny helpers
def make_windows(series: np.ndarray, lookback: int, horizon: int, stride: int = 1):
    """Split a 1-D series into (x, y) forecasting windows (used by small tests)."""
    xs, ys = [], []
    for i in range(0, len(series) - lookback - horizon + 1, stride):
        xs.append(series[i:i + lookback])
        ys.append(series[i + lookback:i + lookback + horizon])
    return torch.tensor(np.array(xs), dtype=torch.float32), torch.tensor(np.array(ys), dtype=torch.float32)


def synthetic_series(n: int = 600, seed: int = 0) -> np.ndarray:
    """Tiny daily-cycle series so tests run without the real dataset."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return np.sin(2 * np.pi * t / 24) + 0.1 * rng.standard_normal(n)


def synthetic_hourly(n_clients: int = 24, n_hours: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Fake hourly 'customers' (daily cycle, own level and phase) for tests; same shape as the real data."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_hours)
    cols = {}
    for c in range(n_clients):
        level, amp, phase = rng.uniform(5, 50), rng.uniform(1, 4), rng.uniform(0, 24)
        cols[f"MT_{c + 1:03d}"] = level + amp * np.sin(2 * np.pi * (t + phase) / 24) + 0.2 * rng.standard_normal(n_hours)
    return pd.DataFrame(cols, index=pd.date_range("2012-01-01", periods=n_hours, freq="h"))


# --------------------------------------------------------------------------- loading
def _find_file(folder: Path) -> Path:
    direct = folder / ELECTRICITY_FILE
    if direct.exists():
        return direct
    hits = list(folder.rglob(ELECTRICITY_FILE))
    if not hits:
        raise FileNotFoundError(f"{ELECTRICITY_FILE} not found under {folder}")
    return hits[0]


def load_electricity(data_dir: str | Path | None = None, start: str = "2012-01-01", use_cache: bool = True) -> pd.DataFrame:
    """Read the raw file and return HOURLY average load, one column per customer.

    Raw file: ';' separated, decimal comma, one row per 15 minutes, a reading stamped 00:15 covers
    00:00 to 00:15, so we shift stamps back 15 min and average each hour. 2011 is dropped (most
    customers had not started yet). The folder comes from QAMUTS_DATA_DIR, never hard-coded.
    """
    folder = Path(data_dir) if data_dir else config.data_dir()
    cache = config.runs_dir() / "cache" / "electricity_hourly.pkl"   # small local cache, git-ignored
    if use_cache and cache.exists():
        df = pd.read_pickle(cache)
    else:
        raw = pd.read_csv(_find_file(folder), sep=";", decimal=",", index_col=0, parse_dates=True)
        raw.index = raw.index - pd.Timedelta(minutes=15)
        df = raw.resample("1h").mean().ffill().fillna(0.0).astype("float32")
        if use_cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_pickle(cache)
    return df.loc[start:]


def customer_codes(names, dim: int) -> np.ndarray:
    """One fixed random code per customer (from a hash of the customer's name, so it does not depend on which
    customers are in the slice). The model gets it next to the window, so it CAN learn customer-specific habits,
    which is what makes there be something to forget. A never-seen customer's code was never trained on."""
    import zlib
    return np.stack([np.random.default_rng(zlib.crc32(str(n).encode())).standard_normal(dim).astype(np.float32)
                     for n in names])


# --------------------------------------------------------------------------- windows
class WindowSet:
    """A lazy list of windows: (customer, start hour) pairs inside ONE period. Nothing is copied
    until you ask for a batch, because all windows of all customers would not fit in memory."""

    def __init__(self, values: np.ndarray, clients: np.ndarray, period: tuple[int, int],
                 lookback: int, horizon: int, stride: int = 1, codes: np.ndarray | None = None):
        self.values, self.clients = values, np.asarray(clients, dtype=np.int64)
        self.codes = codes                  # [customers, id_dim] fixed ID codes, appended to every window (or None)
        self.period, self.lookback, self.horizon, self.stride = period, lookback, horizon, stride
        span = period[1] - period[0]
        self.per_client = max(0, (span - (lookback + horizon)) // stride + 1)

    def __len__(self) -> int:
        return len(self.clients) * self.per_client

    def spans(self, idx: np.ndarray | None = None):
        """(customer, first hour, last hour + 1) of each window: used by tests and the checker."""
        idx = np.arange(len(self)) if idx is None else np.asarray(idx)
        client = self.clients[idx // self.per_client]
        first = self.period[0] + (idx % self.per_client) * self.stride
        return client, first, first + self.lookback + self.horizon

    def get(self, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        client, first, _ = self.spans(idx)
        offs = np.arange(self.lookback + self.horizon)
        block = self.values[client[:, None], first[:, None] + offs[None, :]]
        t = torch.from_numpy(np.ascontiguousarray(block))
        x = t[:, :self.lookback]
        if self.codes is not None:          # the model is told WHICH customer this window belongs to
            x = torch.cat([x, torch.from_numpy(self.codes[client])], dim=1)
        return x, t[:, self.lookback:]

    def all(self, max_windows: int | None = None, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Everything as tensors; if there are more than max_windows, a fixed random sample."""
        n = len(self)
        if max_windows is not None and n > max_windows:
            idx = np.sort(np.random.default_rng(seed).choice(n, size=max_windows, replace=False))
        else:
            idx = np.arange(n)
        return self.get(idx)

    def customer_of(self, idx: np.ndarray) -> np.ndarray:
        return self.spans(idx)[0]


@dataclass
class Partition:
    """Which customers play which role."""
    forget: np.ndarray
    kept: np.ndarray
    never_seen: np.ndarray


class ElectricitySplits:
    """The finished split. Ask it for windows by group (forget / kept / never_seen) and period (train / val / test)."""

    def __init__(self, hourly: pd.DataFrame, split: config.SplitConfig | None = None,
                 task: config.TaskConfig | None = None, forget: int | list[str] = 1, seed: int = 0,
                 max_clients: int | None = None, max_hours: int | None = None):
        self.split = split or config.SplitConfig()
        self.task = task or config.TaskConfig()
        self.seed = seed
        if max_hours:
            hourly = hourly.iloc[:max_hours]
        n_hours = len(hourly)
        L, H = self.task.lookback, self.task.horizon
        self.gap = L + H                                    # empty hours between blocks
        t_end = int(self.split.train_frac * n_hours)
        v_end = int((self.split.train_frac + self.split.val_frac) * n_hours)
        self.periods = {"train": (0, t_end),
                        "val": (t_end + self.gap, v_end),
                        "test": (v_end + self.gap, n_hours)}
        for name, (a, b) in self.periods.items():
            if b - a < L + H:
                raise ValueError(f"{name} block too short for one window ({b - a} h)")

        # Drop customers that are mostly zero in the training block (they had not started yet).
        values = hourly.to_numpy(dtype=np.float32).T.copy()           # [customers, hours]
        a, b = self.periods["train"]
        active = (values[:, a:b] > 0).mean(axis=1) >= self.split.min_active_frac
        names = np.array(hourly.columns)[active]
        values = values[active]
        rng = np.random.default_rng(seed)
        if max_clients and len(names) > max_clients:            # small development slice
            keep = np.sort(rng.choice(len(names), size=max_clients, replace=False))
            names, values = names[keep], values[keep]
        self.dropped = int((~active).sum())
        self.client_ids = list(names)

        # Scale each customer by its own training-block mean and spread so errors are comparable.
        mu = values[:, a:b].mean(axis=1, keepdims=True)
        sd = values[:, a:b].std(axis=1, keepdims=True) + 1e-6
        self.mean, self.std = mu, sd
        self.values = ((values - mu) / sd).astype(np.float32)
        self.codes = customer_codes(self.client_ids, self.task.id_dim) if self.task.id_dim else None
        self.partition = self._partition(forget, rng)

    # -- who is forget / kept / never-seen
    def _partition(self, forget: int | list[str], rng: np.random.Generator) -> Partition:
        n = len(self.client_ids)
        order = rng.permutation(n)
        n_never = max(1, int(round(self.split.never_seen_frac * n)))
        never = np.sort(order[:n_never])
        pool = order[n_never:]
        if isinstance(forget, int):
            fg = np.sort(pool[:forget])
        else:
            fg = np.sort(np.array([self.client_ids.index(c) for c in forget], dtype=np.int64))
            if np.intersect1d(fg, never).size:
                raise ValueError("A forget customer is a never-seen customer; pick another.")
        kept = np.setdiff1d(pool, fg)
        if len(fg) == 0 or len(kept) == 0:
            raise ValueError("Need at least one forget customer and one kept customer.")
        return Partition(forget=fg, kept=kept, never_seen=never)

    def with_forget(self, forget: list[str]) -> "ElectricitySplits":
        """Same data, same never-seen customers, a different set of forget customers (app and E11/E12)."""
        other = object.__new__(ElectricitySplits)
        other.__dict__.update(self.__dict__)
        pool = np.concatenate([self.partition.forget, self.partition.kept])
        fg = np.sort(np.array([self.client_ids.index(c) for c in forget], dtype=np.int64))
        if not np.isin(fg, pool).all():
            raise ValueError("Forget customers must be training customers, not never-seen ones.")
        other.partition = Partition(forget=fg, kept=np.setdiff1d(pool, fg), never_seen=self.partition.never_seen)
        return other

    # -- windows
    def windows(self, group: str, period: str, stride: int = 1) -> WindowSet:
        clients = getattr(self.partition, group)
        return WindowSet(self.values, clients, self.periods[period], self.task.lookback, self.task.horizon, stride, self.codes)

    def training_windows(self, stride: int = 1) -> tuple[WindowSet, WindowSet]:
        """Everything the full-precision model trains on: kept data and forget data (forget is one marked part)."""
        return self.windows("kept", "train", stride), self.windows("forget", "train", stride)

    def sizes(self, stride: int = 1) -> dict[str, int]:
        """Number of customers and windows in every split (logged to MLflow, FR1)."""
        out = {"n_hours": int(self.values.shape[1]), "gap_hours": self.gap, "dropped_customers": self.dropped}
        for g in GROUPS:
            out[f"customers_{g}"] = int(len(getattr(self.partition, g)))
            for p in PERIODS:
                out[f"windows_{g}_{p}"] = len(self.windows(g, p, stride))
        return out
