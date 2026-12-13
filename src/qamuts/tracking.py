"""Run tracking with MLflow (C7, NFR1, MUTS-21).

Every experiment run is an MLflow run. Before anything trains, the run is stamped with the facts needed to
repeat it: the git commit, whether the working tree had uncommitted changes, the full config and its hash,
the seed and the environment. A *final* evaluation run refuses to start on a dirty tree (NFR1); a
development run only flags it.

Where the data lives: QAMUTS_MLFLOW_DIR, default `<runs dir>/mlflow` (git-ignored). On Colab point it at
Google Drive. We use a SQLite file because the model registry (MUTS-22) needs a database-backed store.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import mlflow
import torch
from mlflow.tracking import MlflowClient

from . import config

EXPERIMENT = "qa-muts"
MLFLOW_ENV = "QAMUTS_MLFLOW_DIR"


class DirtyTreeError(RuntimeError):
    """A final evaluation run was asked for while the working tree has uncommitted changes."""


# --------------------------------------------------------------------------- facts about the code and machine
def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def git_info() -> dict:
    """Commit, branch, dirty flag and a hash of any uncommitted diff."""
    status = _git("status", "--porcelain")
    diff = _git("diff", "HEAD")
    return {
        "commit": _git("rev-parse", "HEAD") or None,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD") or None,
        "dirty": bool(status),
        "diff_hash": hashlib.sha256(diff.encode()).hexdigest() if status else None,
    }


def config_json(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True, default=str)


def config_hash(cfg: dict) -> str:
    """Same config -> same hash, whatever the key order."""
    return hashlib.sha256(config_json(cfg).encode()).hexdigest()


def environment() -> dict:
    return {"python": sys.version.split()[0], "torch": torch.__version__, "mlflow": mlflow.__version__,
            "platform": platform.platform(), "cuda": str(torch.version.cuda)}


def run_tags(cfg: dict, seed: int, task: str | None, cell: dict | None, final: bool) -> dict[str, str]:
    """Every tag a run carries (NFR1). Tags are strings."""
    git = git_info()
    tags = {
        "git.commit": str(git["commit"]),
        "git.branch": str(git["branch"]),
        "git.dirty": str(git["dirty"]).lower(),          # "true" = uncommitted changes were present
        "git.diff_hash": str(git["diff_hash"]),
        "config.hash": config_hash(cfg),
        "seed": str(seed),
        "mode": "final" if final else "dev",
        "task": str(task),
    }
    tags.update({f"env.{k}": v for k, v in environment().items()})
    tags.update({f"cell.{k}": str(v) for k, v in (cell or {}).items()})
    return tags


# --------------------------------------------------------------------------- MLflow set-up
def mlflow_dir() -> Path:
    return Path(os.environ.get(MLFLOW_ENV, config.runs_dir() / "mlflow"))


def use_store(directory: str | Path | None = None) -> Path:
    """Point MLflow at one folder holding `mlflow.db` (runs, model registry) and `artifacts/` (files)."""
    folder = Path(directory) if directory else mlflow_dir()
    folder.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(folder / 'mlflow.db').resolve().as_posix()}")
    client = MlflowClient()
    if client.get_experiment_by_name(EXPERIMENT) is None:
        client.create_experiment(EXPERIMENT, artifact_location=(folder / "artifacts").resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return folder


def _flatten(d: dict, prefix: str = "") -> dict[str, str]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = str(v)[:500]
    return out


@contextlib.contextmanager
def start_run(cfg: dict, seed: int, task: str | None = None, cell: dict | None = None, final: bool = False,
              run_name: str | None = None, store: str | Path | None = None, nested: bool = False):
    """Start an MLflow run stamped with the NFR1 facts; use as `with start_run(...) as run:`.

    final=True (the real evaluation runs) refuses a dirty working tree before anything is created.
    """
    if final and git_info()["dirty"]:
        raise DirtyTreeError("Working tree has uncommitted changes; commit before a final evaluation run.")
    if not nested:                  # a nested (child) run lives in the parent's store
        use_store(store)
    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        mlflow.set_tags(run_tags(cfg, seed, task, cell, final))
        mlflow.log_params(_flatten(cfg))
        mlflow.log_dict(json.loads(config_json(cfg)), "config.json")     # the full config, untruncated
        yield run


def log_split_sizes(sizes: dict[str, int]) -> None:
    """Log the size of every split (FR1) as metrics of the active run."""
    mlflow.log_metrics({f"split.{k}": float(v) for k, v in sizes.items()})
