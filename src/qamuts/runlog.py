"""Run records: every experiment run writes runs/<run_id>/run.json and appends to runs/index.jsonl.

Ties each result to the exact code (git commit, dirty flag), config and seed that produced it.
The schema is fixed by MUTS-2; the tracking UI (MUTS-3) reads index.jsonl.
"""
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from . import config

SCHEMA_VERSION = 1


class DirtyTreeError(RuntimeError):
    """Raised in strict mode when the working tree has uncommitted changes."""


def _git(*args, cwd=None) -> str:
    out = subprocess.run(["git", *args], cwd=cwd or config.ROOT, capture_output=True, text=True)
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


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Run:
    """One experiment run. Use as a context manager, or call finish() yourself."""

    def __init__(self, run_id, directory, record):
        self.run_id, self.dir, self.record = run_id, Path(directory), record

    def _write(self):
        (self.dir / "run.json").write_text(json.dumps(self.record, indent=2), encoding="utf-8")

    def finish(self, metrics=None, artefacts=None, status="done"):
        self.record.update(finished=_now(), status=status, metrics=metrics or {}, artefacts=artefacts or {})
        self._write()
        summary = {k: self.record[k] for k in ("run_id", "task", "status", "cell", "metrics", "started", "finished")}
        summary["commit"] = self.record["git"]["commit"]
        summary["dirty"] = self.record["git"]["dirty"]
        with (self.dir.parent / "index.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.record["status"] == "running":
            self.finish(status="failed" if exc_type else "done")
        return False


def start_run(cfg: dict, seed: int, task: str = None, cell: dict = None, strict: bool = False, runs_root=None) -> Run:
    """Create runs/<run_id>/run.json (status 'running') before any training starts.

    strict=True refuses a dirty working tree (use for the final evaluation runs).
    """
    git = git_info()
    if strict and git["dirty"]:
        raise DirtyTreeError("Working tree has uncommitted changes; commit before a strict run.")
    cfg_json = json.dumps(cfg, sort_keys=True, default=str)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    parts = [stamp] + [str(cell[k]) for k in ("model", "bits", "technique") if cell and k in cell] + [f"s{seed}"]
    run_id = "-".join(parts)
    root = Path(runs_root) if runs_root else config.runs_dir()
    directory = root / run_id
    directory.mkdir(parents=True, exist_ok=False)
    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "task": task,
        "started": _now(),
        "finished": None,
        "status": "running",
        "git": git,
        "config": cfg,
        "config_sha256": hashlib.sha256(cfg_json.encode()).hexdigest(),
        "seed": seed,
        "cell": cell or {},
        "env": {"python": sys.version.split()[0], "torch": torch.__version__,
                "platform": platform.platform(), "cuda": torch.version.cuda},
        "metrics": {},
        "artefacts": {},
    }
    run = Run(run_id, directory, record)
    run._write()
    return run
