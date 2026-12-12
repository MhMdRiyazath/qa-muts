import json

import pytest

from qamuts import runlog


def test_run_record_and_index(tmp_path):
    cfg = {"lr": 0.001}
    with runlog.start_run(cfg, seed=3, task="MUTS-2", cell={"model": "dlinear", "bits": 8, "technique": "channel"},
                          runs_root=tmp_path) as run:
        assert json.loads((run.dir / "run.json").read_text())["status"] == "running"
        run.finish(metrics={"forget_score": 1.0})
    rec = json.loads((run.dir / "run.json").read_text())
    assert rec["status"] == "done" and rec["seed"] == 3 and rec["config"] == cfg
    assert rec["schema_version"] == 1 and "commit" in rec["git"] and "dirty" in rec["git"]
    lines = (tmp_path / "index.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["run_id"] == rec["run_id"]


def test_failed_run_is_recorded(tmp_path):
    with pytest.raises(ValueError):
        with runlog.start_run({}, seed=0, runs_root=tmp_path) as run:
            raise ValueError("boom")
    assert json.loads((run.dir / "run.json").read_text())["status"] == "failed"


def test_strict_refuses_dirty_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "git_info", lambda: {"commit": "x", "branch": "b", "dirty": True, "diff_hash": "h"})
    with pytest.raises(runlog.DirtyTreeError):
        runlog.start_run({}, seed=0, strict=True, runs_root=tmp_path)
    runlog.start_run({}, seed=0, strict=False, runs_root=tmp_path)   # dev run is only flagged
