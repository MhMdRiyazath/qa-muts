"""MUTS-21 / NFR1 / C7: every run is an MLflow run with the repeatability facts, and final runs refuse a dirty tree."""
import mlflow
import pytest

from qamuts import tracking
from qamuts.data import ElectricitySplits, synthetic_hourly
from qamuts import config

CFG = {"lr": 0.001, "model": {"name": "dlinear", "bits": 8}}


def test_run_carries_the_nfr1_facts(tmp_path):
    cell = {"model": "dlinear", "bits": 8, "technique": "channel"}
    with tracking.start_run(CFG, seed=3, task="MUTS-21", cell=cell, store=tmp_path) as run:
        mlflow.log_metric("changed_integers", 12)
    data = mlflow.get_run(run.info.run_id).data
    tags = data.tags
    for key in ("git.commit", "git.branch", "git.dirty", "config.hash", "seed", "env.python", "env.torch",
                "env.platform", "env.cuda", "task", "mode"):
        assert key in tags, key
    assert tags["seed"] == "3" and tags["task"] == "MUTS-21" and tags["mode"] == "dev"
    assert tags["git.dirty"] in ("true", "false")
    assert tags["cell.model"] == "dlinear" and tags["cell.bits"] == "8"
    assert tags["config.hash"] == tracking.config_hash(CFG)
    assert data.params["model.bits"] == "8" and data.params["lr"] == "0.001"
    assert data.metrics["changed_integers"] == 12
    assert mlflow.get_run(run.info.run_id).info.status == "FINISHED"


def test_config_hash_ignores_key_order_and_changes_with_content():
    assert tracking.config_hash({"a": 1, "b": 2}) == tracking.config_hash({"b": 2, "a": 1})
    assert tracking.config_hash({"a": 1}) != tracking.config_hash({"a": 2})


def test_full_config_is_stored_as_a_file(tmp_path):
    with tracking.start_run(CFG, seed=0, store=tmp_path) as run:
        pass
    path = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="config.json")
    assert '"bits": 8' in open(path).read()


def test_final_run_refuses_a_dirty_tree_but_dev_run_only_flags_it(tmp_path, monkeypatch):
    dirty = {"commit": "abc", "branch": "b", "dirty": True, "diff_hash": "h"}
    monkeypatch.setattr(tracking, "git_info", lambda: dirty)
    with pytest.raises(tracking.DirtyTreeError):
        with tracking.start_run(CFG, seed=0, final=True, store=tmp_path):
            pytest.fail("a final run must not start on a dirty tree")
    with tracking.start_run(CFG, seed=0, final=False, store=tmp_path) as run:
        pass
    assert mlflow.get_run(run.info.run_id).data.tags["git.dirty"] == "true"


def test_final_run_starts_on_a_clean_tree(tmp_path, monkeypatch):
    clean = {"commit": "abc", "branch": "main", "dirty": False, "diff_hash": None}
    monkeypatch.setattr(tracking, "git_info", lambda: clean)
    with tracking.start_run(CFG, seed=1, final=True, store=tmp_path) as run:
        pass
    tags = mlflow.get_run(run.info.run_id).data.tags
    assert tags["mode"] == "final" and tags["git.dirty"] == "false" and tags["git.commit"] == "abc"


def test_failed_run_is_marked_failed(tmp_path):
    with pytest.raises(ValueError):
        with tracking.start_run(CFG, seed=0, store=tmp_path) as run:
            raise ValueError("boom")
    assert mlflow.get_run(run.info.run_id).info.status == "FAILED"


def test_split_sizes_are_logged(tmp_path):
    task = config.TaskConfig(lookback=48, horizon=12)
    splits = ElectricitySplits(synthetic_hourly(n_clients=20, n_hours=3000), task=task, forget=1)
    sizes = splits.sizes(stride=5)
    with tracking.start_run(CFG, seed=0, store=tmp_path) as run:
        tracking.log_split_sizes(sizes)
    metrics = mlflow.get_run(run.info.run_id).data.metrics
    assert metrics["split.windows_forget_train"] == sizes["windows_forget_train"]
    assert metrics["split.customers_never_seen"] == sizes["customers_never_seen"]
    assert len([k for k in metrics if k.startswith("split.windows_")]) == 9
