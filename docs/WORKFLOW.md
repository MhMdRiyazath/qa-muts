# Workflow

**Two-minute version.** `main` always passes the tests. Work happens on short branches, merged by pull request.
Every commit names its task. Every run is an MLflow run tied to the exact commit. Big files stay out of git.

## Branches
- `main`: always runnable. No direct commits once a feature branch is practical.
- `feat/MUTS-<n>-<slug>`: a task. `exp/<slug>`: an experiment that may be thrown away. `fix/<slug>`: a bug.
- Merge by pull request (squash is fine). No `develop` branch, no Gitflow.

## Commits
`MUTS-<n>: imperative summary`, one idea each. Example: `MUTS-5: add stop controller`.

## Tags
Only at real milestones: `v0.1-models-quantizer`, `v0.2-method`, `ipd-2027-01-28` for the submission.
`results-<date>` for any set of numbers quoted in slides or the report.

## Run tracking (MLflow)
Every run is an MLflow run (rule C7). Use `qamuts.tracking.start_run(config, seed, task, cell, final)`:

```python
from qamuts import tracking
with tracking.start_run(cfg, seed=0, task="MUTS-27", cell={"model": "dlinear", "bits": 4}) as run:
    mlflow.log_metric("forget_score", 1.02)
```

Each run is tagged with: `git.commit`, `git.dirty` (uncommitted changes present), `git.diff_hash`, `config.hash`,
`seed`, `env.*` (python, torch, mlflow, platform, cuda), `mode` (dev or final), `task` and `cell.*`.
The full config is stored as `config.json` and as parameters. `final=True` (the real evaluation runs)
**refuses a dirty tree**; development runs only flag it.

Where the data goes: `QAMUTS_MLFLOW_DIR` (default `runs/mlflow`, git-ignored): a SQLite file plus an `artifacts/`
folder. On Colab point it at Google Drive. To view runs: `mlflow ui --backend-store-uri sqlite:///<dir>/mlflow.db`.
For the demo, copy the MLflow folder from Drive to the laptop first.

## Large files
| What | Where | In git? |
|---|---|---|
| Dataset | Google Drive, path in `QAMUTS_DATA_DIR` | no |
| MLflow data and model files | Google Drive, `QAMUTS_MLFLOW_DIR` | no (git-ignored) |
| Final results quoted in slides/report | `results/` | yes |
| Models behind slide results | zip on Drive | no |

Training runs on Google Colab. Colab clones this public repo, so push before a run.