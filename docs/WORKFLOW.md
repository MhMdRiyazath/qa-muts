# Workflow

**Two-minute version.** `main` always passes the tests. Work happens on short branches, merged by pull request.
Every commit names its task. Every run writes a record tied to the exact commit. Big files stay out of git.

## Branches
- `main`: always runnable. No direct commits once a feature branch is practical.
- `feat/MUTS-<n>-<slug>`: a task. `exp/<slug>`: an experiment that may be thrown away. `fix/<slug>`: a bug.
- Merge by pull request (squash is fine). No `develop` branch, no Gitflow.

## Commits
`MUTS-<n>: imperative summary`, one idea each. Example: `MUTS-5: add TPU stop-target controller`.

## Tags
Only at real milestones: `v0.1-models-quantizer`, `v0.2-tpu`, `ipd-2027-01-28` for the submission.
`results-<date>` for any set of numbers quoted in slides or the report.

## Run records
Every entry point calls `qamuts.runlog.start_run(config, seed, task, cell)`. It writes
`runs/<run_id>/run.json` (git commit, branch, dirty flag, diff hash, full config and its hash, seed, environment,
metrics, artefacts) and appends one line to `runs/index.jsonl`. `strict=True` refuses a dirty working tree
(used for the final 27-cell evaluation); dev runs are only flagged.

## Large files
| What | Where | In git? |
|---|---|---|
| Dataset | Google Drive, path in `QAMUTS_DATA_DIR` | no |
| Run outputs, checkpoints | Google Drive, `QAMUTS_RUNS_DIR` | no (git-ignored) |
| Final results quoted in slides/report | `results/` | yes |
| Checkpoints behind slide results | zip on Drive | no |

Training runs on Google Colab. Colab clones this public repo, so push before a run.

## Running on Colab
Open `notebooks/colab_smoke.ipynb` in Colab (or upload it) and run top to bottom. It mounts Drive,
clones this repo, installs it, runs the tests and writes one run record to Drive.
