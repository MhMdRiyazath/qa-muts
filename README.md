# QA-MUTS

Quantization-aware machine unlearning for time series. The new unlearning method has the working name **GRIT**
(final name still open). Final-year project 6COSC023C.

## Layout

```
src/qamuts/   core package: config, data, models, quantizer, unlearner, controller, checker
tests/        pytest tests (smoke test runs on synthetic data, no dataset needed)
ui/           the app (FR10)
docs/         design notes
```

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e .[dev]
pytest
```

## Configuration

The dataset (Electricity Load Diagrams, ~930 MB) is not in the repo. Point the code at it:

```
set QAMUTS_DATA_DIR=<path to the dataset folder>
set QAMUTS_RUNS_DIR=...        # optional, default ./runs (local caches)
set QAMUTS_MLFLOW_DIR=...      # optional, default ./runs/mlflow (MLflow runs and models)
```

## Status

Built from scratch from `gap-requirements.md` (Electricity first). Done: data splits, MLflow run tracking. See `docs/WORKFLOW.md` for branches, commits and tracking.
