# QA-MUTS

Quantization-aware machine unlearning for time series. The framework is called **TPU**
(Target-seeking, Protected-subset Unlearning). Final-year project 6COSC023C.

## Layout

```
src/qamuts/   core package: config, data, models, quantizer, unlearner, controller, checker
tests/        pytest tests (smoke test runs on synthetic data, no dataset needed)
ui/           progress-tracking and demo UI (MUTS-3)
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
set QAMUTS_RUNS_DIR=...        # optional, default ./runs
```

## Status

Skeleton only. `models`, `quantizer`, `checker` hold the minimum for the smoke test.
Porting from the proof of concept: MUTS-4 (models, quantizer, checker), MUTS-5 (TPU, baselines, controller).
