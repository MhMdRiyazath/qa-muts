"""Quantization quality check (E5, MUTS-29): is the quantizer sound before any forgetting?

For every cell: test error of the quantized model divided by test error of its own full-precision model.
The limits are the rule written BEFORE the runs (docs/pass-rules.md, section 5a): at most 1.05 at INT8,
1.10 at INT6, 1.25 at INT4. Cells that fail are flagged and stay in every table.
"""
from __future__ import annotations

import mlflow

from .checker import EvalData, mse
from .experiment import Cell, Workbench, all_cells
from .models import MODEL_NAMES

E5_LIMITS = {8: 1.05, 6: 1.10, 4: 1.25}      # fixed before any run (C8); never edit after seeing results


def quality_rows(wb: Workbench, data: EvalData, cells: list[Cell] | None = None) -> list[dict]:
    x, y = data.kept_test.x, data.kept_test.y
    fp_error = {m: mse(wb.fp_model(m), x, y) for m in MODEL_NAMES}
    rows = []
    for cell in cells or all_cells():
        q_error = mse(wb.quantized(cell), x, y)
        ratio = q_error / fp_error[cell.model]
        rows.append({"cell": cell.key(), "model": cell.model, "technique": cell.technique, "bits": cell.bits,
                     "fp_test_error": fp_error[cell.model], "q_test_error": q_error, "ratio": ratio,
                     "limit": E5_LIMITS[cell.bits], "sound": ratio <= E5_LIMITS[cell.bits]})
    return rows


def flagged(rows: list[dict]) -> list[dict]:
    """Cells where quantization alone breaks accuracy."""
    return [r for r in rows if not r["sound"]]


def log_quality(rows: list[dict]) -> None:
    for r in rows:
        mlflow.log_metric(f"e5.ratio.{r['cell']}", r["ratio"])
        mlflow.log_metric(f"e5.sound.{r['cell']}", float(r["sound"]))
    mlflow.log_metric("e5.cells_flagged", len(flagged(rows)))
