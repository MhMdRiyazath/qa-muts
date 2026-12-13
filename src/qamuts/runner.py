"""Command-line entry points for evaluation runs: `python -m qamuts.runner quality|judge [--final]`.

Every run is an MLflow run (C7). `--final` refuses a dirty git tree (NFR1). Without it the run is a
development run: it is only flagged. Size is set by `experiment.Settings` (small slice by default).
"""
from __future__ import annotations

import argparse
import dataclasses

from . import tracking
from .checker import build_eval_data
from .experiment import Settings, Workbench, all_cells, make_splits
from .judge import build_judge, log_judge
from .quality import flagged, log_quality, quality_rows


def run_quality(settings: Settings, final: bool = False) -> list[dict]:
    splits = make_splits(settings)
    wb = Workbench(splits, settings)
    data = build_eval_data(splits, settings.eval_windows, settings.seed)
    with tracking.start_run(settings.as_config(), settings.seed, task="MUTS-29", final=final, run_name="E5 quantization quality"):
        tracking.log_split_sizes(splits.sizes(stride=24))
        rows = quality_rows(wb, data)
        log_quality(rows)
    return rows


def run_judges(settings: Settings, final: bool = False) -> dict:
    splits = make_splits(settings)
    data = build_eval_data(splits, settings.eval_windows, settings.seed)
    cache, out = {}, {}
    with tracking.start_run(settings.as_config(), settings.seed, task="MUTS-25", final=final, run_name="E3 retrained judges"):
        tracking.log_split_sizes(splits.sizes(stride=24))
        for cell in all_cells():
            out[cell.key()] = build_judge(cell, splits, settings, data, cache)
            log_judge(cell, out[cell.key()])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["quality", "judge", "problem"])
    ap.add_argument("--final", action="store_true", help="final evaluation run: refuse uncommitted changes")
    ap.add_argument("--clients", type=int, default=Settings.max_clients)
    ap.add_argument("--hours", type=int, default=Settings.max_hours)
    ap.add_argument("--seed", type=int, default=Settings.seed)
    a = ap.parse_args()
    s = dataclasses.replace(Settings(), max_clients=a.clients, max_hours=a.hours, seed=a.seed)
    if a.what == "quality":
        rows = run_quality(s, a.final)
        for r in rows:
            print(f"{r['cell']:<26} ratio {r['ratio']:.3f}  limit {r['limit']:.2f}  {'ok' if r['sound'] else 'FLAG'}")
        print(f"{len(flagged(rows))} of {len(rows)} cells flagged")
    elif a.what == "problem":
        from . import problem_check as pc
        rows = pc.problem_check(s, final=a.final)
        summ = pc.summarise(rows)
        print(f'{"method":<20}{"cells passed":>13}{"mean ints changed %":>21}{"mean forget score":>19}{"mean kept ratio":>17}')
        for name, v in summ.items():
            print(f"{name:<20}{v['cells_passed']:>10}/{v['cells']:<2}{v['mean_changed_pct']:>21.3f}{v['mean_forget_score']:>19.3f}{v['mean_kept_ratio']:>17.3f}")
        print("core gap 2 confirmed by the pre-written rule:", pc.gap_confirmed(summ, len(rows) // len(summ)))
        import json, pathlib
        out = pathlib.Path("runs") / "e1_rows.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(rows, indent=1, default=float))
    else:
        for key, n in run_judges(s, a.final).items():
            print(f"{key:<26} forget_err {n.forget_error:.4f}  test_err {n.test_error:.4f}  "
                  f"mia_win {n.mia_window_auc:.3f}  mia_cust {n.mia_customer_auc:.3f}")


if __name__ == "__main__":
    main()
