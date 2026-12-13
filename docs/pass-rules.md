---
title: Pass rules, written before any evaluation run (MUTS-24, C8)
kind: note
date: 2026-12-13
---
# Pass rules (C8)

**Written and committed before any evaluation run.** The git history of `code/` shows this file (`code/docs/pass-rules.md`, an identical copy) was committed before the first run it judges. **These rules are never edited after seeing results.** A later change is a dated amendment at the bottom of this file, never an edit above it. You (Mohamed) may change a rule before the first evaluation run, never after.

Sources: sections 3, 5 and 5a of `gap-requirements.md`; your answers of 13 Dec 2026 (forget score, kept ratio). Numbers come from there. Where this note had to *reuse* an existing number to make a rule complete, it says so under "Derived by reuse" so you can change it first.

## Definitions (fixed)
- **Cell** = one model (DLinear, MLP, PatchTST) x one quantizer (per-channel, per-tensor, clip) x one bit width (INT8, INT6, INT4) = 27 cells per dataset. Dataset for now: Electricity (D2).
- **Forget score** = the model's error on the forget data divided by the retrained judge's error on the same windows. Error is mean squared error on per-customer scaled data.
- **Kept-data error ratio** = error on kept customers' validation windows after forgetting divided by the error of the same quantized model before forgetting.
- **Changed integers** = integer weights whose value differs from before the forget request.

## The rules, by evaluation
| Evaluation | Judged by | Rule |
|---|---|---|
| **E1** problem check (old methods, nearest rounding) | Derived by reuse of the E2 cell rule and the E2 bar | A cell passes if forget score is within 0.8 to 1.2 **and** kept-data error ratio is at most 1.10. **Core gap 2 is confirmed** if every old method passes fewer than 18 of the 27 cells under nearest rounding. Changed integers (%) is reported for every cell, with no threshold. Failures are shown, not hidden. |
| **E2** main result | `gap-requirements.md` section 5 | A cell passes if forget score is within 0.8 to 1.2 **and** kept-data error ratio is at most 1.10. **Success** = at least 18 of 27 cells, **and** at least 5 of 9 cells for every model, **and** more passing cells than every old method. |
| **E3** retrained reference | Reference, no pass/fail | Defines the forget score. Test error and attack AUC of the retrained model are reported. Used only as the judge (C3). |
| **E4** full-precision reference row | Reference, no pass/fail | Same measures as E2, labelled as a reference and never counted towards E2. |
| **E5** quantization quality | `gap-requirements.md` section 5a | Test error of the quantized model divided by test error of its full-precision model must be at most **1.05 at INT8, 1.10 at INT6, 1.25 at INT4**. Cells that fail are flagged and **kept in every table**. |
| **E6** reference-free check | `gap-requirements.md` section 5a | The controller's "worked / did not work" verdict agrees with the judge's verdict in at least **80%** of runs **and** says "worked" when the judge says it did not in at most **10%** of runs. Also reported: how many true passes it catches. |
| **E7** cost | Report only | Seconds and peak MB of one forget request per model and bit width, on the device chosen in O4 (open). No pass/fail. |
| **E8** ablation | Derived by reuse of the E2 cell rule | Each variant is scored with the E2 cell rule. A part "matters" if removing it lowers the number of passing cells, tested with the E15 paired test. |
| **E9** membership inference | `gap-requirements.md` section 5a | Two attacks, both reported: per window, and per customer (average error over the customer's windows). A method passes if its attack AUC is within **0.05** of the retrained judge's AUC. 0.5 means the attacker cannot tell. |
| **E10** repeats | Report only | Mean and spread (standard deviation) of every measure per cell over fresh seeds. The number of seeds waits on O3. |
| **E11** several requests in a row | `gap-requirements.md` section 5 | After **every** request the kept-data error ratio is at most **1.10**; the E2 cell rule is also reported after each request. |
| **E12** forget-data size | Same as E2 | The E2 cell rule, for 1, 2 and 5 customers forgotten at once. |
| **E13** cost against retraining | Report only | Speed-up factor and memory against retraining from scratch and quantizing again. The claim "cheaper" needs a factor above 1. |
| **E14** controls | Derived by reuse of the E2 cell rule | The do-nothing model and the same number of integers changed at random are scored with the E2 cell rule. They support the method only if they pass **fewer** cells than the method. |
| **E15** statistics | `gap-requirements.md` section 5 | For each model, a paired test across seeds and cells of the new method's passes against each old method's, with a 95% confidence interval. "Better than old methods" is claimed only if the interval excludes zero. |

## Hard rules every run must respect (C1 to C9)
No full-precision copy of the model being made to forget (C1), no retraining from scratch (C2), the retrained model is only the judge (C3), real integer weights (C4), built from scratch (C5), only Electricity, ETT and Traffic (C6), every run in MLflow (C7), these rules before the runs (C8), no fallback plans (C9).

## Derived by reuse (you may change these before the first run)
1. **E1:** "core gap 2 confirmed if every old method passes fewer than 18 of 27 cells". The 18 is the E2 bar reused.
2. **E8 and E14:** scored with the E2 cell rule, no new numbers.

## Not fixed yet, waiting on you (not decided here)
- **Seeds per cell (O3).** How one cell's pass is decided when it is run on several seeds (for example the mean over seeds, or the majority) is **not** fixed by `gap-requirements.md`. It waits on O3 and will be added as a dated amendment **before the first multi-seed evaluation run**. Until then every development run uses one seed and is labelled a development run on a slice, not the evaluation.
- **Edge device (O4)** for E7.
- **Datasets after Electricity (O7).**

## Amendments
**A1, 13 Dec 2026 (before any evaluation run; the 13 Dec E1 run was a development run on a slice).** Reason: on the development slice a model that does nothing already scores 0.89 to 1.0 in every cell, inside the 0.8 to 1.2 band, even with 1, 4 or 8 forget customers and up to 30 training epochs (see `notes/2026-12-13-finding-do-nothing-passes.md`). Chosen by Mohamed: "do as recommended", recommendation = option 3 as a label, no threshold moved.
- A cell is labelled **"has something to forget"** if the do-nothing model **fails** the E2 forget-score band in that cell (score outside 0.8 to 1.2).
- Every pass count (E1, E2, E8, E12, E14) is reported **twice**: over all cells (the rule as written above), and over labelled cells only.
- A claim ("core gap 2 confirmed", "E2 success", "a part matters") is made **only on labelled cells**, with the bars scaled in proportion (18 of 27 is two thirds of the labelled cells; 5 of 9 per model is five ninths of that model's labelled cells, rounded up). The per-cell rule (band 0.8 to 1.2, kept ratio at most 1.10) and every number above stay as they were.
- If **no** cell is labelled, the result is reported as "nothing to forget on this data", not as a pass or a fail.
