# Test 24 pre-registration: uncertainty-routed test-time compute

> **Reconstructed on 7 Dec 2026.** The original pre-registration (written before the first training run, Nov 2026) was in commits that were never pushed and were lost with the session container. This restates its hypotheses and decision rules. `eval/test_time_compute.py` survived verbatim; `scripts/run_test24.py` was rewritten to the same rules.

## Question
Can model uncertainty decide which instances get extra augmentation passes, at a fixed average budget?

## Design
For each test 22 model (M9 and M0+, seeds 0-4), greedy POMO is run once per each of the 8 symmetries on the CVRP20
test set (500). At an average budget B in {2, 3, 4} passes, a guided policy gives all 8 passes to the top (B-1)/7 of
instances by its score and 1 pass to the rest; it is scored exactly (best of the first k passes). Policies: uniform (B
passes each), random, POMO spread (coefficient of variation over the POMO starts of the identity pass), MVE (predicted
cost sigma), MVE gap (predicted mean cost minus achieved cost), oracle (true 8-pass benefit; upper bound).

## Hypotheses
Paired Wilcoxon of per-instance relative improvement over uniform, averaged over seeds; Holm over all (model, signal,
budget) tests.
* **H24a**: POMO-spread allocation beats uniform for M9 at some budget (Holm p < 0.05, positive mean, >= 4/5 seeds).
* **H24b**: MVE allocation beats uniform for M9 under the same rule.
