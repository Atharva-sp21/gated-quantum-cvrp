# Protocol correction 22b

> **Reconstructed on 7 Dec 2026.** The original pre-registration (written before the first training run, Nov 2026) was in commits that were never pushed and were lost with the session container. This restates its hypotheses and decision rules.

The first run of test 22 trained every parameter at the base learning rate (1e-4). All earlier tests used a 30x rate
on the circuit rotation angles, because trigonometric circuit parameters receive gradients orders of magnitude smaller
than classical weights. Without it the circuit did not train (angle spread 0.10 -> 0.11 over training).

Correction: `training.quantum_lr_mult=30` (`train/main.py: make_optimizer`), applied to `.circuit.angles`. The
analysis, arms and criteria of test 22 are unchanged. The uncorrected configuration is kept as arm **M9-lr1**
(`training.quantum_lr_mult=1`) and reported, not used for any decision.
