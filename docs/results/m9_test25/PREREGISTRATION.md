# Test 25 pre-registration: M9 on IBM Quantum hardware

> **Reconstructed on 7 Dec 2026.** The original pre-registration (written before the first training run, Nov 2026) was in commits that were never pushed and were lost with the session container. This restates its hypotheses and decision rules. `eval/hardware.py` survived verbatim; `scripts/run_ibm_m9.py` was rewritten to the same protocol.

## Design
Test 22's M9 models (seeds 0-2) on the first 5 instances of the CVRP20 test set (15 model-instance pairs; 315 node
circuits per basis), 1024 shots per circuit and basis, on ibm_fez (fallback: the least-busy Heron r2 device). Every
node circuit is compiled onto the backend's lowest-error line of 8 qubits (42 two-qubit gates, no SWAPs).

## Outcomes
* **H25a (non-inferiority)**: hardware gap minus noiseless gap < 0.5 percentage points (paired, one-sided).
* **H25b (model validity, reported)**: hardware gap vs the gap predicted by the ibm_fez-fitted device model.
* **Signal (reported)**: correlation and retention (least-squares slope) of hardware vs ideal readouts.
With 15 pairs the test is small; it is reported as a deployment check, not as evidence of advantage.

## Status
Pending: needs the user's IBM Quantum account (`python scripts/run_ibm_m9.py --backend ibm_fez`).
