# Test 23 pre-registration: noise encoding of M9 where noise matters

> **Reconstructed on 7 Dec 2026.** The original pre-registration (written before the first training run, Nov 2026) was in commits that were never pushed and were lost with the session container. This restates its hypotheses and decision rules, which are also encoded in `scripts/run_test23.py` (that file survived verbatim).

## Motivation
An exploratory scan found 16-shot degradation growing with graph size and clustering (+0.5% at N = 20 to +2.7% at
N = 200, clustered). Test 23 asks whether diffusion noise-aware training protects yield there.

## Arms (trained on clustered CVRP50, capacity 40; d_model 64, batch 16, 30 steps x 30 epochs; seeds 0-2)
* **M9**: diffusion noise training (beta log-uniform in [1e-4, 0.35], probability 0.5 per batch).
* **M9s**: Gaussian shot-noise training (16-1024 shots).
* **M9n**: no noise training.

## Evaluation
Clustered CVRP50 (200) and CVRP100 (100) test sets with HGS references; greedy; noiseless, 16 shots (binomial) and the
ibm_fez-fitted device model (1024 shots); noisy conditions averaged over 3 draws.

## Hypotheses (Holm within each family over the two test sets; "seeds" = M9 better in >= 2/3 seeds)
* **H23a**: M9 degrades less than M9n under the device model.
* **H23b**: M9 degrades less than M9s under the device model.
* **H23c**: M9's cost under the device model is lower than M9n's.
A family is MET if both sets have Holm p < 0.05, a positive mean effect and the seed criterion. 16-shot degradation is
reported without a criterion.
