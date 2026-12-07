# Test 22 pre-registration: M9 against classical POMO and against its classical twin

> **Reconstructed on 7 Dec 2026.** The original pre-registration (written before the first training run, Nov 2026) was in commits that were never pushed and were lost with the session container. This restates its hypotheses and decision rules, which are also encoded in `scripts/run_test22.py` (that file survived verbatim). The rerun reported in
`RESULTS.md` was run on the rebuilt code under exactly these rules.

## Arms (CVRP20, CPU tier: d_model 64, 4 heads, FFN 128, batch 32, 50 steps x 40 epochs, seeds 0-4)
* **M9** (`configs/M9.yaml`): graph quantum layer, MVE latent, normalized residual, decoder edge prior, diffusion
  noise-aware training, MVE advantage, symmetry augmentation, 30x learning rate on circuit angles.
* **M9C**: M9 with the circuit replaced by its interface-matched classical twin (`model.backend=classical_bottleneck`).
* **M0+**: classical POMO trained with the same recipe (MVE advantage, augmentation).

## Data
`datasets/bench/cvrp20_val.npz` (256, model selection) and `cvrp20_test.npz` (500, all reported numbers), PyVRP HGS
references at 0.5 s per instance.

## Hypotheses and decision rules
Per-instance relative improvement 100 (c_ctrl - c_M9) / c_ctrl, averaged over seeds; paired Wilcoxon over instances;
Holm correction over the four tests {M0+, M9C} x {greedy, x8 augmentation}.
* **H22a (M9 < M0+)**: MET if, for greedy or x8, Holm p < 0.05, mean improvement > 0 and M9 is better in >= 4/5 seeds.
* **H22b (quantum benefit, M9 < M9C)**: DECLARED only under the same rule against M9C.
* **H22c (reported, no criterion)**: M9's degradation at 16 shots and under the ibm_fez-fitted device model (1024 shots,
  mean of 3 noise draws); reliance diagnostics (latent knockout, edge prior off; M9C prior off).
