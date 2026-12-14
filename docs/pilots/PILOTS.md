# Pilot benchmarks for follow-up ideas (14 Dec 2026)

Small go/no-go experiments, CPU only. Not pre-registered; exploratory. Scripts in `scripts/pilots/`, raw numbers in
this folder.

| Idea | Pilot | Result | Verdict |
|---|---|---|---|
| Noisy co-processor offloading (norm-matched residual) | 64-dim digits, offloaded 2-layer block with multiplicative weight + additive output noise, 5 seeds | At matched reliance on the block (knockout accuracy), norm-matched residual + noise-aware training is 2.1-3.0 pp more accurate at noise 0.5 and 1-1.5 pp at 0.3 than a plain residual + NAT; clean accuracy equal or better. Without NAT the norm-matched residual is *fragile* (85% vs 96% at noise 0.2) | **Promising**: survives the reliance confound; needs a real dataset, a realistic analog noise model and a literature check |
| Test-time compute allocation | M0+ on 500 CVRP20 test, 64 units (8 greedy symmetries + 56 sampled passes), two independent sample sets | A perfect per-instance predictor (allocation chosen on an independent run) would save ~2x compute at budgets 4-8. Uncertainty signals (test 24), a probe policy and a gradient-boosted predictor on first-pass features are all *worse* than uniform (learned: 0.08-0.18 pp worse) | **Negative**: headroom exists but is not predictable from cheap signals; gains look like sampling luck |
| Dequantising graph quantum layers | Post-hoc MLP surrogate (1.3k-81k params) fitted to trained M9 circuits, swapped in, CVRP20 test, 3 seeds | Surrogate matches the circuit (delta gap -0.29 to +0.04 pp) even at R^2 0.44-0.66 | **Uninformative**: the trained M9 barely uses its circuit (knockout *improves* cost by 0.06-0.25%), so any surrogate works. Needs models that rely on the circuit |
| Seed reliability | Test 22 costs, all 3-of-5 seed subsets | Effects >= 0.3 pp never flip; the 0.04-0.1 pp M9 vs M9-lr1 effect flips sign in 30% of 3-seed subsets; SD of per-seed differences 0.05-0.37 pp | Real but modest; benchmark-track material |
| Bonus: quantum-inspired classical prior | Test 22 costs | The classical twin M9C beats plain POMO M0+ (greedy -0.085%, p = 0.021; x8 -0.048%, p = 0.0076; per-seed means 5/5); switching its edge prior off costs 0.37 pp | Small, consistent; fits "quantum-inspired computation" |

## CIFAR-10 offload pilot (final: 33 runs, 3 seeds per config)

Criterion, committed before any run (commit 3d8bd62): averaged over 3 seeds, at matched
reliance (knockout accuracy within 10 pp), normres+NAT beats residual+NAT by >= 1 pp at
sigma = 0.05 and 0.1, with clean accuracy no more than 1 pp lower.

| config | clean | s=0.05 | s=0.1 | s=0.15 | knockout |
|---|---|---|---|---|---|
| normres 0.5 +NAT | 75.25 ± 0.58 | 55.14 ± 2.52 | 30.47 ± 3.09 | 21.15 ± 2.52 | 22.85 ± 3.82 |
| normres 1 +NAT | 76.74 ± 1.84 | 63.32 ± 1.76 | 39.12 ± 2.90 | 25.39 ± 2.17 | 17.97 ± 3.54 |
| normres 2 +NAT | 78.13 ± 0.33 | 70.81 ± 1.03 | 50.63 ± 3.54 | 32.14 ± 4.51 | 11.04 ± 1.74 |
| normres 4 +NAT | 78.94 ± 0.53 | 71.72 ± 1.76 | 50.71 ± 4.41 | 31.67 ± 4.28 | 9.92 ± 1.03 |
| residual 1 +NAT | 78.93 ± 0.69 | 74.74 ± 1.01 | 62.73 ± 3.34 | 46.01 ± 4.30 | 16.67 ± 4.89 |
| residual 0.5 +NAT | 78.65 ± 0.26 | 74.43 ± 0.54 | 60.40 ± 1.04 | 41.76 ± 2.12 | 11.17 ± 0.56 |
| residual 0.25 +NAT | 79.07 ± 0.29 | 74.04 ± 0.94 | 58.67 ± 3.91 | 40.01 ± 4.71 | 12.46 ± 0.44 |
| chain (= residual 0) +NAT | 79.81 ± 0.87 | 75.87 ± 1.23 | 62.76 ± 2.54 | 43.06 ± 3.35 | 10.00 ± 0.00 |
| normres 1, no NAT | 80.07 ± 0.17 | 53.56 ± 3.77 | 27.69 ± 2.33 | 18.91 ± 1.28 | 16.36 ± 0.62 |
| residual 1, no NAT | 80.92 ± 0.28 | 73.00 ± 1.86 | 51.02 ± 3.75 | 31.08 ± 1.85 | 15.36 ± 3.16 |

Mean ± SD over seeds 0-2. Full summary: `cifar_offload.json`.

Verdict: **FAIL.** At matched reliance (normres 1 vs residual 1, knockout 18 vs 17), normres+NAT
is 11.4 pp worse at sigma=0.05, 23.6 pp worse at sigma=0.1, and 2.2 pp worse clean. Every normres
scale is worse than every residual scale at every sigma > 0.
The digits-scale advantage does not transfer to a conv network on CIFAR-10. Idea 1 is dropped.
