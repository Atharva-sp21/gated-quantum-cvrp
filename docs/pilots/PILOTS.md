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

## CIFAR-10 offload pilot (interim: 20 of 33 runs, 2 of 3 seeds per config)

Criterion, committed before any run (commit 3d8bd62): averaged over 3 seeds, at matched
reliance (knockout accuracy within 10 pp), normres+NAT beats residual+NAT by >= 1 pp at
sigma = 0.05 and 0.1, with clean accuracy no more than 1 pp lower.

| config (NAT) | clean | s=0.05 | s=0.1 | s=0.15 | knockout |
|---|---|---|---|---|---|
| normres 0.5 | 74.91 | 56.21 | 31.45 | 21.99 | 22.74 |
| normres 1   | 75.81 | 63.13 | 39.56 | 26.34 | 17.30 |
| normres 2   | 78.12 | 71.07 | 51.07 | 32.10 | 11.57 |
| normres 4   | 78.80 | 71.87 | 51.14 | 31.77 |  9.55 |
| residual 1  | 78.60 | 75.05 | 64.19 | 47.70 | 16.19 |
| residual 0.5| 78.69 | 74.71 | 60.72 | 41.44 | 10.88 |
| residual 0.25| 79.24| 74.17 | 58.69 | 40.09 | 12.23 |
| chain (= residual 0) | 79.33 | 75.22 | 61.51 | 41.34 | 10.00 |

Verdict: **FAIL.** At matched reliance (normres 1 vs residual 1, knockout 17 vs 16), normres+NAT
is 12 pp worse at sigma=0.05, 25 pp worse at sigma=0.1, and 3 pp worse clean. Every normres
scale is worse than every residual scale. The gap is far too large for the third seed to reverse.
The digits-scale advantage does not transfer to a conv network on CIFAR-10. Idea 1 is dropped.
