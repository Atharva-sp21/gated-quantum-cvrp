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
