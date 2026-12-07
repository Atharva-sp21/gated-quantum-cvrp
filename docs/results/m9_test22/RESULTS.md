# Test 22 results (analysis exactly as pre-registered)

Seeds [0, 1, 2, 3, 4]; CVRP20 test, 500 instances; gap vs HGS (%).

| arm | greedy | x8 | latent knockout | prior off | 16 shots | ibm_fez model |
|---|---|---|---|---|---|---|
| M0+ | 5.154 | 2.179 | - | - | - | - |
| M9C | 5.021 | 2.121 | 5.412 | 5.391 | - | - |
| M9-lr1 | 5.698 | 2.419 | 5.538 | 5.742 | 5.702 | 5.691 |
| M9 | 5.757 | 2.454 | 5.611 | 5.817 | 5.754 | 5.728 |

| test | decoding | mean rel. improvement % (positive = M9 better) | p (Holm) | seeds M9 better |
|---|---|---|---|---|
| M9 < M0+ | greedy | -0.618 | 4.55e-19 | 0/5 |
| M9 < M0+ | x8 | -0.278 | 1.3e-19 | 0/5 |
| M9 < M9C | greedy | -0.747 | 4.66e-25 | 0/5 |
| M9 < M9C | x8 | -0.334 | 1.23e-22 | 0/5 |

**H22a (M9 < M0+): NOT MET.**
**H22b (quantum benefit, M9 < M9C): NOT DECLARED.**

H22c (reported): degradation of M9 vs its noiseless greedy cost: 16 shots -0.004%, ibm_fez model -0.027%; reliance: latent knockout -0.135%, prior off +0.058% (M9C prior off +0.346%).