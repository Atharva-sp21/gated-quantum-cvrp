# Test 22 results, original run (Nov 2026; restated from the project record, files lost)

CVRP20 test (500), seeds 0-4, gap vs HGS (%).

| arm | greedy | x8 |
|---|---|---|
| M0+ | 5.172 | 2.207 |
| M9C | 5.136 | 2.242 |
| M9-lr1 (circuit untrained, before correction 22b) | 5.752 | 2.558 |
| M9 (corrected) | 5.612 | 2.436 |

* M9 < M0+: -0.466% (p 5e-11, 0/5 seeds). M9 < M9C: -0.498% (0/5 seeds). H22a NOT MET; H22b NOT DECLARED.
* H22c: M9 degradation at 16 shots +0.059%, under the ibm_fez model -0.001%. Reliance: latent knockout -0.062%,
  prior off +0.107% (M9C prior off +0.231%). Trained circuit angle std 0.33-0.49.
