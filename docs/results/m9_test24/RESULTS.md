# Test 24 results (analysis exactly as pre-registered)

CVRP20 test (500 instances), seeds [0, 1, 2, 3, 4]. Mean gap to HGS (%) of each allocation policy at an average of B of the 8 augmentation passes; policies other than uniform give 8 passes to the top (B-1)/7 of instances by score and 1 to the rest. Oracle = true benefit of 8 passes (upper bound).

## M9

| policy | B = 2 | B = 3 | B = 4 |
|---|---|---|---|
| uniform | 4.424 | 3.606 | 3.261 |
| random | 5.287 | 4.821 | 4.358 |
| POMO spread | 5.432 | 5.040 | 4.605 |
| MVE | 5.309 | 4.860 | 4.390 |
| MVE gap | 5.347 | 4.935 | 4.477 |
| oracle | 4.564 | 3.785 | 3.225 |

## M0+

| policy | B = 2 | B = 3 | B = 4 |
|---|---|---|---|
| uniform | 3.920 | 3.245 | 2.906 |
| random | 4.707 | 4.288 | 3.841 |
| POMO spread | 4.845 | 4.496 | 4.130 |
| MVE | 4.710 | 4.294 | 3.855 |
| MVE gap | 4.817 | 4.428 | 4.065 |
| oracle | 4.041 | 3.330 | 2.828 |

## Uncertainty-guided vs uniform allocation (positive = guided better)

| model | signal | B | mean rel. improvement % | p (Holm) | seeds guided better |
|---|---|---|---|---|---|
| M9 | POMO spread | 2 | -0.972 | 1.74e-55 | 0/5 |
| M9 | POMO spread | 3 | -1.389 | 1.02e-65 | 0/5 |
| M9 | POMO spread | 4 | -1.308 | 2.12e-58 | 0/5 |
| M9 | MVE | 2 | -0.856 | 1.43e-47 | 0/5 |
| M9 | MVE | 3 | -1.219 | 1.74e-57 | 0/5 |
| M9 | MVE | 4 | -1.103 | 1.1e-50 | 0/5 |
| M0+ | POMO spread | 2 | -0.897 | 4.81e-55 | 0/5 |
| M0+ | POMO spread | 3 | -1.219 | 1.35e-61 | 0/5 |
| M0+ | POMO spread | 4 | -1.196 | 9.22e-62 | 0/5 |
| M0+ | MVE | 2 | -0.771 | 9.45e-51 | 0/5 |
| M0+ | MVE | 3 | -1.026 | 4.86e-57 | 0/5 |
| M0+ | MVE | 4 | -0.932 | 2.06e-51 | 0/5 |

**H24a (POMO spread-guided allocation beats uniform for M9 at some budget): NOT MET.**

**H24b (MVE-guided allocation beats uniform for M9 at some budget): NOT MET.**
