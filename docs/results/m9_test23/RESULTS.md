# Test 23 results (analysis exactly as pre-registered)

Seeds [0, 1, 2]. Gap vs HGS (%) and degradation vs the model's own noiseless cost.

| arm | set | clean gap | 16-shot gap | device gap | 16-shot degradation | device degradation |
|---|---|---|---|---|---|---|
| M9 | cvrp50c_test | 13.320 | 13.587 | 13.420 | +0.258 | +0.094 |
| M9 | cvrp100c_test | 18.853 | 19.253 | 18.908 | +0.360 | +0.057 |
| M9s | cvrp50c_test | 13.764 | 14.022 | 13.724 | +0.254 | -0.019 |
| M9s | cvrp100c_test | 20.649 | 21.685 | 20.592 | +0.870 | -0.021 |
| M9n | cvrp50c_test | 13.689 | 13.827 | 13.659 | +0.144 | -0.014 |
| M9n | cvrp100c_test | 20.787 | 21.561 | 20.810 | +0.686 | +0.033 |

## H23a: device-model degradation, M9 vs M9n (positive = M9 better)

| test | mean % | p (Holm) | seeds M9 better |
|---|---|---|---|
| cvrp50c_test: M9 less degraded than M9n (qpu) | -0.108 | 0.388 | 1/3 |
| cvrp100c_test: M9 less degraded than M9n (qpu) | -0.024 | 0.703 | 2/3 |

**H23a: NOT MET.**

## H23b: device-model degradation, M9 vs M9s (positive = M9 better)

| test | mean % | p (Holm) | seeds M9 better |
|---|---|---|---|
| cvrp50c_test: M9 less degraded than M9s (qpu) | -0.113 | 0.372 | 1/3 |
| cvrp100c_test: M9 less degraded than M9s (qpu) | -0.078 | 0.601 | 2/3 |

**H23b: NOT MET.**

## H23c: yield under the device model, M9 vs M9n (positive = M9 better)

| test | mean % | p (Holm) | seeds M9 better |
|---|---|---|---|
| cvrp50c_test: M9 cost < M9n cost (device) | +0.142 | 0.214 | 3/3 |
| cvrp100c_test: M9 cost < M9n cost (device) | +1.109 | 0.0131 | 2/3 |

**H23c: NOT MET.**

Reported (no criterion): 16-shot degradation

* cvrp50c_test: M9 less degraded than M9n (shots16): -0.114% (p = 0.318, 0/3 seeds)
* cvrp100c_test: M9 less degraded than M9n (shots16): +0.326% (p = 0.22, 3/3 seeds)
* cvrp50c_test: M9 less degraded than M9s (shots16): -0.004% (p = 0.791, 1/3 seeds)
* cvrp100c_test: M9 less degraded than M9s (shots16): +0.511% (p = 0.00897, 3/3 seeds)