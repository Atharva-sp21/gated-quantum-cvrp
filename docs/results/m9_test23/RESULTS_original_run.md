# Test 23 results, original run (8 Nov 2026; code lost, file recovered verbatim from the session log)

# Test 23 results (analysis exactly as pre-registered)

Seeds [0, 1, 2]. Gap vs HGS (%) and degradation vs the model's own noiseless cost.

| arm | set | clean gap | 16-shot gap | device gap | 16-shot degradation | device degradation |
|---|---|---|---|---|---|---|
| M9 | cvrp50c_test | 14.288 | 14.391 | 14.255 | +0.110 | -0.021 |
| M9 | cvrp100c_test | 21.564 | 22.147 | 21.507 | +0.524 | -0.027 |
| M9s | cvrp50c_test | 14.101 | 14.346 | 14.085 | +0.242 | -0.002 |
| M9s | cvrp100c_test | 20.768 | 21.355 | 20.610 | +0.519 | -0.113 |
| M9n | cvrp50c_test | 14.210 | 14.621 | 14.283 | +0.380 | +0.072 |
| M9n | cvrp100c_test | 20.947 | 21.533 | 20.949 | +0.605 | +0.076 |

## H23a: device-model degradation, M9 vs M9n (positive = M9 better)

| test | mean % | p (Holm) | seeds M9 better |
|---|---|---|---|
| cvrp50c_test: M9 less degraded than M9n (qpu) | +0.093 | 0.479 | 3/3 |
| cvrp100c_test: M9 less degraded than M9n (qpu) | +0.103 | 0.479 | 3/3 |

**H23a: NOT MET.**

## H23b: device-model degradation, M9 vs M9s (positive = M9 better)

| test | mean % | p (Holm) | seeds M9 better |
|---|---|---|---|
| cvrp50c_test: M9 less degraded than M9s (qpu) | +0.019 | 0.858 | 2/3 |
| cvrp100c_test: M9 less degraded than M9s (qpu) | -0.086 | 0.858 | 1/3 |

**H23b: NOT MET.**

## H23c: yield under the device model, M9 vs M9n (positive = M9 better)

| test | mean % | p (Holm) | seeds M9 better |
|---|---|---|---|
| cvrp50c_test: M9 cost < M9n cost (device) | -0.047 | 0.968 | 1/3 |
| cvrp100c_test: M9 cost < M9n cost (device) | -0.648 | 0.041 | 1/3 |

**H23c: NOT MET.**

Reported (no criterion): 16-shot degradation

* cvrp50c_test: M9 less degraded than M9n (shots16): +0.270% (p = 0.00099, 3/3 seeds)
* cvrp100c_test: M9 less degraded than M9n (shots16): +0.081% (p = 0.22, 1/3 seeds)
* cvrp50c_test: M9 less degraded than M9s (shots16): +0.133% (p = 0.222, 3/3 seeds)
* cvrp100c_test: M9 less degraded than M9s (shots16): -0.005% (p = 0.956, 1/3 seeds)
