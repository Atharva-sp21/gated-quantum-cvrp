# Test 15: real-hardware run (ibm_fez, 3 models x 5 instances, 1024 shots per basis)

two-qubit gates per node circuit: [42, 42], native depth [122, 122], line [147, 146, 145, 144, 143, 142, 141, 140]

| | gap vs HGS % |
|---|---|
| noiseless | 6.471 |
| hardware | 6.349 |
| calibrated simulation (FakeFez) | 6.291 |
| classical control CG (noiseless) | 7.033 |

Primary (hardware vs noiseless, non-inferiority margin 0.5%): mean diff -0.110% (one-sided p = 0.000143); two-sided p = 0.655.
**Hardware criterion: MET.**
Secondary: hardware vs calibrated simulation +0.054% (two-sided p = 0.18).
Secondary: hardware vs classical control -0.605% (positive = classical better; two-sided p = 0.599).