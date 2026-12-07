# Status and plan (7 Dec 2026)

## Where the project stands
* **Question.** Does a quantum layer improve the yield of a neural CVRP solver (hybrid QGNN + MVE + RL decoder), and
  can noise be encoded so that deployment does not cost yield?
* **Answer so far (25 pre-registered tests).** No quantum layer beat its interface-matched classical twin on yield.
  Noise robustness is real but architectural: the norm-matched residual makes yield nearly invariant to shots, device
  models and ibm_fez hardware. Noise-aware training adds no pre-registered robustness at N = 50-100. Model uncertainty
  does not route test-time compute. Paper: `docs/paper/paper_draft.md` (target NeurIPS Datasets & Benchmarks or QTML).

## Data losses and what was rebuilt
1. **7 Nov 2026 workspace reset.** Code and per-seed files of tests 1-21 lost; results survive in the project record
   (restated in the paper). The hardware job ids of test 15 are recorded in the paper and the device-noise file.
2. **Early Dec 2026 container replacement.** 16 commits (M9 code, tests 22-24 results) had never been pushed because
   the Claude GitHub App is not installed on this repository, and the backup bundle was lost with the chat
   attachment. Survived verbatim from the session log: `scripts/run_test22.py`, `scripts/run_test23.py`,
   `eval/hardware.py`, `eval/test_time_compute.py`, the paper draft and the test 23 results. Rewritten to the
   recorded design: `quantum/graph_circuit.py`, `models/edge_prior.py`, the graph mode of `models/latent.py`, the
   decoder prior and noise-aware training in `models/backbone.py`, new config keys, `make_optimizer`,
   `configs/M9.yaml`, `tests/test_m9.py`, the test 24/25 and GPU scripts, the datasets and references. Tests 22-24
   were then rerun on the rebuilt code (`bash scripts/run_cpu_tier.sh`).

   **Rerun outcome (7 Dec 2026):** every pre-registered verdict replicated (H22a not met, H22b not declared,
   H23a-c not met, H24a/b not met). Not replicated: the 30x angle learning rate improving M9 (5.76% with vs 5.70%
   without in the rerun), and the sign of the test 23 CVRP100 yield effect (M9 vs M9n: -0.65% run 1, +1.1% rerun,
   neither seed-consistent). Shipped models: `checkpoints/qncobench/m9{,c}_cvrp20_seed{0,1,2}.pt` (rerun, optimizer
   state removed; see `MANIFEST_m9.json`).

## Mistakes not to repeat
1. **Unpushed work is not saved work.** Push after every result; if pushing is blocked, put a zip in Google Drive
   (chat attachments did not survive).
2. Always set `training.quantum_lr_mult` for circuit arms (the 22b bug: the circuit did not train without it).
3. Never compare a quantum arm without its interface-matched classical twin and an exact product-state ablation.
4. Check reliance (latent knockout, prior off) before interpreting a small effect.
5. Write the pre-registration before training; report non-replications.
6. Use the fitted device model for device noise, not a generic depolarising channel.
7. Evaluate noise with fixed noise seeds and average over draws.
8. Keep result files (costs.json) with the code that produced them.

## Next steps
1. **Push this work** (`Atharva-sp21` installs the Claude GitHub App, or push it yourself with collaborator access).
2. **Test 25 on hardware**: `python scripts/run_ibm_m9.py --backend ibm_fez` (dry run: `--backend FakeFez --yes`).
3. **Full-budget GPU tier**: `python scripts/run_gpu_m9.py` on a CUDA machine.
4. Fill [T25] and the full-tier rows in the paper; submit to QTML / NeurIPS D&B.
