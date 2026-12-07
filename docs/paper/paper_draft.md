# When Does a Quantum Layer Help a Neural Routing Solver? A Pre-Registered Study of Graph-Structured Quantum Layers, Noise Encoding and Real-Hardware Deployment

*Draft (8 Nov 2026). Target: NeurIPS Datasets & Benchmarks track / QTML. Results from tests 1-21 are restated from the
project record (the code and per-seed files of those tests were lost in a workspace reset on 7 Nov 2026; summaries,
hardware job ids and the user's result files survive in `recovered/` and `docs/STATUS_AND_PLAN.md`). Tests 22-25 were
rerun on the rebuilt code in this repository. [T25] marks the pending M9 hardware run.*

## Abstract
Parameterised quantum circuits are increasingly inserted into neural solvers for vehicle routing, with reported gains in
cost and parameter count. These claims are rarely tested against interface-matched classical blocks, entanglement
ablations, or the shot and device noise any quantum deployment incurs.

We study hybrid quantum-classical POMO solvers for the capacitated vehicle routing problem across **25 pre-registered
tests**. The tests cover five quantum-layer designs, including a graph-structured layer in which **each qubit is a
customer** and the entangling Hamiltonian is the instance's own distance and capacity structure, and a final
architecture (M9) that feeds this layer's correlators to the decoder as an uncertainty-gated edge prior. Every test
includes an exact product-state ablation and a classical twin with the same inputs and outputs. The models are trained
with RL using a mean-variance-estimation (MVE) advantage.

Findings:
1. **No quantum layer beat its classical twin on yield** in any test, task (CVRP20, CVRP50, TSP20) or placement.
   Entangling the qubits never helped, and a quantum block that the network is forced to rely on is 0.5-1.8% worse.
2. **Hybrid solvers can be made robust to noise architecturally.** A norm-matched latent residual makes yield nearly
   invariant to finite-shot and calibrated device noise. The 42-two-qubit-gate node circuit
   ran on IBM's ibm_fez (Heron r2) with no loss of yield, which we re-derive exactly from IBM's raw counts.
3. **Noise-aware training is not what makes the solver robust.** On clustered CVRP50/100, where an exploratory scan
   predicted noise sensitivity, every arm degrades by less than 0.12% under the device model, including the one trained
   without noise. Diffusion training gives no pre-registered benefit over shot-noise or no noise training (test 23).
   On CVRP100 it costs yield: it is 0.65% worse than no noise training.
4. **Model uncertainty does not route test-time compute.** Neither MVE nor POMO-spread uncertainty identifies the
   instances that benefit from extra augmentation passes; uniform allocation dominates.

We release the code, pre-registrations, datasets with HGS references, shipped models, and IBM hardware scripts.

## 1. Introduction
* Quantum ML for routing: Q-GAT (Le et al., 2025) reports more than 50% fewer parameters and about 5% lower cost than a
  classical GAT. Related designs: arXiv 2609.00489 (feed-forward replacement, no advantage) and 2602.05920.
* Missing in that literature: interface-matched classical controls, entanglement ablations, noise and hardware
  evaluation, and pre-registration. QML benchmarking (Bowles et al., 2024) finds that fair classical baselines often
  match quantum models.
* Contributions:
  1. A graph-structured quantum layer for routing (qubit = node; CVRP Ising couplings; a hardware-line variant) with an
     exact product ablation and a classical twin.
  2. M9, a hybrid architecture that places the quantum output where routing decisions are made (decoder edge prior),
     with MVE-RL and diffusion noise-aware training.
  3. 25 pre-registered tests, including several promising effects that did not replicate, reported as such.
  4. Real-hardware deployment on ibm_fez, and a validated device-noise model fitted from raw counts.

## 2. Architecture
**Graph quantum layer** (`quantum/graph_circuit.py`). For node i, a (k+1)-qubit circuit holds i and its k = 7 nearest
neighbours. Each of 3 layers:
1. re-uploads each node's two latent angles with trainable scales;
2. applies a trainable single-qubit rotation per qubit;
3. evolves under H = Σ_(a,b)∈E [γ_d e^(−d_ab/τ) + γ_q q_a q_b] Z_a Z_b, where E is a hardware line (centre qubit in the
   middle). That is 42 two-qubit gates per node circuit, with no SWAPs.

Readout: ⟨Z⟩ and ⟨X⟩ on every qubit, plus the centre-neighbour ⟨ZZ⟩ and ⟨XX⟩.

**M9** (`configs/M9.yaml`): a POMO attention encoder (6 layers) and decoder. The latent block after layer 3 compresses
each node to 2 MVE-posterior angles, runs the graph layer, and adds a **norm-matched non-collapsing residual**
r = α‖x‖·dec(o)/‖dec(o)‖, α ∈ [0.2, 1]. The centre-neighbour correlators form an **edge prior** on the decoder's
next-node scores, gated by their readout variance (1 − c²). Training: RL with the MVE advantage and difficulty critic,
symmetry augmentation, and **diffusion noise-aware training** o → √(1−β)·o + √β·ε (β log-uniform in [10⁻⁴, 0.35]).
That noise process is the damping-plus-Gaussian structure we measured on ibm_fez.

## 3. Protocol
CVRP20 (500 test instances), clustered CVRP50 (200) and CVRP100 (100), with PyVRP HGS references. Seeds 3-5 per arm.
Statistics: paired Wilcoxon tests on per-instance relative costs averaged over seeds, Holm-corrected within each
family, with a seed-consistency requirement. Every test's pre-registration was written before training
(`docs/results/*/PREREGISTRATION.md`).

## 4. Results
### 4.1 Quantum vs classical yield (tests 1-3, 8, 9, 13, 22)
| Test | Quantum design | Best control | Quantum − classical (greedy) |
|---|---|---|---|
| 1-2 | per-node 6/8-qubit circuits | matched MLP | −0.09% / −0.19% |
| 3 | graph circuit, encoder residual | matched MLP | −0.31% (p ≤ 6e-4) |
| 8 | graph circuit, hard bottleneck | matched MLP | −1.8% (0/5 seeds) |
| 9 | noise-aware graph circuits | noise-injected MLPs | −0.3 to −0.5% |
| 13 | graph circuit, CVRP50 / TSP20 | matched MLP | −0.62% / −0.14% |
| **22** | **M9 (decoder edge prior)** | **M9 classical twin** | **−0.50% (p < 1e-11, 0/5 seeds)** |

M9 is also 0.47% worse than a classical POMO trained with the same recipe. The entangled circuit was significantly
worse than its exact product-state ablation in tests 3 and 8. Diagnosis (test 8): quantum blocks carry *more*
information about the node state (ridge R² 0.43-0.50 against 0.12-0.38) and show no barren plateau, but train less
stably (2× validation volatility, 3× seed spread).

**A reproducibility note.** The first run of test 22 omitted the 30× learning rate on circuit angles used in all
earlier tests, so the circuit did not train. This is documented as protocol correction 22b. The corrected circuit
trains (angle spread 0.10 → 0.33-0.49) and improves M9 from 5.75% to 5.61%, but does not change the conclusion.

### 4.2 Noise robustness and hardware (tests 4-7c, 15, 22)
* Noise-aware training reduced shot-noise degradation of entangled circuits, replicated on two seed sets and on TSP20,
  with about 4× shot efficiency (tests 4, 6, 13). It was not reliable for product-state circuits (tests 6c, 10, 12).
* On the calibrated IBM Brisbane and Torino noise models, the 42-gate line circuit keeps its noiseless yield (300 fresh
  instances; test 7c).
* **Real hardware (test 15, ibm_fez, 29 Oct 2026; jobs dbhg95sdgr2s73ctfsug, dbhgc1gte5oc738k57k0,
  dbhgg59q260s73bv8q40):**
  - hardware gap 6.35% vs 6.47% noiseless, non-inferior within 0.5% (p = 1.4e-4);
  - the calibrated simulation predicted 6.29%;
  - 92-94% of the ideal circuit signal was retained (correlation 0.99 with ideal expectations);
  - a fitted device model has damping 0.82-0.95 per observable group and 3.9× excess variance.
* M9 (test 22): degradation under the ibm_fez-fitted device model is −0.001%, and at 16 shots +0.06%.
  [T25: M9 on ibm_fez.]

### 4.3 Where noise matters (exploratory scan; test 23)
An exploratory scan found that noise sensitivity grows with graph size and clustering: 16-shot degradation went from
+0.5% at N = 20 to +2.7% at N = 200 on clustered instances. Test 23 trained M9 with diffusion noise (M9), Gaussian
shot noise (M9s) or no noise (M9n) on clustered CVRP50. It evaluated them on clustered CVRP50 (200 instances) and
CVRP100 (100 instances), with 3 seeds per arm.

| arm | CVRP50c clean / device gap | CVRP100c clean / device gap | 16-shot degr. 50c / 100c | device degr. 50c / 100c |
|---|---|---|---|---|
| M9 (diffusion) | 14.29 / 14.26 | 21.56 / 21.51 | +0.11 / +0.52 | −0.02 / −0.03 |
| M9s (shots) | 14.10 / 14.09 | 20.77 / 20.61 | +0.24 / +0.52 | −0.00 / −0.11 |
| M9n (none) | 14.21 / 14.28 | 20.95 / 20.95 | +0.38 / +0.61 | +0.07 / +0.08 |

* **H23a/b (less device-model degradation than M9n / M9s): not met.** The differences are 0.1% or less (Holm p ≥ 0.48).
* **H23c (better yield under the device model than M9n): not met.** On CVRP100, M9 is 0.65% *worse* (p = 0.041,
  1/3 seeds).
* The only signal is exploratory: diffusion training reduced 16-shot degradation on CVRP50 relative to M9n by 0.27%
  (p = 0.001, 3/3 seeds). It did not do so on CVRP100.
* Interpretation: the norm-matched residual already bounds the noise channel's effect on routing, even without noise
  training. The ibm_fez device model is mild at 1024 shots. Training-time noise is therefore unnecessary for the
  robustness we measured at N = 50-100, and can cost clean yield. The larger 16-shot degradation predicted for
  N = 200 remains untested under the pre-registered protocol.

### 4.4 Noise-encoding refinements saturate at small scale (tests 16-19)
* At CVRP20, node-level adaptive shot allocation was no better than uniform. Even an oracle allocation was not, and
  neither were low-shot training curricula.
* Training with the QPU-fitted noise was free (no noiseless cost) but not significantly better (+0.21%, p = 0.13).
* The MVE heads ranked which nodes the real QPU perturbs (Spearman up to 0.85, exploratory). Per-layer calibration
  from hardware data transferred across models.

### 4.5 Uncertainty-routed test-time compute (test 24)
At an average of 2-4 of the 8 augmentation passes, uniform allocation beats every uncertainty-guided two-level
allocation: by 0.9-1.3 pp for POMO-spread and 0.8-1.1 pp for MVE. POMO spread is even worse than random. Augmentation
gains are diminishing and broadly spread, so concentrating passes does not pay, and neither uncertainty signal
predicts which instances benefit.

### 4.6 Against the reference system (test 11)
Under an identical budget, our best design beat a Q-GAT reproduction by 3.0% / 1.5% (greedy / ×8; 5/5 seeds), with
30% fewer parameters and far less shot-noise degradation. Most of the gain comes from POMO training: Q-GAT's
architecture trained the same way closes most of the gap.

## 5. Discussion
* **Why quantum layers do not help here.** The classical POMO encoder already captures the neighbourhood structure the
  circuit encodes. Where the circuit is optional, the network ignores it. Where it is forced, its trigonometric
  features train less stably than an MLP's. Entanglement adds correlations that local readout exposes only partially.
* **What quantum layers do offer.** An explicit, physically modelled noise channel that can be trained against, and
  circuits shallow enough to run on today's hardware without yield loss. Robustness is an architectural property, not
  a quantum advantage. Test 23 sharpens this: the residual design, not noise-aware training, carries the robustness at
  N = 50-100.
* **Recommendations for the field:**
  - use interface-matched and noise-injected classical twins;
  - ablate entanglement exactly;
  - check reliance with knockouts;
  - evaluate under calibrated device noise and on hardware with raw counts;
  - pre-register, and report the failures (we had four non-replications and one protocol bug).

## 6. Limitations
* Most tests use CPU-scale budgets (5-7% greedy gaps). Full-budget GPU confirmations are provided as scripts
  (`scripts/run_gpu_m9.py`) and pending.
* Hardware runs are small: 15 model-instance pairs per run.
* Results of tests 1-21 are restated from the project record after a data loss. Their per-seed files are not in this
  repository, except the recovered hardware and test-17 files.

## 7. Reproducibility
```
python -m pytest -q                          # unit tests, incl. exact simulator and hardware-mapping checks
python scripts/run_test22.py train && python scripts/run_test22.py analyze
python scripts/run_test23.py train && python scripts/run_test23.py analyze
python scripts/run_test24.py
python scripts/run_gpu_m9.py                 # full-budget tier on a local NVIDIA GPU
python scripts/run_ibm_m9.py --backend ibm_fez   # real hardware (IBM Quantum account)
```
