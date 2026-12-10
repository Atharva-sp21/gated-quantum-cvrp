# When Does a Quantum Layer Help a Neural Routing Solver?

**[AUTHORS] · [AFFILIATIONS] · Target: QTML / NeurIPS Datasets & Benchmarks**

Short draft with placeholders in [brackets]. Editable copy: Claude Doc "When Does a Quantum Layer Help a Neural Routing
Solver?" (Paper and Explainer tabs). Long-form record with every test: `paper_draft.md`.

## Abstract

Quantum circuits are increasingly added to neural vehicle-routing solvers, but the gains reported for them are rarely
tested against matched classical blocks or real device noise. We run 25 pre-registered tests of hybrid
quantum–classical POMO solvers for the capacitated vehicle routing problem (CVRP). Our final model, M9, maps each
customer to a qubit, entangles them along the instance's own distances and demands, and feeds the circuit's
correlations to the decoder as an uncertainty-gated edge prior. Every test includes a classical twin with the same
interface and an exact no-entanglement ablation.

1. **No quantum layer beat its classical twin** on cost, in any test, task or placement (M9: −0.5% to −0.75%, 0/5 seeds).
2. **Robustness to noise is architectural.** A norm-matched residual keeps yield within 0.1% under calibrated IBM device
   noise; the circuit ran on ibm_fez with no loss of yield [T25: M9 hardware result].
3. **Noise-aware training adds nothing measurable** at N = 50–100; its effect on yield flips sign between two full runs.
4. **Model uncertainty does not route test-time compute;** uniform allocation wins by about 1 percentage point.

Code, pre-registrations, datasets with HGS references, trained models and IBM scripts are released at [REPO URL].

## 1. Introduction

Neural solvers such as POMO [CITE] reach within a few percent of the HGS heuristic [CITE] on small CVRP instances.
Recent work adds parameterised quantum circuits to these solvers; Q-GAT [CITE Le et al., 2025] reports about 5% lower
cost with half the parameters. Such claims are usually made without a classical block of the same size and interface,
without removing the entanglement, and without device noise.

We ask when, if ever, a quantum layer improves a neural routing solver, and test this under pre-registration.
Contributions:

- A graph-structured quantum layer in which qubits are customers and couplings are the instance's distances and
  demands, validated exactly against Qiskit.
- An evaluation protocol: interface-matched classical twins, exact product-state ablations, reliance knockouts,
  calibrated device noise and real hardware.
- 25 pre-registered tests, with failures and two non-replications reported.
- A benchmark release: datasets, HGS references, trained models and hardware scripts.

## 2. Method

**[FIG 1: M9 architecture — encoder → graph quantum layer → residual → decoder with edge prior]**

**Backbone.** A POMO encoder–decoder trained with REINFORCE, a mean-variance-estimation (MVE) advantage and 8-fold
symmetry augmentation.

**Graph quantum layer.** For each customer i, the circuit has 8 qubits: i and its 7 nearest neighbours. Each of 3
layers re-uploads node features as RY/RZ angles, applies a trainable rotation, then a ZZ coupling on a hardware line
(42 two-qubit gates in total):

$$J_{uv} = \gamma_d\, e^{-d_{uv}/\tau} + \gamma_q\, q_u q_v$$

where d is distance and q is demand. Readout is 30 expectations: Z and X per qubit, and ZZ and XX between the centre
and each neighbour.

**Norm-matched residual.** The circuit output is rescaled to a learned fraction α ∈ [0.2, 1] of the node embedding's
norm and added to it. This bounds how far any noise in the circuit can move the embedding.

**Edge prior.** The ZZ/XX correlators become a prior on the decoder's next-node scores, gated by their certainty (1 − c²).

**Noise model.** During training, outputs are corrupted with shot noise (16–1024 shots) or diffusion noise. At test
time we also use a device model fitted to ibm_fez runs: per-observable damping 0.82–0.95 and 3.9× excess variance.

## 3. Protocol

**Data.** Uniform CVRP20 (500 test instances) and clustered CVRP50/100 (200/100 test instances). The reference is HGS
(PyVRP) at 0.5 s per instance; we report the gap to HGS in %.

**Controls.** Each quantum arm is compared with (a) a classical twin with the same inputs, outputs and residual (M9C),
(b) the same circuit without entanglement, (c) a plain classical POMO trained with the same recipe (M0+). Reliance is
checked by switching the circuit or the prior off at test time.

**Training.** [CPU tier: 40 epochs; GPU tier: [EPOCHS]]; circuit angles at 30× the base learning rate; 3–5 seeds per arm.

**Statistics.** Hypotheses, arms and analyses were registered before training. A hypothesis is met only if the paired
Wilcoxon test is significant after Holm correction *and* the effect has the same sign in every seed.

## 4. Results

### 4.1 Quantum vs classical yield

No quantum design beat its classical twin. Negative = quantum worse (greedy decoding, CVRP20 unless stated).

| Test | Quantum design | Quantum − classical |
| --- | --- | --- |
| 1–2 | Per-node 6/8-qubit circuits | −0.09% / −0.19% |
| 3 | Graph circuit, encoder residual | −0.31% |
| 8 | Graph circuit, forced bottleneck | −1.8% |
| 13 | Graph circuit, CVRP50 / TSP20 | −0.62% / −0.14% |
| 22 | M9 vs M9C (run 1 / rerun) | −0.50% / −0.75%, 0/5 seeds |

M9 is also 0.47–0.62% worse than plain POMO (M0+). Entanglement was significantly worse than its product-state ablation
in tests 3 and 8. [GPU tier: full-budget rows]

### 4.2 Noise and hardware

- On ibm_fez (test 15), the hardware gap was 6.35% vs 6.47% noiseless, non-inferior within 0.5% (p = 1.4e-4); 92–94%
  of the ideal signal survived.
- Under the fitted device model, M9 degrades by −0.03%, and by −0.004% at 16 shots.
- [T25: M9 on ibm_fez — gap, retention, correlation with ideal]

### 4.3 Noise-aware training (test 23)

Noise-aware training gives no measurable benefit. On clustered CVRP50/100, models trained with diffusion noise, shot
noise or no noise all degrade by at most 0.11% under the device model; H23a–c are not met in either of two full runs.
The CVRP100 yield difference between diffusion and no-noise training was −0.65% in run 1 and +1.1% in the rerun, so it
is within seed variance. [TABLE A1: full test 23 numbers, both runs]

### 4.4 Uncertainty-routed test-time compute (test 24)

Giving extra augmentation passes to the instances the model is least sure about is worse than spreading them evenly,
by 0.9–1.4 percentage points at every budget, for M9 and M0+ alike (0/5 seeds). [FIG 2: gap vs budget per allocation
policy]

## 5. Discussion and limitations

The classical encoder already captures the neighbourhood structure the circuit encodes. Where the circuit is optional
the network ignores it; where it is forced, it trains less stably than an MLP. What the quantum layer does offer is an
explicit noise channel and circuits shallow enough to run today without yield loss, but that robustness comes from the
residual design, not from quantum effects.

We recommend that hybrid solvers be compared against interface-matched classical twins, with entanglement ablated
exactly, reliance knocked out, calibrated device noise, raw hardware counts and pre-registration.

**Limitations.** Most tests use CPU-scale budgets (5–7% greedy gaps) [GPU tier pending]. Hardware runs are small (15
model–instance pairs). Results of tests 1–21 are restated from the project record after a data loss; tests 22–24 were
rerun on rebuilt code, and all pre-registered verdicts replicated. Two secondary findings did not: the benefit of the
30× angle learning rate, and the sign of the test 23 CVRP100 effect. N = 200 noise sensitivity is untested.

## 6. Reproducibility

Repository: [REPO URL]. Pre-registrations and per-seed results are in `docs/results/`; trained models in
`checkpoints/qncobench/`.

```
python -m pytest -q                              # unit tests, incl. exact Qiskit check
python scripts/run_test22.py train && python scripts/run_test22.py analyze
python scripts/run_test23.py train && python scripts/run_test23.py analyze
python scripts/run_test24.py
python scripts/run_gpu_m9.py                     # full-budget tier (CUDA)
python scripts/run_ibm_m9.py --backend ibm_fez   # hardware (IBM Quantum account)
```

## References

[CITE: POMO — Kwon et al., 2020] · [CITE: HGS / PyVRP — Vidal 2022; Wouda et al., 2024] · [CITE: Q-GAT — Le et al.,
2025] · [CITE: data re-uploading — Pérez-Salinas et al., 2020] · [CITE: Qiskit] · [CITE: MVE — Nix & Weigend, 1994] ·
[ADD MORE]
