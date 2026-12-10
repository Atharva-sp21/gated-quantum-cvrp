"""M9: graph quantum layer, classical twin, edge prior, noise models, optimizer groups, hardware mapping."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from data.instances import generate
from models.backbone import Policy
from models.edge_prior import EdgePrior
from quantum.graph_circuit import (ClassicalGraphBottleneck, GraphCircuit, apply_readout_noise, coupling_pairs,
                                   group_slices, line_order)
from train.config import load_config
from train.losses import reinforce_loss
from train.main import make_optimizer
from train.utils import parameter_counts

ROOT = Path(__file__).resolve().parents[1]


def m9(*overrides, customers=20):
    cfg = load_config(ROOT / "configs/M9.yaml", ["device=cpu", f"customers={customers}", "model.d_model=32",
                                                  "model.heads=4", "model.ffn=64", "model.layers=4", *overrides])
    return cfg


def circuit_inputs(gc, C=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(C, gc.n_qubits, 2, generator=g) * 6 - 3, torch.rand(C, gc.n_pairs, generator=g),
            torch.rand(C, gc.n_pairs, generator=g) * 0.1)


def dense_reference(gc, angles, distances, demands):
    """Kronecker-product simulation (qubit q = bit q, so qubit 0 is the rightmost factor)."""
    n = gc.n_qubits
    I, Z = np.eye(2), np.diag([1., -1.])
    ry = lambda t: np.array([[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]])
    rz = lambda t: np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])

    def op(single, q):
        out = np.array([[1.]])
        for w in reversed(range(n)):
            out = np.kron(out, single if w == q else I)
        return out
    J = gc.couplings(distances, demands).detach().double().numpy() if gc.entangle else None
    rot = gc.angles.detach().double().numpy()
    scale = gc.input_scale.detach().double().numpy()
    states = []
    for c in range(len(angles)):
        psi = np.zeros(2 ** n, complex); psi[0] = 1
        for layer in range(gc.depth):
            for q in range(n):
                a, b = angles[c, q].double().numpy() * scale[layer, q]
                phi, th, om = rot[layer, q]
                psi = op(rz(om) @ ry(th) @ rz(phi) @ rz(b) @ ry(a), q) @ psi
            if gc.entangle:
                for p, (u, v) in enumerate(gc.pairs.tolist()):
                    zz = op(Z, u) @ op(Z, v)
                    psi = (np.cos(J[layer, c, p]) * np.eye(2 ** n) - 1j * np.sin(J[layer, c, p]) * zz) @ psi
        states.append(psi)
    return np.array(states)


def readout_reference(states, n):
    out = []
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    Hn = np.array([[1.]])
    for _ in range(n):
        Hn = np.kron(Hn, H)
    z = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
    obs = np.concatenate([z, z[:, :1] * z[:, 1:]], 1)
    for psi in states:
        out.append(np.concatenate([np.abs(psi) ** 2 @ obs, np.abs(Hn @ psi) ** 2 @ obs]))
    return np.array(out)


def test_line_layout():
    assert line_order(8) == [6, 4, 2, 0, 1, 3, 5, 7]
    pairs = coupling_pairs(8, "line")
    assert len(pairs) == 7 and (2, 0) in pairs and (0, 1) in pairs
    assert group_slices(8)["XX"] == slice(23, 30)


@pytest.mark.parametrize("couplings", ["line", "all"])
def test_matches_dense_kronecker_reference(couplings):
    torch.manual_seed(0)
    gc = GraphCircuit(k=4, depth=2, couplings=couplings, gamma_init=0.7)
    with torch.no_grad():
        gc.input_scale.uniform_(0.5, 1.5)
    a, d, q = circuit_inputs(gc)
    psi = gc.statevector(a, d, q).detach().numpy()
    ref = dense_reference(gc, a, d, q)
    assert np.allclose(psi, ref, atol=2e-5)
    assert np.allclose(gc(a, d, q).detach().numpy(), readout_reference(ref, gc.n_qubits), atol=2e-5)


def test_product_ablation_is_a_product_state():
    gc = GraphCircuit(k=7, depth=3, entangle=False)
    a, d, q = circuit_inputs(gc)
    assert gc.entanglement(a, d, q) < 1e-6
    out = gc(a, d, q)
    zz, z = out[:, 8:15], out[:, :8]
    assert torch.allclose(zz, z[:, :1] * z[:, 1:], atol=1e-5)
    entangled = GraphCircuit(k=7, depth=3, gamma_init=1.0)
    assert entangled.entanglement(*circuit_inputs(entangled)) > 1e-3


def test_gradients_reach_every_circuit_parameter():
    gc = GraphCircuit(k=7, depth=3)
    a, d, q = circuit_inputs(gc)
    a.requires_grad_(True)
    gc(a, d, q).sum().backward()
    for name, p in gc.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    assert a.grad.abs().sum() > 0


def test_noise_models():
    torch.manual_seed(0)
    out = torch.full((2000, 30), 0.6)
    binom = apply_readout_noise(out, 8, shots=16)
    assert binom.unique().numel() <= 17 and abs(binom.mean() - 0.6) < 0.02
    with pytest.raises(ValueError):
        apply_readout_noise(out, 8, shots=16, training=True)
    gauss = apply_readout_noise(out, 8, shots=16, shot_method="gaussian", training=True)
    assert abs(gauss.std() - (0.64 / 16) ** 0.5) < 0.02
    qpu = json.loads((ROOT / "checkpoints/qncobench/qpu_noise_ibm_fez.json").read_text())
    dev = apply_readout_noise(out, 8, shots=1024, qpu=qpu)
    assert abs(dev[:, 23:].mean() - 0.6 * qpu["damping"]["XX"]) < 0.01
    diff = apply_readout_noise(out, 8, diffusion=0.19)
    assert abs(diff.mean() - 0.6 * 0.9) < 0.02 and abs(diff.std() - 0.19 ** 0.5) < 0.03


def test_classical_twin_interface():
    gc, twin = GraphCircuit(), ClassicalGraphBottleneck()
    a, d, q = circuit_inputs(gc)
    assert twin(a, d, q).shape == gc(a, d, q).shape == (5, 30)
    with pytest.raises(ValueError):
        twin(a, d, q, shots=16)
    assert parameter_counts(twin)["quantum"] == 0


@pytest.mark.parametrize("overrides", [[], ["model.backend=classical_bottleneck"], ["model.noise_model=shots"],
                                       ["model.noise_model=none", "model.graph_entangle=false"],
                                       ["model.decoder_edge_prior=false"]])
def test_policy_trains_every_variant(overrides):
    torch.manual_seed(0)
    cfg = m9(*overrides, "model.noise_prob=1.0")
    model = Policy(cfg["model"])
    result = model(generate(2, 20))
    loss, _ = reinforce_loss(result, cfg, epoch=6, progress=1.)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.latent.compress.weight.grad.abs().sum() > 0
    if cfg["model"]["decoder_edge_prior"]:
        assert model.edge_prior.value.weight.grad.abs().sum() > 0
    model.eval()
    inst = generate(3, 20)
    for noise in [None, dict(knockout=True), dict(prior_off=True)]:
        assert model(inst, mode="greedy", noise=noise)["cost"].shape == (3, 20)
    if cfg["model"]["backend"] == "quantum":
        qpu = json.loads((ROOT / "checkpoints/qncobench/qpu_noise_ibm_fez.json").read_text())
        assert model(inst, mode="greedy", noise=dict(shots=1024, qpu=qpu))["cost"].isfinite().all()


def test_normalized_residual_is_norm_matched():
    cfg = m9("model.skip_dropout=0")
    model = Policy(cfg["model"]).eval()
    _, _, aux = model.encode(generate(2, 20))
    alpha = float(aux["alpha"].detach())
    assert 0.2 <= alpha <= 1.0 and abs(float(aux["contribution"]) - alpha) < 1e-4


def test_edge_prior_is_symmetric_and_gated():
    ep = EdgePrior()
    edge_q = torch.rand(2, 10, 7, 2) * 2 - 1
    nbr = torch.stack([torch.randperm(10)[:7] for _ in range(20)]).reshape(2, 10, 7)
    prior, gate = ep(edge_q, nbr, 10)
    assert torch.allclose(prior, prior.transpose(1, 2)) and 0 < gate < 1
    assert ep.gate.weight.item() == -1.


def test_quantum_lr_multiplier_groups():
    cfg = m9()
    modules = torch.nn.ModuleDict({"policy": Policy(cfg["model"])})
    opt = make_optimizer(modules, cfg["training"])
    assert len(opt.param_groups) == 2 and opt.param_groups[1]["lr"] == pytest.approx(30 * cfg["training"]["lr"])
    assert sum(p.numel() for p in opt.param_groups[1]["params"]) == 72
    cfg["training"]["quantum_lr_scope"] = "circuit"
    opt = make_optimizer(modules, cfg["training"])
    assert sum(p.numel() for p in opt.param_groups[1]["params"]) == 127
    cfg["training"]["quantum_lr_mult"] = 1.
    assert len(make_optimizer(modules, cfg["training"]).param_groups) == 1


def test_hardware_circuit_matches_simulator_exactly():
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import Statevector
    from eval.hardware import logical_circuits, parameter_values
    torch.manual_seed(1)
    gc = GraphCircuit(k=7, depth=3, gamma_init=0.8)
    a, d, q = circuit_inputs(gc, C=3)
    circuits, params, layout = logical_circuits(gc)
    assert sorted(layout) == list(range(8)) and layout[0] == 3          # centre in the middle of the line
    cols = parameter_values(gc, params, a, d, q)
    psi = gc.statevector(a, d, q).detach().numpy()
    qc = circuits[0].remove_final_measurements(inplace=False)
    for c in range(3):
        bound = qc.assign_parameters({p: float(cols[p][c]) for p in qc.parameters})
        sv = Statevector(bound).data
        overlap = abs(np.vdot(sv, psi[c]))
        assert overlap == pytest.approx(1, abs=1e-5)
