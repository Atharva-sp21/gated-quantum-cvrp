"""Graph-structured quantum layer: one qubit per routing node.

For node i, an (k+1)-qubit circuit holds i (logical qubit 0, the centre) and its k nearest neighbours (qubits 1..k,
nearest first). Each of `depth` layers

1. re-uploads every node's two latent angles (a, b) with trainable scales: RY(s_a a) then RZ(s_b b);
2. applies a trainable single-qubit rotation Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi);
3. evolves under the instance's own Ising Hamiltonian H = sum_(u,v) in E J_uv Z_u Z_v, with
   J_uv = gamma_d exp(-d_uv / tau) + gamma_q q_u q_v (distance and demand coupling), applied exactly as a diagonal
   phase exp(-i J_uv Z_u Z_v) (= Qiskit rzz(2 J_uv)).

E is a hardware line (`line_order`): the centre sits in the middle of the line, so the circuit maps onto a linear
chain of physical qubits with no SWAPs (k pairs, 2 CZ each: 42 two-qubit gates for k = 7, depth = 3).

Readout layout (n = k+1): [<Z_q> (n), <Z_0 Z_j> (k), <X_q> (n), <X_0 X_j> (k)], n_out = 4n - 2.
Qubit q is bit q of the basis-state index (Qiskit convention), so the simulator matches Qiskit's Statevector exactly.
"""
from __future__ import annotations

import math

import torch
from torch import nn

GROUPS = ("Z", "ZZ", "X", "XX")


def line_order(n):
    """Logical qubits in physical line order, centre (0) in the middle: n=8 -> [6, 4, 2, 0, 1, 3, 5, 7]."""
    return list(range(2, n, 2))[::-1] + [0] + list(range(1, n, 2))


def coupling_pairs(n, kind="line"):
    if kind == "line":
        order = line_order(n)
        return [(order[i], order[i + 1]) for i in range(n - 1)]
    if kind == "star":
        return [(0, j) for j in range(1, n)]
    if kind == "all":
        return [(u, v) for u in range(n) for v in range(u + 1, n)]
    raise ValueError(f"unknown coupling graph {kind}")


def group_slices(n):
    k = n - 1
    return dict(Z=slice(0, n), ZZ=slice(n, n + k), X=slice(n + k, 2 * n + k), XX=slice(2 * n + k, 4 * n - 2))


def _ry(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(torch.complex64)


def _rz(t):
    a = torch.exp(-0.5j * t.to(torch.complex64))
    z = torch.zeros_like(a)
    return torch.stack([torch.stack([a, z], -1), torch.stack([z, a.conj()], -1)], -2)


def apply_readout_noise(out, n, shots=None, shot_method="binomial", qpu=None, diffusion=None, training=False):
    """Noise on the readout vector (..., 4n-2).

    qpu: fitted device model {"damping": {Z, ZZ, X, XX}, "excess_variance": v}: each group is damped, then shot noise
         with variance v (1 - c^2) / shots is added (requires shots).
    shots: binomial (exact sampling; evaluation only) or gaussian (differentiable) finite-shot noise.
    diffusion: beta in (0, 1): o -> sqrt(1 - beta) o + sqrt(beta) eps (unclipped; training-time noise model).
    """
    if qpu is not None:
        if shots is None:
            raise ValueError("the device model needs a shot count")
        damp = torch.ones(out.shape[-1], device=out.device, dtype=out.dtype)
        for g, sl in group_slices(n).items():
            damp[sl] = float(qpu["damping"][g])
        out = out * damp
        var = float(qpu["excess_variance"]) * (1 - out.square()).clamp_min(0) / shots
        out = (out + torch.randn_like(out) * var.sqrt()).clamp(-1, 1)
    elif shots is not None:
        if not isinstance(shots, int) or shots < 1:
            raise ValueError("shots must be a positive integer")
        if shot_method == "binomial":
            if training:
                raise ValueError("binomial shots are not differentiable; use shot_method='gaussian' in training")
            out = 2 * torch.binomial(torch.full_like(out, shots), ((out + 1) / 2).clamp(0, 1)) / shots - 1
        elif shot_method == "gaussian":
            out = (out + torch.randn_like(out) * ((1 - out.square()).clamp_min(0) / shots).sqrt()).clamp(-1, 1)
        else:
            raise ValueError("shot_method must be binomial or gaussian")
    if diffusion is not None:
        beta = float(diffusion)
        if not 0 < beta < 1:
            raise ValueError("diffusion beta must be in (0, 1)")
        out = math.sqrt(1 - beta) * out + math.sqrt(beta) * torch.randn_like(out)
    return out


class GraphCircuit(nn.Module):
    def __init__(self, k=7, depth=3, entangle=True, capacity_coupling=True, couplings="line", gamma_init=0.5,
                 tau_init=0.25, chunk_size=4096):
        super().__init__()
        n = k + 1
        if not 2 <= n <= 12 or depth < 1:
            raise ValueError("require 1 <= k <= 11 and depth >= 1")
        self.k, self.n_qubits, self.depth, self.entangle = k, n, depth, entangle
        self.capacity_coupling, self.coupling_graph, self.chunk_size = capacity_coupling, couplings, chunk_size
        self.register_buffer("pairs", torch.tensor(coupling_pairs(n, couplings), dtype=torch.long))
        self.angles = nn.Parameter(torch.randn(depth, n, 3) * 0.1)
        self.input_scale = nn.Parameter(torch.ones(depth, n, 2))
        self.gamma = nn.Parameter(torch.full((depth, 2), float(gamma_init)))
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init)))
        basis = torch.arange(2 ** n)
        z = (1 - 2 * ((basis[:, None] >> torch.arange(n)) & 1)).float()          # (2^n, n), z[s, q] = +-1
        self.register_buffer("z", z)
        self.register_buffer("zz_pairs", z[:, self.pairs[:, 0]] * z[:, self.pairs[:, 1]])  # (2^n, P)
        self.register_buffer("readout", torch.cat([z, z[:, :1] * z[:, 1:]], 1))  # (2^n, 2n-1)

    @property
    def n_pairs(self):
        return len(self.pairs)

    @property
    def n_out(self):
        return 4 * self.n_qubits - 2

    def couplings(self, distances, demands):
        """distances, demands (C, P): pair distance and demand product -> J (depth, C, P)."""
        tau = self.log_tau.exp()
        J = self.gamma[:, :1, None] * torch.exp(-distances / tau)[None]
        if self.capacity_coupling:
            J = J + self.gamma[:, 1:, None] * demands[None]
        return J

    def _apply_1q(self, state, U, q):
        # state (C, 2, ..., 2) with axis 1 = qubit n-1, ..., axis n = qubit 0; U (C, 2, 2)
        ax = self.n_qubits - q
        s = state.movedim(ax, -1)
        s = torch.einsum("c...j,cij->c...i", s, U)
        return s.movedim(-1, ax)

    def statevector(self, angles, distances, demands):
        """angles (C, n, 2), distances / demands (C, P) -> final state (C, 2^n) before basis change."""
        C, n = angles.shape[0], self.n_qubits
        state = torch.zeros(C, 2 ** n, dtype=torch.complex64, device=angles.device)
        state[:, 0] = 1
        state = state.reshape(C, *([2] * n))
        J = self.couplings(distances, demands) if self.entangle else None
        for layer in range(self.depth):
            up = angles * self.input_scale[layer]
            phi, th, om = self.angles[layer].unbind(-1)
            rot = _rz(om) @ _ry(th) @ _rz(phi)                                    # (n, 2, 2)
            U = rot[None] @ _rz(up[..., 1]) @ _ry(up[..., 0])                      # (C, n, 2, 2)
            for q in range(n):
                state = self._apply_1q(state, U[:, q], q)
            if self.entangle:
                phase = torch.exp(-1j * (J[layer] @ self.zz_pairs.T).to(torch.complex64))  # (C, 2^n)
                state = (state.reshape(C, -1) * phase).reshape(state.shape)
        return state.reshape(C, -1)

    def readout_from_state(self, state):
        C, n = state.shape[0], self.n_qubits
        zpart = state.abs().square() @ self.readout
        h = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex64, device=state.device) / math.sqrt(2)
        s = state.reshape(C, *([2] * n))
        for q in range(n):
            s = self._apply_1q(s, h.expand(C, 2, 2), q)
        xpart = s.reshape(C, -1).abs().square() @ self.readout
        return torch.cat([zpart, xpart], -1)

    def forward(self, angles, distances, demands, shots=None, shot_method="binomial", qpu=None, diffusion=None,
                depolarizing=0., **_):
        if depolarizing:
            raise ValueError("use the fitted device model (qpu=...) for device noise")
        shape = angles.shape[:-2]
        with torch.autocast(device_type=angles.device.type, enabled=False):
            a = angles.float().reshape(-1, self.n_qubits, 2)
            d = distances.float().reshape(-1, self.n_pairs)
            q = demands.float().reshape(-1, self.n_pairs)
            out = torch.cat([self.readout_from_state(self.statevector(*t)) for t in
                             zip(a.split(self.chunk_size), d.split(self.chunk_size), q.split(self.chunk_size))], 0)
            out = apply_readout_noise(out.clamp(-1, 1), self.n_qubits, shots, shot_method, qpu, diffusion, self.training)
        return out.reshape(*shape, self.n_out)

    @torch.no_grad()
    def entanglement(self, angles, distances, demands):
        """Mean single-qubit purity deficit 1 - Tr(rho_0^2) of the centre qubit (0 for a product state)."""
        state = self.statevector(angles.reshape(-1, self.n_qubits, 2), distances.reshape(-1, self.n_pairs),
                                 demands.reshape(-1, self.n_pairs))
        C, n = state.shape[0], self.n_qubits
        psi = state.reshape(C, 2 ** (n - 1), 2)                                   # last axis = qubit 0
        rho = psi.transpose(1, 2) @ psi.conj()
        return float((1 - (rho @ rho).diagonal(dim1=-2, dim2=-1).sum(-1).real).mean())


class ClassicalGraphBottleneck(nn.Module):
    """Interface-matched classical twin: same inputs (node angles, pair distances, demand products) and the same
    readout shape in [-1, 1]. Diffusion noise is injected in training exactly as for the circuit; shot or device noise
    is refused."""

    def __init__(self, k=7, out=None, depth=3, width=None, couplings="line"):
        super().__init__()
        n = k + 1
        pairs = len(coupling_pairs(n, couplings))
        self.n_qubits, self.n_pairs, self.n_out = n, pairs, out or 4 * n - 2
        width = width or 32
        self.net = nn.Sequential(nn.Linear(2 * n + 2 * pairs, width), nn.Tanh(), *[m for _ in range(depth - 1) for m in
                                 (nn.Linear(width, width), nn.Tanh())], nn.Linear(width, self.n_out), nn.Tanh())

    def forward(self, angles, distances, demands, shots=None, qpu=None, diffusion=None, depolarizing=0., **_):
        if shots is not None or qpu is not None or depolarizing:
            raise ValueError("quantum noise requested for classical backend")
        shape = angles.shape[:-2]
        x = torch.cat([angles.reshape(*shape, -1), distances, demands], -1)
        out = self.net(x)
        if diffusion is not None:
            out = apply_readout_noise(out, self.n_qubits, diffusion=diffusion, training=self.training)
        return out
