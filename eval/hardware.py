"""Run M9's graph-circuit node readouts on IBM Quantum hardware (or a fake backend, for dry runs).

Each node circuit (`quantum.graph_circuit.GraphCircuit`) is rebuilt as two parameterised Qiskit circuits (Z-basis and
X-basis readout), compiled with the preset pass manager onto the backend's lowest-error line of n qubits (the line
couplings then need no SWAPs) and executed with Runtime SamplerV2 in parameter-broadcast jobs. Expectations are formed
from the counts in GraphCircuit's readout layout [Z(n), Z0Zj(k), X(n), X0Xj(k)]; the raw bit arrays are kept.
"""
from __future__ import annotations

import numpy as np
import torch

from quantum.graph_circuit import line_order


def best_line(backend, n):
    """A simple path of n physical qubits with the lowest summed two-qubit error (greedy depth-first search)."""
    target = backend.target
    gate = next(g for g in ("cz", "ecr", "cx") if g in target.operation_names)
    err = {}
    for qargs, props in target[gate].items():
        if props is not None and props.error is not None:
            err[tuple(qargs)] = props.error
            err.setdefault(tuple(qargs[::-1]), props.error)
    adj = {}
    for a, b in err:
        adj.setdefault(a, set()).add(b)
    best, best_cost = None, np.inf

    def extend(path, cost):
        nonlocal best, best_cost
        if cost >= best_cost:
            return
        if len(path) == n:
            best, best_cost = list(path), cost
            return
        for nxt in sorted(adj.get(path[-1], ()), key=lambda q: err[(path[-1], q)]):
            if nxt not in path:
                extend(path + [nxt], cost + err[(path[-1], nxt)])

    for start in adj:
        extend([start], 0.)
    return best, gate


def logical_circuits(gc):
    """The node circuit as (Z-basis, X-basis) parameterised Qiskit circuits, their parameters, and the line layout."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    n, depth, P = gc.n_qubits, gc.depth, gc.n_pairs
    a, b = ParameterVector("a", depth * n), ParameterVector("b", depth * n)
    J = ParameterVector("J", depth * P) if gc.entangle else []
    rot = gc.angles.detach().double().numpy()
    pairs = gc.pairs.tolist()
    circuits = []
    for basis in "ZX":
        qc = QuantumCircuit(n)
        for layer in range(depth):
            for q in range(n):
                qc.ry(a[layer * n + q], q)
                qc.rz(b[layer * n + q], q)
                phi, th, om = rot[layer, q]
                qc.rz(phi, q); qc.ry(th, q); qc.rz(om, q)            # Rot(phi, theta, omega) = RZ(om) RY(th) RZ(phi)
            if gc.entangle:
                for p, (u, v) in enumerate(pairs):
                    qc.rzz(2 * J[layer * P + p], u, v)               # exp(-i J Z_u Z_v)
        if basis == "X":
            qc.h(range(n))
        qc.measure_all()
        circuits.append(qc)
    order = line_order(n) if gc.coupling_graph == "line" else list(range(n))
    return circuits, (a, b, J), [order.index(q) for q in range(n)]


def parameter_values(gc, params, angles, distances, demands):
    a, b, Jp = params
    n, depth, P = gc.n_qubits, gc.depth, gc.n_pairs
    up = angles.reshape(-1, n, 2).double()[:, None] * gc.input_scale.detach().double()[None]
    cols = {}
    for layer in range(depth):
        for q in range(n):
            cols[a[layer * n + q]] = up[:, layer, q, 0].numpy()
            cols[b[layer * n + q]] = up[:, layer, q, 1].numpy()
    if gc.entangle:
        J = gc.couplings(distances.reshape(-1, P).float(), demands.reshape(-1, P).float()).detach().double().numpy()
        for layer in range(depth):
            for p in range(P):
                cols[Jp[layer * P + p]] = J[layer, :, p]
    return cols


def expectations(bits, n):
    """bits: (C, shots) integer outcomes (qiskit: bit q of the integer is qubit q) -> (<Z_q>, <Z0 Zj>) per circuit."""
    spins = (1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)).astype(np.float64)
    s = spins[bits]                                                   # (C, shots, n)
    return s.mean(1), (s[..., :1] * s[..., 1:]).mean(1)


class HardwareReadout:
    """Callable replacing GraphCircuit.forward: runs every node circuit on `backend` with `shots` shots per basis."""

    def __init__(self, gc, backend, shots=1024, chunk=300, seed=0):
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        from qiskit_ibm_runtime import SamplerV2
        self.gc, self.shots, self.chunk = gc, shots, chunk
        n = gc.n_qubits
        self.line, self.gate = best_line(backend, n)
        logical, self.params, layout = logical_circuits(gc)
        pm = generate_preset_pass_manager(optimization_level=3, backend=backend,
                                          initial_layout=[self.line[layout[q]] for q in range(n)], seed_transpiler=seed)
        self.compiled = [pm.run(qc) for qc in logical]
        self.two_qubit_gates = [sum(v for k, v in c.count_ops().items() if k in {"cz", "ecr", "cx", "rzz"}) for c in self.compiled]
        self.depth = [c.depth() for c in self.compiled]
        self.sampler = SamplerV2(mode=backend)
        self.jobs, self.raw = [], []

    @torch.no_grad()
    def __call__(self, angles, distances, demands, **_):
        gc, n = self.gc, self.gc.n_qubits
        shape = angles.shape[:-2]
        cols = parameter_values(gc, self.params, angles, distances, demands)
        C = int(np.prod(shape))
        out = np.zeros((C, gc.n_out))
        for start in range(0, C, self.chunk):
            end = min(C, start + self.chunk)
            pubs = [(c, np.stack([cols[p][start:end] for p in c.parameters], -1), self.shots) for c in self.compiled]
            job = self.sampler.run(pubs)
            self.jobs.append(job.job_id())
            result = job.result()
            arrays = []
            for bi, pub in enumerate(result):
                arr = np.asarray(pub.data.meas.array)                 # (circuits, shots, bytes), big-endian bytes
                arrays.append(arr)
                bits = np.zeros(arr.shape[:2], dtype=np.int64)
                for byte in range(arr.shape[2]):
                    bits = (bits << 8) | arr[..., byte].astype(np.int64)
                single, pair = expectations(bits, n)
                if bi == 0:
                    out[start:end, :n], out[start:end, n:2 * n - 1] = single, pair
                else:
                    out[start:end, 2 * n - 1:3 * n - 1], out[start:end, 3 * n - 1:] = single, pair
            self.raw.append(arrays)
        return torch.tensor(out, dtype=torch.float32).reshape(*shape, gc.n_out)


def get_backend(name, token=None, instance=None):
    """A fake backend by class name (e.g. 'FakeFez', for dry runs) or a real IBM backend."""
    if name.startswith("Fake"):
        import qiskit_ibm_runtime.fake_provider as fp
        return getattr(fp, name)()
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=instance) if token else QiskitRuntimeService()
    return service.backend(name)
