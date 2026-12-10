from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


class ClassicalBottleneck(nn.Module):
    """Small tanh MLP; count is measured rather than assumed exactly equal."""
    def __init__(self, n, out, depth, width=None):
        super().__init__()
        target = 3*n*depth
        width = width or max(1, round((target-out)/(n+out+1)))
        self.net = nn.Sequential(nn.Linear(n, width), nn.Tanh(), nn.Linear(width, out), nn.Tanh())

    def forward(self, theta, **noise):
        if noise and (noise.get("shots") is not None or noise.get("depolarizing", 0)):
            raise ValueError("quantum noise requested for classical backend")
        return self.net(theta)


CIRCUIT_NOISE = ("shots", "shot_method", "qpu", "diffusion", "depolarizing")


class LatentBlock(nn.Module):
    @property
    def component_name(self):
        if not self.cfg["recon_loss"]:
            return "latent bottleneck"
        return "variational latent autoencoder" if self.cfg["mve_latent"] else "latent autoencoder"

    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        d = cfg["d_model"]
        self.graph = bool(cfg["latent_graph"])
        n = 2 if self.graph else cfg["n_qubits"]                     # latent width: 2 angles per node in graph mode
        self.norm = nn.LayerNorm(d)
        self.compress = nn.Linear(d, n)
        self.posterior = nn.Linear(n, 2*n) if cfg["mve_latent"] else None
        if self.graph:
            from quantum.graph_circuit import ClassicalGraphBottleneck, GraphCircuit
            k = cfg["graph_k"]
            if cfg["backend"] == "classical_bottleneck":
                self.circuit = ClassicalGraphBottleneck(k, None, cfg["depth"], cfg["classical_width"], cfg["graph_couplings"])
            else:
                self.circuit = GraphCircuit(k, cfg["depth"], cfg["graph_entangle"], cfg["graph_capacity_coupling"],
                                            cfg["graph_couplings"], cfg["graph_gamma_init"], chunk_size=cfg["quantum_chunk_size"])
                if cfg["backend"] == "frozen_random_quantum":
                    for p in self.circuit.parameters():
                        p.requires_grad_(False)
            from quantum.graph_circuit import coupling_pairs
            self.register_buffer("pairs", torch.tensor(coupling_pairs(k + 1, cfg["graph_couplings"]), dtype=torch.long))
            out = self.circuit.n_out
        else:
            out = n*(2 if cfg["zz"] else 1)
            if cfg["backend"] == "classical_bottleneck":
                self.circuit = ClassicalBottleneck(n, out, cfg["depth"], cfg["classical_width"])
            else:
                from quantum.simulator import StatevectorCircuit
                self.circuit = StatevectorCircuit(n, cfg["depth"], cfg["zz"],
                                                 frozen=cfg["backend"] == "frozen_random_quantum",
                                                 chunk_size=cfg["quantum_chunk_size"])
        self.decode = nn.Linear(out, d)
        self.normalized = cfg["latent_residual"] == "normalized"
        if cfg["alpha_zero"]:
            self.register_buffer("alpha_raw", torch.tensor(0.))
        elif self.normalized:
            lo, hi = cfg["alpha_min"], cfg["alpha_max"]
            frac = min(max((cfg["alpha_init"] - lo) / (hi - lo), 1e-3), 1 - 1e-3)
            self.alpha_raw = nn.Parameter(torch.tensor(math.log(frac / (1 - frac))))
        else:
            self.alpha_raw = nn.Parameter(torch.tensor(float(cfg["alpha_init"])))
        self.reconstruction = None
        if cfg["recon_loss"]:
            self.reconstruction = nn.Sequential(nn.Linear(n, d), nn.Tanh(), nn.Linear(d, d))

    @property
    def alpha(self):
        if self.cfg["alpha_zero"]:
            return self.alpha_raw
        if self.normalized:
            lo, hi = self.cfg["alpha_min"], self.cfg["alpha_max"]
            return lo + (hi - lo) * torch.sigmoid(self.alpha_raw)
        return self.alpha_raw

    def _neighbourhoods(self, distance, demands):
        """Node i plus its k nearest neighbours (nearest first) -> node index (B, N, k+1), pair distances and pair
        demand products along the coupling graph (B, N, P)."""
        b, n_nodes, _ = distance.shape
        k = self.cfg["graph_k"]
        if n_nodes < k + 1:
            raise ValueError(f"graph layer needs at least {k + 1} nodes")
        d = distance.clone()
        d.diagonal(dim1=-2, dim2=-1).fill_(float("inf"))
        nbr = d.topk(k, largest=False).indices
        self._nbr_idx = nbr
        self_idx = torch.arange(n_nodes, device=distance.device)[None, :, None].expand(b, -1, 1)
        nodes = torch.cat([self_idx, nbr], -1)                                   # (B, N, k+1)
        pu, pv = nodes[..., self.pairs[:, 0]], nodes[..., self.pairs[:, 1]]       # (B, N, P)
        bi = torch.arange(b, device=distance.device)[:, None, None]
        pair_distance = distance[bi, pu, pv]
        pair_demand = demands[bi, pu] * demands[bi, pv]
        return nodes, pair_distance, pair_demand

    def forward(self, x, eps=None, sample=None, noise=None, graph=None):
        noise = dict(noise or {})
        target = self.norm(x)
        latent = self.compress(target)
        aux = {}
        if self.posterior is not None:
            mu, logvar = self.posterior(latent).chunk(2, -1)
            logvar = logvar.clamp(-6, 2)
            sigma = torch.exp(0.5*logvar)
            sampling = self.training or self.cfg["eval_latent_sampling"] if sample is None else sample
            if sampling:
                eps = torch.randn_like(mu) if eps is None else eps
                z = mu + sigma*eps
            else:
                z = mu
            kl_dimensions = 0.5*(mu.square()+logvar.exp()-1-logvar)
            aux.update(mu=mu, logvar=logvar, eps=eps, kl_raw_dimensions=kl_dimensions,
                       kl_dimensions=kl_dimensions.mean((0, 1)), sigma_latent=sigma.mean(),
                       active_dimensions=(kl_dimensions.mean((0, 1)) > 0.01).float().sum())
        else:
            z = latent
        angles = math.pi * torch.tanh(z)
        circuit_noise = {key: noise[key] for key in CIRCUIT_NOISE if noise.get(key) is not None}
        if not circuit_noise.get("depolarizing", 1):
            circuit_noise.pop("depolarizing")
        if self.graph:
            if graph is None:
                raise ValueError("graph mode needs (distance, demands)")
            nodes, pair_distance, pair_demand = self._neighbourhoods(*graph)
            bi = torch.arange(x.shape[0], device=x.device)[:, None, None]
            node_angles = angles[bi, nodes]                                       # (B, N, k+1, 2)
            q = self.circuit(node_angles, pair_distance, pair_demand, **circuit_noise)
            k, n = self.cfg["graph_k"], self.cfg["graph_k"] + 1
            aux["edge_q"] = torch.stack([q[..., n:n + k], q[..., 3 * n - 1:]], -1)  # (B, N, k, 2): <Z0Zj>, <X0Xj>
            aux["nbr_idx"] = nodes[..., 1:]
        else:
            q = self.circuit(angles, **circuit_noise)
        decoded = self.decode(q.to(x.dtype))
        if self.normalized:
            residual = self.alpha * x.norm(dim=-1, keepdim=True) * decoded / decoded.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            residual = self.alpha * decoded
        if noise.get("knockout"):
            residual = torch.zeros_like(residual)
        aux.update(z=z, alpha=self.alpha, contribution=(residual.float().norm(dim=-1) /
                   x.float().norm(dim=-1).clamp_min(1e-8)).mean())
        if self.reconstruction is not None:
            aux["recon"] = F.mse_loss(self.reconstruction(z), target.detach())
        skip = x
        if self.training and self.cfg["skip_dropout"] > 0:
            # Skip dropout: for a random fraction of instances the block passes only the residual, so the network
            # cannot learn to ignore it.
            keep = (torch.rand(x.shape[0], 1, 1, device=x.device) >= self.cfg["skip_dropout"]).to(x.dtype)
            skip = x * keep
        return skip + residual, aux
