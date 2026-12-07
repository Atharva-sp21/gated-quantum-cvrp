"""Uncertainty-routed test-time compute (test 24).

`pass_costs` runs greedy POMO once per symmetry (identity first) and returns the best cost of every pass plus the
uncertainty signals of the identity pass. `allocate` and `policy_cost` then score any budget allocation exactly from
those numbers: an instance given k passes gets the best of its first k.
"""
from __future__ import annotations

import numpy as np
import torch

from data.instances import augment8


@torch.no_grad()
def pass_costs(model, instances, batch_size=100, noise=None):
    """Returns dict(costs (I, 8), spread (I,), mve_sigma (I,), mve_mu (I,))."""
    model.eval()
    device = next(model.parameters()).device
    costs, spread, sigma, mu = [], [], [], []
    for start in range(0, len(instances.coords), batch_size):
        inst = instances.slice(start, start + batch_size).to(device)
        b = len(inst.coords)
        aug = augment8(inst)
        row = []
        for t in range(8):
            out = model(aug.slice(t * b, (t + 1) * b), mode="greedy", sample_latent=False, noise=noise)
            c = out["cost"].double()                                   # (b, starts)
            row.append(c.min(-1).values)
            if t == 0:
                spread.append((c.std(-1) / c.mean(-1)).cpu())
                sigma.append(torch.exp(0.5 * out["aux"]["logvar_c"].double()).cpu())
                mu.append(out["aux"]["mu_c"].double().cpu())
        costs.append(torch.stack(row, -1).cpu())
    return dict(costs=torch.cat(costs).numpy(), spread=torch.cat(spread).numpy(),
                mve_sigma=torch.cat(sigma).numpy(), mve_mu=torch.cat(mu).numpy())


def best_of_first(costs, k):
    """costs (I, 8); k (I,) passes per instance -> (I,) best cost of the first k passes."""
    cum = np.minimum.accumulate(costs, axis=1)
    return cum[np.arange(len(costs)), np.asarray(k) - 1]


def allocate(score, budget):
    """Two-level allocation at average `budget` passes: the top fraction f = (budget - 1) / 7 by score gets 8 passes,
    the rest 1 (ties broken by index)."""
    n = len(score)
    k = np.ones(n, dtype=int)
    k[np.argsort(-np.asarray(score), kind="stable")[:int(round((budget - 1) / 7 * n))]] = 8
    return k


def policy_costs(d, budget, seed=0):
    """Per-instance costs of every policy at average `budget` passes."""
    costs, I = d["costs"], len(d["costs"])
    rng = np.random.default_rng(seed)
    gain = costs[:, 0] - costs.min(1)                                  # oracle: true benefit of 8 passes
    scores = {"POMO spread": d["spread"], "MVE": d["mve_sigma"], "MVE gap": d["mve_mu"] - costs[:, 0], "oracle": gain}
    out = {"uniform": best_of_first(costs, np.full(I, int(round(budget)))),
           "random": best_of_first(costs, allocate(rng.random(I), budget))}
    for name, s in scores.items():
        out[name] = best_of_first(costs, allocate(s, budget))
    return out
