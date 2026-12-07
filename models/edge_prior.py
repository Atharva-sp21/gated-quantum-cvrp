from __future__ import annotations

import torch
from torch import nn


class EdgePrior(nn.Module):
    """Uncertainty-gated decoder edge prior from the graph layer's centre-neighbour correlators.

    For node i and neighbour j, c = (<Z_i Z_j>, <X_i X_j>). The prior value is a learned linear map of c, gated by the
    readout variance 1 - c^2 (a correlator near +-1 is a confident readout; near 0 it is shot-noise dominated). The
    gate's weight starts at -1, so noisier correlators start with smaller influence. The prior is symmetrised and added
    to the decoder's next-node scores for the current node.
    """

    def __init__(self, scale_init=1.0):
        super().__init__()
        self.value = nn.Linear(2, 1)
        self.gate = nn.Linear(1, 1)
        with torch.no_grad():
            self.gate.weight.fill_(-1.)
            self.gate.bias.fill_(1.)
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))

    def forward(self, edge_q, nbr_idx, n):
        """edge_q (B, N, k, 2), nbr_idx (B, N, k) -> prior (B, N, n) symmetric, mean gate."""
        variance = (1 - edge_q.square()).mean(-1, keepdim=True)
        gate = torch.sigmoid(self.gate(variance))
        value = (self.scale * gate * self.value(edge_q)).squeeze(-1)
        prior = torch.zeros(*nbr_idx.shape[:2], n, device=edge_q.device, dtype=value.dtype).scatter_add(-1, nbr_idx, value)
        return 0.5 * (prior + prior.transpose(1, 2)), gate.mean()
