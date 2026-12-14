"""Pilot B: offloading a block to a noisy analog co-processor. Does a norm-matched residual keep accuracy under
hardware noise *while the block is still used* (knockout hurts)? Compared with noise-aware training (NAT)."""
import json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
torch.set_num_threads(1)
D = load_digits(); X = torch.tensor(D.data / 16., dtype=torch.float32); Y = torch.tensor(D.target)

class NoisyLinear(nn.Linear):
    def forward(self, x, sw=0., so=0.):
        w = self.weight * (1 + sw * torch.randn_like(self.weight)) if sw else self.weight
        y = F.linear(x, w, self.bias)
        return y + so * y.detach().std() * torch.randn_like(y) if so else y

class Net(nn.Module):
    def __init__(self, mode, width=16, hidden=256):
        super().__init__(); self.mode = mode
        self.front = nn.Linear(64, width)                         # small digital part
        self.b1, self.b2 = NoisyLinear(width, hidden), NoisyLinear(hidden, width)   # offloaded block (most FLOPs)
        self.head = nn.Linear(width, 10); self.a = nn.Parameter(torch.tensor(0.))
    def forward(self, x, s=0., knock=False):
        h = torch.tanh(self.front(x))
        blk = self.b2(torch.relu(self.b1(h, s, s)), s, s)
        if knock: blk = torch.zeros_like(blk)
        if self.mode == "chain": z = blk
        elif self.mode == "residual": z = h + blk
        else:
            alpha = 0.2 + 0.8 * torch.sigmoid(self.a)
            z = h + alpha * h.norm(dim=-1, keepdim=True) * blk / blk.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return self.head(torch.relu(z))

def run(mode, nat, seed):
    g = torch.Generator().manual_seed(seed); perm = torch.randperm(len(X), generator=g)
    tr, te = perm[:1400], perm[1400:]
    torch.manual_seed(seed); net = Net(mode); opt = torch.optim.Adam(net.parameters(), 3e-3)
    for step in range(1500):
        idx = tr[torch.randint(0, len(tr), (128,))]
        s = float(torch.empty(1).uniform_(0, 0.3)) if nat else 0.
        loss = F.cross_entropy(net(X[idx], s), Y[idx]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); out = {}
    with torch.no_grad():
        for s in [0., 0.05, 0.1, 0.2, 0.3, 0.5]:
            out[s] = float(np.mean([(net(X[te], s).argmax(1) == Y[te]).float().mean() for _ in range(20)]))
        out["knockout"] = float((net(X[te], knock=True).argmax(1) == Y[te]).float().mean())
    return out

def main():
    res = {}
    for mode, nat in [("chain", 0), ("chain", 1), ("residual", 0), ("residual", 1), ("normres", 0), ("normres", 1)]:
        runs = [run(mode, nat, s) for s in range(5)]
        key = f"{mode}{'+NAT' if nat else ''}"
        res[key] = {str(k): (round(float(np.mean([r[k] for r in runs])) * 100, 2), round(float(np.std([r[k] for r in runs])) * 100, 2)) for k in runs[0]}
        print(key, res[key], flush=True)
    json.dump(res, open("reports/pilots/offload.json", "w"), indent=1)


if __name__ == "__main__":
    main()
