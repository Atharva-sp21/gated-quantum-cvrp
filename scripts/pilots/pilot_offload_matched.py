"""Pilot B2: is the norm-matched residual + NAT advantage real at matched reliance on the noisy block?
Fixed alpha for normres, fixed block scale for the plain residual; knockout accuracy measures reliance."""
import json, sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "scripts/pilots")
import pilot_offload as P

def run(mode, scale, seed):
    g = torch.Generator().manual_seed(seed); perm = torch.randperm(len(P.X), generator=g); tr, te = perm[:1400], perm[1400:]
    torch.manual_seed(seed); net = P.Net("normres" if mode == "normres" else "residual")
    if mode == "normres":
        net.a.data.fill_(0.); net.a.requires_grad_(False)
        fwd = net.forward
        def f(x, s=0., knock=False):
            h = torch.tanh(net.front(x)); blk = net.b2(torch.relu(net.b1(h, s, s)), s, s)
            if knock: blk = torch.zeros_like(blk)
            z = h + scale * h.norm(dim=-1, keepdim=True) * blk / blk.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            return net.head(torch.relu(z))
    else:
        def f(x, s=0., knock=False):
            h = torch.tanh(net.front(x)); blk = net.b2(torch.relu(net.b1(h, s, s)), s, s)
            if knock: blk = torch.zeros_like(blk)
            return net.head(torch.relu(scale * h + blk))      # scale<1 shrinks the clean skip -> more reliance on block
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], 3e-3)
    for step in range(1500):
        idx = tr[torch.randint(0, len(tr), (128,))]
        s = float(torch.empty(1).uniform_(0, 0.3))
        loss = F.cross_entropy(f(P.X[idx], s), P.Y[idx]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = lambda s: float(np.mean([(f(P.X[te], s).argmax(1) == P.Y[te]).float().mean() for _ in range(20)])) * 100
        return dict(clean=acc(0.), s03=acc(0.3), s05=acc(0.5), knock=float((f(P.X[te], knock=True).argmax(1) == P.Y[te]).float().mean()) * 100)

torch.set_num_threads(1); res = {}
for mode, scales in [("normres", [0.5, 1, 2, 4, 8]), ("residual", [1, 0.5, 0.25, 0.1, 0.0])]:
    for sc in scales:
        runs = [run(mode, sc, s) for s in range(5)]
        res[f"{mode}+NAT scale={sc}"] = {k: round(float(np.mean([r[k] for r in runs])), 2) for k in runs[0]}
        print(f"{mode}+NAT scale={sc}", res[f"{mode}+NAT scale={sc}"], flush=True)
json.dump(res, open("reports/pilots/offload_matched.json", "w"), indent=1)
