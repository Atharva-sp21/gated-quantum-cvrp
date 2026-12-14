"""Pilot A: can a small classical surrogate, fitted post hoc to a *trained* M9 circuit's input->output map, replace
the circuit with no loss in route quality? (dequantization of the graph quantum layer)"""
import glob, json, sys, time
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, ".")
from data.instances import load_instances, generate
from eval.evaluate import load_checkpoint, load_reference, evaluate_instances

torch.set_num_threads(2)
test = load_instances("datasets/bench/cvrp20_test.npz")
ref = load_reference("datasets/bench/cvrp20_test_ref.npz", test)
results = {}
for seed in [0, 1, 2]:
    model = load_checkpoint(glob.glob(f"reports/test22/runs/M9/seed{seed}/*/best.pt")[0])[0].eval()
    circ = model.latent.circuit
    X, Y = [], []
    orig_forward = circ.forward
    def rec(angles, dist, dem, **kw):
        q = orig_forward(angles, dist, dem, **kw)
        X.append(torch.cat([angles.flatten(-2), dist, dem], -1).reshape(-1, angles[..., 0].shape[-1] * 2 + dist.shape[-1] * 2).detach())
        Y.append(q.reshape(-1, q.shape[-1]).detach())
        return q
    circ.forward = rec
    g = torch.Generator().manual_seed(123 + seed)
    with torch.no_grad():
        for _ in range(20):
            model(generate(100, 20, generator=g), mode="greedy", sample_latent=False)
    circ.forward = orig_forward
    X, Y = torch.cat(X), torch.cat(Y)
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0)); X, Y = X[perm], Y[perm]
    ntr = int(0.9 * len(X)); Xtr, Ytr, Xte, Yte = X[:ntr], Y[:ntr], X[ntr:], Y[ntr:]
    t0 = time.time(); base = evaluate_instances(model, test, reference=ref)["summary"]["mean_gap_percent"]
    t_circ = time.time() - t0
    seed_res = dict(n_samples=len(X), circuit_gap=base, circuit_eval_s=t_circ,
                    circuit_params=sum(p.numel() for p in circ.parameters()))
    for width in [16, 64, 256]:
        torch.manual_seed(0)
        sur = nn.Sequential(nn.Linear(X.shape[1], width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, Y.shape[1]))
        opt = torch.optim.Adam(sur.parameters(), 2e-3)
        for step in range(3000):
            idx = torch.randint(0, ntr, (1024,))
            loss = ((sur(Xtr[idx]) - Ytr[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if step == 2000:
                for gp in opt.param_groups: gp["lr"] = 5e-4
        with torch.no_grad():
            r2 = float(1 - ((sur(Xte) - Yte) ** 2).sum() / ((Yte - Yte.mean(0)) ** 2).sum())
        def sforward(angles, dist, dem, **kw):
            x = torch.cat([angles.flatten(-2), dist, dem], -1)
            return sur(x)
        circ.forward = sforward
        t0 = time.time()
        with torch.no_grad():
            gap = evaluate_instances(model, test, reference=ref)["summary"]["mean_gap_percent"]
        circ.forward = orig_forward
        seed_res[f"surrogate_{width}"] = dict(params=sum(p.numel() for p in sur.parameters()), r2=r2, gap=gap,
                                              delta_gap_pp=gap - base, eval_s=time.time() - t0)
        print(seed, width, seed_res[f"surrogate_{width}"], "circuit", base, flush=True)
    results[seed] = seed_res
json.dump(results, open("reports/pilots/surrogate.json", "w"), indent=1)
print("DONE")
