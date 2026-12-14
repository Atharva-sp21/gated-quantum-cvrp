"""Pilot C2: can a cheap learned predictor (features from the first greedy pass) capture the ~2x allocation headroom?
Train on generated CVRP20 instances, evaluate on the 500 test instances (units: 8 greedy symmetries + 8 sampled)."""
import glob, json, sys
import numpy as np, torch
sys.path.insert(0, ".")
from data.instances import load_instances, augment8, generate
from eval.evaluate import load_checkpoint, load_reference
from sklearn.ensemble import HistGradientBoostingRegressor
torch.set_num_threads(4)
model = load_checkpoint(glob.glob("reports/test22/runs/M0+/seed0/*/best.pt")[0])[0].eval()

@torch.no_grad()
def curves_and_features(inst_all, seed):
    torch.manual_seed(seed); C, F = [], []
    for start in range(0, len(inst_all.coords), 100):
        inst = inst_all.slice(start, start + 100); b = len(inst.coords); aug = augment8(inst); units = []
        for r in range(2):
            for t in range(8):
                out = model(aug.slice(t*b, (t+1)*b), mode="greedy" if r == 0 else "sampling", sample_latent=False)
                c = out["cost"].double()
                units.append(c.min(-1).values)
                if r == 0 and t == 0:
                    q = torch.quantile(c, torch.tensor([0., .1, .5, .9], dtype=c.dtype), dim=-1).T
                    a = out["aux"]
                    feat = torch.cat([q / q[:, :1], (c.std(-1) / c.mean(-1))[:, None], c.min(-1).values[:, None],
                                      a["mu_c"].double()[:, None] if "mu_c" in a else torch.zeros(b, 1, dtype=c.dtype),
                                      torch.exp(.5*a["logvar_c"].double())[:, None] if "logvar_c" in a else torch.zeros(b, 1, dtype=c.dtype),
                                      (inst.demands.double().sum(-1) / inst.capacity.double().reshape(-1))[:, None] if hasattr(inst, "capacity") else inst.demands.double().sum(-1)[:, None],
                                      inst.coords.double().std((1, 2))[:, None]], -1)
                    F.append(feat)
        C.append(torch.stack(units, -1))
    C = np.minimum.accumulate(torch.cat(C).numpy(), 1)
    return C, torch.cat(F).numpy()

g = torch.Generator().manual_seed(77)
train = generate(3000, 20, generator=g)
Ctr, Ftr = curves_and_features(train, 1)
test = load_instances("datasets/bench/cvrp20_test.npz"); ref = np.asarray(load_reference("datasets/bench/cvrp20_test_ref.npz", test), float)
Cte, Fte = curves_and_features(test, 2)
K = Ctr.shape[1]; ks = np.arange(1, K + 1)
pred = np.ones_like(Cte)
for k in range(1, K):
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05).fit(Ftr, Ctr[:, k] / Ctr[:, 0])
    pred[:, k] = m.predict(Fte)
pred = np.minimum.accumulate(pred, 1) * Cte[:, :1]
gap = lambda c: float(np.mean(c / ref - 1) * 100)
def alloc(curves, budget):
    lo, hi = 0., 10.
    for _ in range(60):
        lam = (lo + hi) / 2; k = (curves + lam * ks).argmin(1) + 1
        lo, hi = (lam, hi) if k.mean() > budget else (lo, lam)
    return (curves + hi * ks).argmin(1) + 1
I = len(Cte); res = {}
uni = [gap(Cte[:, k]) for k in range(K)]
for B in [2, 3, 4, 6, 8]:
    kl, ko = alloc(pred, B), alloc(Cte, B)
    res[B] = dict(uniform=uni[B-1], learned=gap(Cte[np.arange(I), kl-1]), learned_budget=float(kl.mean()),
                  oracle=gap(Cte[np.arange(I), ko-1]))
    eq = next((k+1 for k in range(K) if uni[k] <= res[B]["learned"]), None); res[B]["learned_equals_uniform_at"] = eq
    print(B, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[B].items()}, flush=True)
json.dump(res, open("reports/pilots/ttc_learned.json", "w"), indent=1)
