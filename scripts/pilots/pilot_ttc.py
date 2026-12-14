"""Pilot C: is there headroom for adaptive test-time compute in neural CVRP?

Per instance we record the best cost after k = 1..K compute units (unit = one POMO pass on one symmetry; the first 8
units are greedy passes over the 8 symmetries, later units are sampled passes). Then compare at average budget B:
uniform (k = B for all), oracle (per-instance optimal allocation via Lagrangian on the true cost curves = upper bound),
and a realisable probe policy (2 units for all, the rest allocated by the improvement seen between unit 1 and unit 2).
"""
import glob, json, sys
import numpy as np, torch
sys.path.insert(0, ".")
from data.instances import load_instances, augment8
from eval.evaluate import load_checkpoint, load_reference

torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
arm = sys.argv[1] if len(sys.argv) > 1 else "M0+"
K_ROUNDS = 8                                     # 8 symmetries x 8 rounds (1 greedy + 7 sampled) = 64 units
test = load_instances("datasets/bench/cvrp20_test.npz")
ref = np.asarray(load_reference("datasets/bench/cvrp20_test_ref.npz", test), dtype=float)
model = load_checkpoint(glob.glob(f"reports/test22/runs/{arm}/seed0/*/best.pt")[0])[0].eval()
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
torch.manual_seed(SEED)
units = []
with torch.no_grad():
    for r in range(K_ROUNDS):
        rows = []
        for start in range(0, len(test.coords), 100):
            inst = test.slice(start, start + 100); b = len(inst.coords); aug = augment8(inst)
            per_t = []
            for t in range(8):
                out = model(aug.slice(t*b, (t+1)*b), mode="greedy" if r == 0 else "sampling", sample_latent=False)
                per_t.append(out["cost"].double().min(-1).values)
            rows.append(torch.stack(per_t, -1))
        units.append(torch.cat(rows).numpy())                         # (I, 8)
        print("round", r, flush=True)
C = np.concatenate(units, 1)                                          # (I, 64)
np.save(f"reports/pilots/ttc_units_{arm}_s{SEED}.npy", C)
curve = np.minimum.accumulate(C, 1)
gap = lambda c: float(np.mean(c / ref - 1) * 100)

def lagrange(curves, budget):
    I, K = curves.shape; ks = np.arange(1, K + 1)
    lo, hi = 0.0, 10.0
    for _ in range(60):
        lam = (lo + hi) / 2
        k = (curves + lam * ks).argmin(1) + 1
        lo, hi = (lam, hi) if k.mean() > budget else (lo, lam)
    k = (curves + hi * ks).argmin(1) + 1
    return curves[np.arange(I), k - 1], k.mean()

res = {}
for B in [2, 4, 8, 16, 32]:
    uni = gap(curve[:, B - 1])
    orc_c, orc_b = lagrange(curve, B)
    # probe: everyone gets 2 units; remaining (B-2)*I units go to instances ranked by improvement unit1->unit2,
    # in blocks so that chosen instances get K units (two-level), others stay at 2
    imp = curve[:, 0] - curve[:, 1]
    I = len(curve); extra = (B - 2) * I; per = 64 - 2
    n_top = min(I, int(extra // per)); k = np.full(I, 2); order = np.argsort(-imp, kind="stable")
    k[order[:n_top]] = 64; rest = extra - n_top * per
    if n_top < I: k[order[n_top]] += int(rest)
    probe = gap(curve[np.arange(I), k - 1])
    # probe-graded: allocate the remaining budget proportionally on the concave hull of the *observed* first 2 units
    res[B] = dict(uniform=uni, oracle=gap(orc_c), oracle_budget=orc_b, probe_two_level=probe,
                  headroom_pp=uni - gap(orc_c))
    print(B, res[B], flush=True)
json.dump(dict(arm=arm, results=res, full_curve_gap=[gap(curve[:, k]) for k in range(64)]),
          open(f"reports/pilots/ttc_{arm}_s{SEED}.json", "w"), indent=1)
