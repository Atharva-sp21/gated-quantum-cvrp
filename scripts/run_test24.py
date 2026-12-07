"""Test 24 (docs/results/m9_test24/PREREGISTRATION.md): uncertainty-routed test-time compute.

Does model uncertainty identify the instances that benefit from extra augmentation passes? For each trained model
(test 22's M9 and M0+), greedy POMO is run once per symmetry on the CVRP20 test set; every allocation policy at an
average budget of B in {2, 3, 4} of the 8 passes is then scored exactly (eval/test_time_compute.py).

  python scripts/run_test24.py [--arms M9,M0+] [--seeds 0-4]
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUNS = ROOT / "reports/test22/runs"
OUT = ROOT / "docs/results/m9_test24"
DATA = ROOT / "datasets/bench"
BUDGETS = [2, 3, 4]
SIGNALS = ["POMO spread", "MVE"]


def seeds(spec):
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b) + 1)) if b else [int(s) for s in spec.split(",")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", default="M9,M0+")
    p.add_argument("--seeds", default="0-4")
    a = p.parse_args()
    import torch
    from scipy.stats import wilcoxon
    from data.instances import load_instances
    from eval.evaluate import load_checkpoint, load_reference
    from eval.statistics import holm_correction
    from eval.test_time_compute import pass_costs, policy_costs
    torch.manual_seed(0)
    test = load_instances(DATA / "cvrp20_test.npz")
    ref = load_reference(DATA / "cvrp20_test_ref.npz", test)
    cache = OUT / "passes.json"
    P = json.loads(cache.read_text()) if cache.exists() else {}
    arms, S = a.arms.split(","), seeds(a.seeds)
    for arm in arms:
        for s in S:
            key = f"{arm}|{s}"
            if key in P:
                continue
            model = load_checkpoint(glob.glob(str(RUNS / arm / f"seed{s}" / "*" / "best.pt"))[0])[0]
            P[key] = {k: v.tolist() for k, v in pass_costs(model, test).items()}
            cache.write_text(json.dumps(P))
            print("passes", key, flush=True)
    lines = ["# Test 24 results (analysis exactly as pre-registered)", "",
             f"CVRP20 test (500 instances), seeds {S}. Mean gap to HGS (%) of each allocation policy at an average of B of the "
             "8 augmentation passes; policies other than uniform give 8 passes to the top (B-1)/7 of instances by score and 1 "
             "to the rest. Oracle = true benefit of 8 passes (upper bound).", ""]
    rows = []
    for arm in arms:
        lines += [f"## {arm}", "", "| policy | " + " | ".join(f"B = {b}" for b in BUDGETS) + " |", "|---|" + "---|" * len(BUDGETS)]
        per = {b: [policy_costs({k: np.array(v) for k, v in P[f"{arm}|{s}"].items()}, b, seed=s) for s in S] for b in BUDGETS}
        names = list(per[BUDGETS[0]][0])
        for name in names:
            cells = [f"{np.mean([100 * (r[name] / ref - 1).mean() for r in per[b]]):.3f}" for b in BUDGETS]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
        for signal in SIGNALS:
            for b in BUDGETS:
                rel = np.mean([100 * (r["uniform"] - r[signal]) / r["uniform"] for r in per[b]], 0)
                better = sum(r[signal].mean() < r["uniform"].mean() for r in per[b])
                rows.append((arm, signal, b, rel.mean(), wilcoxon(rel).pvalue if np.any(rel != 0) else 1., better))
    p_holm = holm_correction(np.array([r[4] for r in rows]))
    lines += ["## Uncertainty-guided vs uniform allocation (positive = guided better)", "",
              "| model | signal | B | mean rel. improvement % | p (Holm) | seeds guided better |", "|---|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:+.3f} | {pp:.3g} | {r[5]}/{len(S)} |" for r, pp in zip(rows, p_holm)]
    for tag, signal in [("H24a", "POMO spread"), ("H24b", "MVE")]:
        met = any(r[1] == signal and r[0] == "M9" and pp < 0.05 and r[3] > 0 and r[5] >= 4 for r, pp in zip(rows, p_holm))
        lines.append(f"\n**{tag} ({signal}-guided allocation beats uniform for M9 at some budget): {'MET' if met else 'NOT MET'}.**")
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
