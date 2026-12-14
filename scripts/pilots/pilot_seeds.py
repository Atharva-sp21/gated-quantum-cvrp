"""Pilot D: how often does a 3-seed comparison disagree with the 5-seed one? (test 22 + test 23 costs)"""
import json, itertools, numpy as np
out = {}
for test, seeds in [("m9_test22", range(5))]:
    d = json.load(open(f"docs/results/{test}/costs.json"))
    arms = sorted({k.split("|")[0] for k in d})
    for a, b in itertools.combinations(arms, 2):
        for dec in ["greedy", "x8"]:
            diff = [np.mean(np.array(d[f"{a}|{s}"][dec]) / np.array(d[f"{b}|{s}"][dec]) - 1) * 100 for s in seeds]
            full = np.sign(np.mean(diff))
            subs = list(itertools.combinations(range(5), 3))
            flips = np.mean([np.sign(np.mean([diff[i] for i in sub])) != full for sub in subs])
            consistent3 = np.mean([len({np.sign(diff[i]) for i in sub}) == 1 for sub in subs])
            out[f"{a} vs {b} {dec}"] = dict(per_seed=[round(x, 3) for x in diff], mean=round(float(np.mean(diff)), 3),
                                          sd=round(float(np.std(diff, ddof=1)), 3),
                                          sign_flip_3of5=float(flips), seed_consistent_3of5=float(consistent3))
for k, v in out.items(): print(k, v)
json.dump(out, open("reports/pilots/seeds.json", "w"), indent=1)
