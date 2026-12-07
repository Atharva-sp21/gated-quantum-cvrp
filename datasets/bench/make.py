"""Benchmark sets used by tests 22-25, with PyVRP HGS references (0.5 s per instance).

  python datasets/bench/make.py [--workers 4]

cvrp20_val (256) and cvrp20_test (500) are the first instances of datasets/validation_20.npz and datasets/test_20.npz.
cvrp50c_val (64), cvrp50c_test (200) and cvrp100c_test (100) are clustered (3 Gaussian clusters, sd 0.08), generated
with fixed seeds. Each set is written with its fingerprint; each reference cache records the solver and its settings.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data.instances import generate, load_instances, save_instances  # noqa: E402
from data.reference import reference_cache  # noqa: E402

OUT = Path(__file__).resolve().parent
TIME = 0.5
SETS = {"cvrp20_val": ("slice", "validation_20.npz", 256), "cvrp20_test": ("slice", "test_20.npz", 500),
        "cvrp50c_val": ("clustered", 50, 64, 5011), "cvrp50c_test": ("clustered", 50, 200, 5023),
        "cvrp100c_test": ("clustered", 100, 100, 10037)}


def build(name):
    spec = SETS[name]
    path = OUT / f"{name}.npz"
    if not path.exists():
        if spec[0] == "slice":
            src = load_instances(ROOT / "datasets" / spec[1])
            inst = src.slice(0, spec[2])
            save_instances(path, inst, source=spec[1], count=spec[2])
        else:
            g = torch.Generator().manual_seed(spec[3])
            inst = generate(spec[2], spec[1], g, distribution="clustered")
            save_instances(path, inst, seed=spec[3], count=spec[2])
    inst = load_instances(path)
    torch.set_num_threads(1)
    costs = reference_cache(inst, OUT / f"{name}_ref.npz", time_limit=TIME, seed=0)
    return name, float(np.mean(costs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        for name, mean in ex.map(build, SETS):
            print(f"{name}: mean HGS cost {mean:.4f}", flush=True)
