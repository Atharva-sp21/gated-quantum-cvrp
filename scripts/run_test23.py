"""Test 23 (docs/results/m9_test23/PREREGISTRATION.md): noise encoding of M9 on clustered CVRP.

  python scripts/run_test23.py train [--seeds 0-2] [--device cuda]     # resumable
  python scripts/run_test23.py analyze
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUNS = ROOT / "reports/test23/runs"
OUT = ROOT / "docs/results/m9_test23"
DATA = ROOT / "datasets/bench"
COMMON = ["customers=50", "capacity=40", "distribution=clustered", "model.d_model=64", "model.heads=4", "model.ffn=128",
          "training.batch_size=16", "training.steps_per_epoch=30", "training.tensorboard=false", "training.deterministic=false",
          f"validation.dataset={DATA}/cvrp50c_val.npz", f"validation.reference={DATA}/cvrp50c_val_ref.npz"]
ARMS = {"M9": [], "M9s": ["model.noise_model=shots"], "M9n": ["model.noise_model=none"]}
SETS = ["cvrp50c_test", "cvrp100c_test"]


def seeds(spec):
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b) + 1)) if b else [int(s) for s in spec.split(",")]


def train(arm, seed, device, epochs):
    out = RUNS / arm / f"seed{seed}"
    if glob.glob(str(out / "*" / "completion.json")):
        return
    cmd = [sys.executable, "-m", "train.main", "--config", "configs/M9.yaml", "--epochs", str(epochs), "--seed", str(seed),
           "--set", f"device={device}", *COMMON, *ARMS[arm], f"output={out}"]
    last = sorted(glob.glob(str(out / "*" / "last.pt")))
    if last:
        cmd += ["--resume", last[-1]]
    log = RUNS / f"{arm}_seed{seed}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print("train", arm, seed, flush=True)
    with open(log, "w") as f:
        if subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode:
            raise SystemExit(f"training failed: {log}\n" + log.read_text()[-1500:])


def analyze(cells):
    import torch
    from scipy.stats import wilcoxon
    from data.instances import load_instances
    from eval.evaluate import evaluate_instances, load_checkpoint, load_reference
    from eval.statistics import holm_correction
    qpu = json.loads((ROOT / "checkpoints/qncobench/qpu_noise_ibm_fez.json").read_text())
    data = {n: load_instances(DATA / f"{n}.npz") for n in SETS}
    refs = {n: load_reference(DATA / f"{n}_ref.npz", data[n]) for n in SETS}
    cache = OUT / "costs.json"
    C = json.loads(cache.read_text()) if cache.exists() else {}
    for arm, s in cells:
        key = f"{arm}|{s}"
        if key in C:
            continue
        model = load_checkpoint(glob.glob(str(RUNS / arm / f"seed{s}" / "*" / "best.pt"))[0])[0].eval()
        rec = {}
        for n in SETS:
            ev = lambda noise=None, r=0: (torch.manual_seed(1000 + r), evaluate_instances(
                model, data[n], batch_size=50, mode="greedy", noise=noise)["per_instance"].cost.values)[1]
            rec[n] = dict(clean=ev().tolist(), shots16=np.mean([ev(dict(shots=16), r) for r in range(3)], 0).tolist(),
                          qpu=np.mean([ev(dict(shots=1024, qpu=qpu), r) for r in range(3)], 0).tolist())
        C[key] = rec
        cache.write_text(json.dumps(C))
        print("evaluated", arm, s, flush=True)
    S = sorted({s for _, s in cells})
    c = lambda arm, n, k: np.array([C[f"{arm}|{s}"][n][k] for s in S])
    gap = lambda arm, n, k: 100 * (c(arm, n, k) / refs[n] - 1).mean()
    degr = lambda arm, n, k: 100 * (c(arm, n, k) / c(arm, n, "clean") - 1)
    lines = ["# Test 23 results (analysis exactly as pre-registered)", "", f"Seeds {S}. Gap vs HGS (%) and degradation vs the model's own noiseless cost.", "",
             "| arm | set | clean gap | 16-shot gap | device gap | 16-shot degradation | device degradation |", "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for n in SETS:
            lines.append(f"| {arm} | {n} | {gap(arm, n, 'clean'):.3f} | {gap(arm, n, 'shots16'):.3f} | {gap(arm, n, 'qpu'):.3f} | "
                         f"{degr(arm, n, 'shots16').mean():+.3f} | {degr(arm, n, 'qpu').mean():+.3f} |")

    def family(title, rows, need):
        p = holm_correction(np.array([r[2] for r in rows]))
        lines.extend(["", f"## {title} (positive = M9 better)", "", "| test | mean % | p (Holm) | seeds M9 better |", "|---|---|---|---|"]
                     + [f"| {r[0]} | {r[1]:+.3f} | {pp:.3g} | {r[3]}/{len(S)} |" for r, pp in zip(rows, p)])
        met = all(pp < 0.05 and r[1] > 0 and r[3] >= need for r, pp in zip(rows, p))
        lines.append(f"\n**{title.split(':')[0]}: {'MET' if met else 'NOT MET'}.**")

    def deg_rows(other, k):
        rows = []
        for n in SETS:
            d = np.mean(degr(other, n, k) - degr("M9", n, k), 0)
            better = int(sum(degr("M9", n, k)[i].mean() < degr(other, n, k)[i].mean() for i in range(len(S))))
            rows.append((f"{n}: M9 less degraded than {other} ({k})", d.mean(), wilcoxon(d).pvalue if np.any(d != 0) else 1., better))
        return rows
    family("H23a: device-model degradation, M9 vs M9n", deg_rows("M9n", "qpu"), 2)
    family("H23b: device-model degradation, M9 vs M9s", deg_rows("M9s", "qpu"), 2)
    rows = []
    for n in SETS:
        rel = np.mean(100 * (c("M9n", n, "qpu") - c("M9", n, "qpu")) / c("M9n", n, "qpu"), 0)
        better = int(sum(c("M9", n, "qpu")[i].mean() < c("M9n", n, "qpu")[i].mean() for i in range(len(S))))
        rows.append((f"{n}: M9 cost < M9n cost (device)", rel.mean(), wilcoxon(rel).pvalue, better))
    family("H23c: yield under the device model, M9 vs M9n", rows, 2)
    lines += ["", "Reported (no criterion): 16-shot degradation", ""]
    for other in ["M9n", "M9s"]:
        for r in deg_rows(other, "shots16"):
            lines.append(f"* {r[0]}: {r[1]:+.3f}% (p = {r[2]:.3g}, {r[3]}/{len(S)} seeds)")
    (OUT / "RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["train", "analyze"])
    p.add_argument("--arms", default="M9,M9s,M9n")
    p.add_argument("--seeds", default="0-2")
    p.add_argument("--device", default="cpu")
    p.add_argument("--tier", choices=["cpu", "full"], default="cpu",
                   help="full = standard width and a POMO-like budget (GPU); results go to reports/<test>_full and <OUT>/full")
    p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args()
    os.chdir(ROOT)
    if a.tier == "full":
        global RUNS, OUT, COMMON
        RUNS = RUNS.parent.parent / (RUNS.parent.name + "_full") / "runs"
        OUT = OUT / "full"
        OUT.mkdir(parents=True, exist_ok=True)
        keep = [c for c in COMMON if c.startswith(("training.tensorboard", "training.deterministic", "validation."))]
        COMMON = ["customers=50", "capacity=40", "distribution=clustered", "model.d_model=128", "model.heads=8", "model.ffn=512", "training.batch_size=32", "training.steps_per_epoch=100"] + keep
        if a.epochs == p.get_default("epochs"):
            a.epochs = 100
    cells = [(arm, s) for s in seeds(a.seeds) for arm in a.arms.split(",")]
    if a.command == "train":
        for arm, s in cells:
            train(arm, s, a.device, a.epochs)
        print("TRAINING_DONE", flush=True)
    else:
        analyze(cells)


if __name__ == "__main__":
    main()
