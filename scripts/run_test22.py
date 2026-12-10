"""Test 22 (docs/results/m9_test22/PREREGISTRATION.md): M9 vs classical POMO (M0+) vs M9's classical twin (M9C).

  python scripts/run_test22.py train --arms M9,M9C,M0+ --seeds 0-4 [--device cuda]   # resumable
  python scripts/run_test22.py analyze                                               # pre-registered analysis
Runs in reports/test22/runs/<arm>/seed<k>/, results in docs/results/m9_test22/.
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
RUNS = ROOT / "reports/test22/runs"
OUT = ROOT / "docs/results/m9_test22"
DATA = ROOT / "datasets/bench"
COMMON = ["customers=20", "model.d_model=64", "model.heads=4", "model.ffn=128", "training.batch_size=32",
          "training.steps_per_epoch=50", "training.tensorboard=false", "training.deterministic=false",
          f"validation.dataset={DATA}/cvrp20_val.npz", f"validation.reference={DATA}/cvrp20_val_ref.npz"]
ARMS = {"M9": ("configs/M9.yaml", []),
        "M9-lr1": ("configs/M9.yaml", ["training.quantum_lr_mult=1"]),      # test 22 as first run (circuit not trained)
        "M9C": ("configs/M9.yaml", ["model.backend=classical_bottleneck"]),
        "M0+": ("configs/M0.yaml", ["training.advantage=mve", "training.augmentation=true"])}


def seeds(spec):
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b) + 1)) if b else [int(s) for s in spec.split(",")]


def train(arm, seed, device, epochs):
    out = RUNS / arm / f"seed{seed}"
    if glob.glob(str(out / "*" / "completion.json")):
        return
    cfg, extra = ARMS[arm]
    cmd = [sys.executable, "-m", "train.main", "--config", cfg, "--epochs", str(epochs), "--seed", str(seed),
           "--set", f"device={device}", *COMMON, *extra, f"output={out}"]
    last = sorted(glob.glob(str(out / "*" / "last.pt")))
    if last:
        cmd += ["--resume", last[-1]]
    log = RUNS / f"{arm}_seed{seed}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print("train", arm, seed, flush=True)
    with open(log, "w") as f:
        if subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode:
            raise SystemExit(f"training failed: {log}\n" + log.read_text()[-1500:])


def evaluate_all(arm_seeds):
    import torch
    from data.instances import load_instances
    from eval.evaluate import evaluate_instances, load_checkpoint, load_reference
    test = load_instances(DATA / "cvrp20_test.npz")
    ref = load_reference(DATA / "cvrp20_test_ref.npz", test)
    qpu = json.loads((ROOT / "checkpoints/qncobench/qpu_noise_ibm_fez.json").read_text())
    cache = OUT / "costs.json"
    C = json.loads(cache.read_text()) if cache.exists() else {}
    for arm, s in arm_seeds:
        key = f"{arm}|{s}"
        if key in C:
            continue
        model = load_checkpoint(glob.glob(str(RUNS / arm / f"seed{s}" / "*" / "best.pt"))[0])[0].eval()
        ev = lambda noise=None, aug=False, r=0: (torch.manual_seed(1000 + r), evaluate_instances(
            model, test, batch_size=250, mode="greedy", augmentation=aug, noise=noise)["per_instance"].cost.values)[1].tolist()
        rec = dict(greedy=ev(), x8=ev(aug=True))
        if model.latent is not None:
            rec["knockout"] = ev(dict(knockout=True))
        if model.edge_prior is not None:
            rec["prior_off"] = ev(dict(prior_off=True))
        if arm.startswith("M9") and arm != "M9C":
            rec["shots16"] = np.mean([ev(dict(shots=16), r=r) for r in range(3)], 0).tolist()
            rec["qpu"] = np.mean([ev(dict(shots=1024, qpu=qpu), r=r) for r in range(3)], 0).tolist()
        C[key] = rec
        cache.write_text(json.dumps(C))
        print("evaluated", arm, s, {k: round(100 * (np.array(v) / ref - 1).mean(), 3) for k, v in rec.items()}, flush=True)
    return C, ref


def analyze(arm_seeds):
    from scipy.stats import wilcoxon
    from eval.statistics import holm_correction
    C, ref = evaluate_all(arm_seeds)
    S = sorted({s for _, s in arm_seeds})
    c = lambda arm, k: np.array([C[f"{arm}|{s}"][k] for s in S])
    gap = lambda arm, k: 100 * (c(arm, k) / ref - 1).mean()
    lines = ["# Test 22 results (analysis exactly as pre-registered)", "", f"Seeds {S}; CVRP20 test, 500 instances; gap vs HGS (%).", "",
             "| arm | greedy | x8 | latent knockout | prior off | 16 shots | ibm_fez model |", "|---|---|---|---|---|---|---|"]
    for arm in [a for a in ["M0+", "M9C", "M9-lr1", "M9"] if f"{a}|{S[0]}" in C]:
        cells = [f"{gap(arm, k):.3f}" if k in C[f"{arm}|{S[0]}"] else "-" for k in ["greedy", "x8", "knockout", "prior_off", "shots16", "qpu"]]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    T = []
    for ctrl in ["M0+", "M9C"]:
        for k in ["greedy", "x8"]:
            rel = np.mean(100 * (c(ctrl, k) - c("M9", k)) / c(ctrl, k), 0)
            better = int(sum(c("M9", k)[i].mean() < c(ctrl, k)[i].mean() for i in range(len(S))))
            T.append((f"M9 < {ctrl}", k, rel.mean(), wilcoxon(rel).pvalue, better))
    p_holm = holm_correction(np.array([t[3] for t in T]))
    lines += ["", "| test | decoding | mean rel. improvement % (positive = M9 better) | p (Holm) | seeds M9 better |", "|---|---|---|---|---|"]
    lines += [f"| {t[0]} | {t[1]} | {t[2]:+.3f} | {p:.3g} | {t[4]}/{len(S)} |" for t, p in zip(T, p_holm)]
    ok = lambda ctrl: any(t[0] == f"M9 < {ctrl}" and p < 0.05 and t[2] > 0 and t[4] >= 4 for t, p in zip(T, p_holm))
    lines += ["", f"**H22a (M9 < M0+): {'MET' if ok('M0+') else 'NOT MET'}.**",
              f"**H22b (quantum benefit, M9 < M9C): {'DECLARED' if ok('M9C') else 'NOT DECLARED'}.**", "",
              "H22c (reported): degradation of M9 vs its noiseless greedy cost: "
              f"16 shots {100 * (c('M9', 'shots16').mean() / c('M9', 'greedy').mean() - 1):+.3f}%, "
              f"ibm_fez model {100 * (c('M9', 'qpu').mean() / c('M9', 'greedy').mean() - 1):+.3f}%; reliance: latent knockout "
              f"{100 * (c('M9', 'knockout').mean() / c('M9', 'greedy').mean() - 1):+.3f}%, prior off "
              f"{100 * (c('M9', 'prior_off').mean() / c('M9', 'greedy').mean() - 1):+.3f}% (M9C prior off "
              f"{100 * (c('M9C', 'prior_off').mean() / c('M9C', 'greedy').mean() - 1):+.3f}%)."]
    (OUT / "RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["train", "analyze"])
    p.add_argument("--arms", default="M9,M9C,M0+")
    p.add_argument("--seeds", default="0-4")
    p.add_argument("--device", default="cpu")
    p.add_argument("--tier", choices=["cpu", "full"], default="cpu",
                   help="full = standard width and a POMO-like budget (GPU); results go to reports/<test>_full and <OUT>/full")
    p.add_argument("--epochs", type=int, default=40)
    a = p.parse_args()
    os.chdir(ROOT)
    if a.tier == "full":
        global RUNS, OUT, COMMON
        RUNS = RUNS.parent.parent / (RUNS.parent.name + "_full") / "runs"
        OUT = OUT / "full"
        OUT.mkdir(parents=True, exist_ok=True)
        keep = [c for c in COMMON if c.startswith(("training.tensorboard", "training.deterministic", "validation."))]
        COMMON = ["customers=20", "model.d_model=128", "model.heads=8", "model.ffn=512", "training.batch_size=64", "training.steps_per_epoch=100"] + keep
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
