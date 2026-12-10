"""Test 25 (docs/results/m9_test25/PREREGISTRATION.md): M9 on IBM Quantum hardware.

Every node circuit of M9's graph layer is executed on the backend (Z- and X-basis readout, `--shots` each); the
decoder then routes with the hardware readouts. Each model-instance pair is also decoded noiselessly and under the
ibm_fez-fitted device model, so hardware yield, simulated yield and signal retention can be compared exactly.

  python scripts/run_ibm_m9.py --backend FakeFez --yes            # dry run on a local fake backend (no account)
  python scripts/run_ibm_m9.py --backend ibm_fez                  # real hardware; asks before submitting

Credentials: set QISKIT_IBM_TOKEN and QISKIT_IBM_INSTANCE, or save an account with QiskitRuntimeService.save_account.
Checkpoints: test 22's M9 runs (reports/test22/runs/M9/seed*/*/best.pt) or checkpoints/qncobench/m9_cvrp20_seed*.pt.
Output: reports/ibm_m9/<backend>/ (results.json with costs, job ids and signal statistics; raw_counts.npz).
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def find_checkpoint(seed):
    paths = sorted(glob.glob(str(ROOT / f"reports/test22/runs/M9/seed{seed}/*/best.pt"))) or \
        [str(p) for p in [ROOT / f"checkpoints/qncobench/m9_cvrp20_seed{seed}.pt"] if p.exists()]
    if not paths:
        raise SystemExit(f"no M9 checkpoint for seed {seed}")
    return paths[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", default="FakeFez")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--instances", type=int, default=5, help="first N instances of datasets/bench/cvrp20_test.npz")
    p.add_argument("--shots", type=int, default=1024)
    p.add_argument("--yes", action="store_true", help="submit without asking")
    a = p.parse_args()
    import torch
    from data.instances import load_instances
    from eval.evaluate import load_checkpoint, load_reference
    from eval.hardware import HardwareReadout, get_backend
    torch.manual_seed(0)
    test = load_instances(ROOT / "datasets/bench/cvrp20_test.npz")
    ref = load_reference(ROOT / "datasets/bench/cvrp20_test_ref.npz", test)
    inst = test.slice(0, a.instances)
    qpu = json.loads((ROOT / "checkpoints/qncobench/qpu_noise_ibm_fez.json").read_text())
    backend = get_backend(a.backend, os.environ.get("QISKIT_IBM_TOKEN"), os.environ.get("QISKIT_IBM_INSTANCE"))
    seeds = [int(s) for s in a.seeds.split(",")]
    circuits = len(seeds) * a.instances * (inst.size + 1)
    print(f"backend {backend.name}: {len(seeds)} models x {a.instances} instances = {circuits} node circuits per basis, "
          f"{a.shots} shots each (2 bases)", flush=True)
    if not a.backend.startswith("Fake") and not a.yes:
        if input("Submit to real hardware? [y/N] ").strip().lower() != "y":
            raise SystemExit("aborted")
    out = ROOT / "reports/ibm_m9" / a.backend
    out.mkdir(parents=True, exist_ok=True)
    results, raw = dict(backend=a.backend, shots=a.shots, instances=a.instances, seeds=seeds,
                        reference=ref[:a.instances].tolist(), started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        models={}), {}
    for s in seeds:
        path = find_checkpoint(s)
        model = load_checkpoint(path)[0].eval()
        gc = model.latent.circuit
        rec = dict(checkpoint=str(Path(path).relative_to(ROOT)))
        with torch.no_grad():
            ideal = []
            original = gc.forward

            def recording(*args, **kw):
                q = original(*args, **kw)
                if not kw:
                    ideal.append(q)
                return q
            gc.forward = recording
            rec["noiseless"] = model(inst, mode="greedy")["cost"].amin(-1).tolist()
            gc.forward = original
            rec["device_model"] = np.mean([model(inst, mode="greedy", noise=dict(shots=a.shots, qpu=qpu))["cost"].amin(-1).numpy()
                                           for _ in range(3)], 0).tolist()
            hw = HardwareReadout(gc, backend, shots=a.shots)
            measured = []

            def hardware(*args, **kw):
                q = hw(*args, **kw)
                measured.append(q)
                return q
            gc.forward = hardware
            rec["hardware"] = model(inst, mode="greedy")["cost"].amin(-1).tolist()
            gc.forward = original
        x, y = ideal[0].flatten().numpy(), measured[0].flatten().numpy()
        rec.update(jobs=hw.jobs, physical_line=hw.line, two_qubit_gates=hw.two_qubit_gates, depth=hw.depth,
                   signal_correlation=float(np.corrcoef(x, y)[0, 1]),
                   signal_retention=float((x * y).sum() / (x * x).sum()))
        raw[f"seed{s}_ideal"], raw[f"seed{s}_measured"] = ideal[0].numpy(), measured[0].numpy()
        for i, arrays in enumerate(hw.raw):
            for bi, arr in enumerate(arrays):
                raw[f"seed{s}_chunk{i}_{'ZX'[bi]}_bits"] = arr
        gap = lambda k: float(100 * np.mean(np.array(rec[k]) / ref[:a.instances] - 1))
        print(f"seed {s}: gap noiseless {gap('noiseless'):.2f}%, device model {gap('device_model'):.2f}%, "
              f"hardware {gap('hardware'):.2f}%; signal correlation {rec['signal_correlation']:.3f}, "
              f"retention {rec['signal_retention']:.3f}; jobs {hw.jobs}", flush=True)
        results["models"][f"seed{s}"] = rec
        (out / "results.json").write_text(json.dumps(results, indent=2))
        np.savez_compressed(out / "raw_counts.npz", **raw)
    print(f"done: {out}/results.json and raw_counts.npz")


if __name__ == "__main__":
    main()
