"""Full-budget tier of tests 22 and 23 on a local NVIDIA GPU (standard model width, POMO-like budget).

  python scripts/run_gpu_m9.py [--seeds22 0-4] [--seeds23 0-2] [--skip22] [--skip23]

Needs a CUDA build of PyTorch (pip install torch --index-url https://download.pytorch.org/whl/cu126 or newer).
Resumable: re-run the same command after an interruption. Results: docs/results/m9_test22/full/RESULTS.md and
docs/results/m9_test23/full/RESULTS.md (send these folders back, with their costs.json).
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    print(">", " ".join(args), flush=True)
    if subprocess.run([sys.executable, *args], cwd=ROOT).returncode:
        raise SystemExit(f"failed: {' '.join(args)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds22", default="0-4")
    p.add_argument("--seeds23", default="0-2")
    p.add_argument("--skip22", action="store_true")
    p.add_argument("--skip23", action="store_true")
    a = p.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU visible to PyTorch. Install a CUDA build of torch, or run the CPU tier scripts.")
    print("GPU:", torch.cuda.get_device_name(), flush=True)
    if not a.skip22:
        run("scripts/run_test22.py", "train", "--tier", "full", "--device", "cuda", "--seeds", a.seeds22)
        run("scripts/run_test22.py", "analyze", "--tier", "full", "--seeds", a.seeds22)
    if not a.skip23:
        run("scripts/run_test23.py", "train", "--tier", "full", "--device", "cuda", "--seeds", a.seeds23)
        run("scripts/run_test23.py", "analyze", "--tier", "full", "--seeds", a.seeds23)
    print("ALL DONE. Send back docs/results/m9_test22/full and docs/results/m9_test23/full.")


if __name__ == "__main__":
    main()
