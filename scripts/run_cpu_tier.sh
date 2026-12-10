#!/usr/bin/env bash
# CPU tier of tests 22-24: every training run, four at a time (one core each), then the pre-registered analyses.
# Resumable: finished runs are skipped, interrupted runs resume from last.pt.
#   bash scripts/run_cpu_tier.sh [parallel jobs, default 4]
set -euo pipefail
cd "$(dirname "$0")/.."
P=${1:-4}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p reports
{
  for s in 0 1 2 3 4; do echo "22 M9 $s"; done
  for s in 0 1 2; do for a in M9 M9s M9n; do echo "23 $a $s"; done; done
  for s in 0 1 2 3 4; do echo "22 M9C $s"; echo "22 M0+ $s"; done
  for s in 0 1 2 3 4; do echo "22 M9-lr1 $s"; done
} | xargs -P "$P" -L 1 sh -c 'python scripts/run_test$0.py train --arms "$1" --seeds "$2" >> reports/cpu_tier_train.log 2>&1 || echo "FAILED test$0 $1 seed$2" >> reports/cpu_tier_train.log'
grep -q FAILED reports/cpu_tier_train.log && { echo "some runs failed; see reports/cpu_tier_train.log"; exit 1; }
export OMP_NUM_THREADS=4
python scripts/run_test22.py analyze --arms M9,M9C,M0+,M9-lr1 --seeds 0-4
python scripts/run_test23.py analyze --seeds 0-2
python scripts/run_test24.py --arms M9,M0+ --seeds 0-4
echo CPU_TIER_DONE
