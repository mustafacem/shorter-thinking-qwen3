#!/usr/bin/env bash
# The rest of PLAN.md §2.7 on a rented GPU, once the laptop has made pilot 3's rollouts:
# pilot 3's cut searches and E11 (scale.sh), the seeds, soups and E12 (sweep.sh), then the full
# baseline evaluation. Everything already done locally is skipped.
#   bash experiments/vast.sh push INSTANCE_ID remote
set -euo pipefail
cd "$(dirname "$0")/.."
# No bwrap in docker, so MBPP is graded under rlimits alone. bwrap mode gives its workers one BLAS
# thread; without that, NumPy starts one per core and a 100+-core host breaks the 4 GB address cap
# (both pilots' MBPP failed with MemoryError).
export OPENBLAS_NUM_THREADS=1 EVAL_GPU_UTIL=${EVAL_GPU_UTIL:-0.85}
bash experiments/scale.sh
bash experiments/sweep.sh
# the official settings: no local overrides of batch size or memory
[ -e runs/base/results.json ] || env -u MAX_SEQS -u EVAL_GPU_UTIL python evaluate.py --out runs/base
echo "remote finished $(date +%T)"
