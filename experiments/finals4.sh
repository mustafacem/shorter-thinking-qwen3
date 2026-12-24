#!/usr/bin/env bash
# The submitted file itself, by the README's standard flow: E9_s1's LoRA on the Hub-id base model, with
# the official settings. Compare it with the Hub-id base: python compare.py runs/base runs/E9_adapter
#   bash experiments/vast.sh push INSTANCE_ID finals4
set -uo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1  # see remote.sh
[ -e runs/E9_adapter/results.json ] || env -u MAX_SEQS -u EVAL_GPU_UTIL python evaluate.py --out runs/E9_adapter \
    --adapter outputs/local/adapters/E9_s1
echo "finals4 finished $(date +%T)"
