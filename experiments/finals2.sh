#!/usr/bin/env bash
# The base model scored from a local copy, as the candidates are. utils/eval/compare.py measured a Hub id
# and a local path to the same weights 6% apart on SVAMP tokens, so runs/base (Hub id) cannot be the
# reference for merged checkpoints. The copy is saved exactly as experiments/merge.py saves a merge.
# Waits for sweep.sh; then, if given, scores the candidates named on the command line.
#   setsid nohup bash experiments/finals2.sh [NAME ...] > outputs/finals2.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1  # see remote.sh
while pgrep -f "^bash experiments/sweep.sh" > /dev/null; do sleep 60; done
full() { local name=$1; shift  # the official settings: no local overrides of batch size or memory
         [ -e runs/$name/results.json ] && return; rm -rf runs/$name
         echo "run   runs/$name $(date +%T)"; env -u MAX_SEQS -u EVAL_GPU_UTIL python evaluate.py --out runs/$name "$@"; }
[ -e outputs/merged/base ] || python - <<'EOF'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from experiments.steer import MODEL, REVISION
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
model.to(torch.bfloat16).save_pretrained("outputs/merged/base", safe_serialization=True)
AutoTokenizer.from_pretrained(MODEL, revision=REVISION).save_pretrained("outputs/merged/base")
EOF
full base_local --model outputs/merged/base
for name in "$@"; do full $name --model outputs/merged/$name; done
echo "finals2 finished $(date +%T)"
