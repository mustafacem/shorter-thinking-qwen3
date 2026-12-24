#!/usr/bin/env bash
# Full official evaluations on the rented GPU, once remote.sh has ended (cleanly or not), so nothing
# waits on a decision: the base model, E9_s1 (the best measured dev arm, PLAN.md §2.7) and E12_soup
# (the most promising), each as a merged stock checkpoint. Started on the instance with
#   setsid nohup bash experiments/finals.sh > outputs/finals.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1  # see remote.sh
while pgrep -f "^bash experiments/remote.sh" > /dev/null; do sleep 60; done
full() { local name=$1; shift  # the official settings: no local overrides of batch size or memory
         [ -e runs/$name/results.json ] && return; rm -rf runs/$name
         echo "run   runs/$name $(date +%T)"; env -u MAX_SEQS -u EVAL_GPU_UTIL python evaluate.py --out runs/$name "$@"; }
full base
[ -e outputs/merged/E9_s1 ] || python -m experiments.merge outputs/local/adapters/E9_s1 outputs/merged/E9_s1
full E9_s1 --model outputs/merged/E9_s1
[ -e outputs/merged/E12_soup ] && full E12_soup --model outputs/merged/E12_soup
echo "finals finished $(date +%T)"
