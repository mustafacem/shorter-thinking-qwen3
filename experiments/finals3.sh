#!/usr/bin/env bash
# Full evaluations of the length/accuracy trade-off checkpoints (PLAN.md §2.8), each merged into a
# stock checkpoint and scored like runs/E9_s1 against runs/base_local: E7 (stop weight 2), E6 (stop
# weight 5), E (pilot 2).
#   bash experiments/vast.sh push INSTANCE_ID finals3
set -uo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1  # see remote.sh
full() { local name=$1; shift  # the official settings: no local overrides of batch size or memory
         [ -e runs/$name/results.json ] && return; rm -rf runs/$name
         echo "run   runs/$name $(date +%T)"; env -u MAX_SEQS -u EVAL_GPU_UTIL python evaluate.py --out runs/$name "$@"; }
for spec in E7_s1:outputs/local/adapters/E7_s1 E6_s1:outputs/local/adapters/E6_s1 E_s1:outputs/vast/pilot2/adapters/E_s1; do
    name=${spec%%:*}
    [ -e outputs/merged/$name ] || python -m experiments.merge ${spec#*:} outputs/merged/$name
    full $name --model outputs/merged/$name
done
echo "finals3 finished $(date +%T)"
