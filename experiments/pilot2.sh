#!/usr/bin/env bash
# Second pilot (PLAN.md §2.4): multi-domain, 256 prompts per domain, three arms, two seeds each.
#   B0  shortest correct reply (easy) / median correct reply (hard)
#   E   B0, but easy prompts use their verified cut
#   B1  E, plus verified rescue cuts on hard prompts
# Resumable like pilot.sh. The base runs (held-out math, dev slice) are pilot 1's, copied in first.
#   bash experiments/pilot2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -e ${VENV:-.venv-sys}/bin/activate ]; then source ${VENV:-.venv-sys}/bin/activate; fi
export GPU_UTIL=${GPU_UTIL:-0.7} EVAL_GPU_UTIL=${GPU_UTIL:-0.7} MAX_SEQS=${MAX_SEQS:-64} HF_HUB_DISABLE_PROGRESS_BARS=1
O=outputs/pilot2
mkdir -p $O

# a step that fails removes its partial output, so a rerun redoes it instead of skipping it
step() { local out=$1; shift
         [ -e "$out" ] && echo "skip  $out" || { echo "run   $out"; "$@" || { rm -rf "$out"; exit 1; }; }; }
dev() { local out=runs/dev/$1; shift
        [ -e $out/results.json ] && echo "skip  $out" || { echo "run   $out"; rm -rf $out
        python evaluate.py --questions questions_dev --smoke --samples 2 --out $out "$@"; }; }

python -m experiments.verify  # a grader that fails after the rollouts wastes them (it once did, on missing punkt)
step $O/rollouts.jsonl python -m experiments.rollout data/pilot2_train.jsonl $O/rollouts.jsonl --n 8
step $O/prefix.jsonl python -m experiments.prefix $O/rollouts.jsonl $O/prefix.jsonl --rescue --max-cuts 8
step $O/B0.jsonl python -m experiments.prefix --build $O/prefix.jsonl $O/B0.jsonl --cut 0
step $O/E.jsonl python -m experiments.prefix --build $O/prefix.jsonl $O/E.jsonl --cut 1
step $O/B1.jsonl python -m experiments.prefix --build $O/prefix.jsonl $O/B1.jsonl --cut 1 --rescue

dev base  # pilot 1's, copied in; runs only if missing
step $O/heldout_base.jsonl python -m experiments.rollout data/train.jsonl $O/heldout_base.jsonl \
    --source gsm8k --skip 512 --limit 512 --n 2 --svamp-wording
for arm in B0 E B1; do
  for seed in 0 1; do
    name=${arm}_s$seed
    step $O/adapters/$name python -m experiments.sft $O/$arm.jsonl $O/adapters/$name --seed $seed
    step $O/heldout_$name.jsonl python -m experiments.rollout data/train.jsonl $O/heldout_$name.jsonl \
        --source gsm8k --skip 512 --limit 512 --n 2 --svamp-wording --adapter $O/adapters/$name
    dev $name --adapter $O/adapters/$name
  done
done
echo "pilot2 finished"
