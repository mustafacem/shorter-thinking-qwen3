#!/usr/bin/env bash
# Preregistered pilot (PLAN.md §2.2): math-only A0 vs A1. Resumable: a step whose output
# exists is skipped, so rerunning after a crash or reboot continues where it stopped.
#   bash experiments/pilot.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# locally: vllm 0.18 over the system torch 2.10 (slow network here); the vast.ai image has no venv
if [ -e ${VENV:-.venv-sys}/bin/activate ]; then source ${VENV:-.venv-sys}/bin/activate; fi
export GPU_UTIL=${GPU_UTIL:-0.7} EVAL_GPU_UTIL=${GPU_UTIL:-0.7} MAX_SEQS=${MAX_SEQS:-64} HF_HUB_DISABLE_PROGRESS_BARS=1
O=outputs/pilot
mkdir -p $O

# a step that fails removes its partial output, so a rerun redoes it instead of skipping it
step() { local out=$1; shift
         [ -e "$out" ] && echo "skip  $out" || { echo "run   $out"; "$@" || { rm -rf "$out"; exit 1; }; }; }
# evaluate.py refuses a non-empty --out, so a run that crashed half-way is cleared first
dev() { local out=runs/dev/$1; shift
        [ -e $out/results.json ] && echo "skip  $out" || { echo "run   $out"; rm -rf $out
        python evaluate.py --questions questions_dev --smoke --samples 2 --out $out "$@"; }; }

# 1. rollouts on 512 training prompts, and base generations on 512 held-out ones
step $O/rollouts.jsonl python -m experiments.rollout data/train.jsonl $O/rollouts.jsonl \
    --source gsm8k --limit 512 --n 8 --svamp-wording
step $O/heldout_base.jsonl python -m experiments.rollout data/train.jsonl $O/heldout_base.jsonl \
    --source gsm8k --skip 512 --limit 512 --n 2 --svamp-wording

# 2. prefix search, then the two arms' targets
step $O/prefix.jsonl python -m experiments.prefix $O/rollouts.jsonl $O/prefix.jsonl
step $O/A0.jsonl python -m experiments.prefix --build $O/prefix.jsonl $O/A0.jsonl --cut 0
step $O/A1.jsonl python -m experiments.prefix --build $O/prefix.jsonl $O/A1.jsonl --cut 1

# 3. two seeds per arm, then held-out math and the dev slice for each adapter
dev base
for arm in A0 A1; do
  for seed in 0 1; do
    name=${arm}_s$seed
    step $O/adapters/$name python -m experiments.sft $O/$arm.jsonl $O/adapters/$name --seed $seed
    step $O/heldout_$name.jsonl python -m experiments.rollout data/train.jsonl $O/heldout_$name.jsonl \
        --source gsm8k --skip 512 --limit 512 --n 2 --svamp-wording --adapter $O/adapters/$name
    dev $name --adapter $O/adapters/$name
  done
done
echo "pilot finished"
