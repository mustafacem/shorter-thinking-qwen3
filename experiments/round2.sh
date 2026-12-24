#!/usr/bin/env bash
# Round 2 of self-distillation (PLAN.md §2.7), optional: sample from E4 itself, search its (already
# shorter) replies, keep the shortest verified target per prompt across both rounds. Resumable.
#   bash experiments/round2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -e .venv-sys/bin/activate ]; then source .venv-sys/bin/activate; fi  # the laptop; a rented GPU has none
export HF_HUB_DISABLE_PROGRESS_BARS=1 GPU_UTIL=${GPU_UTIL:-0.7} EVAL_GPU_UTIL=${EVAL_GPU_UTIL:-0.65} MAX_SEQS=${MAX_SEQS:-64}
P=outputs/vast/pilot2 L=outputs/local
mkdir -p $L/adapters $L/dev

step() { local out=$1; shift
         [ -e "$out" ] && echo "skip  $out" || { echo "run   $out $(date +%T)"; "$@" || { rm -rf "$out"; exit 1; }; }; }
build() { local out=$1; shift; step $out python -m experiments.prefix --build $P/prefix.jsonl $out --cut 1 "$@"; }
dev() { local name=$1 i; shift
        for i in 1 2; do  # a second try: vLLM's start-up spike has hit the 6 GB card's limit once
          rm -rf $L/dev/$name
          python evaluate.py --questions questions_dev --smoke --samples 2 --out $L/dev/$name "$@" && return
        done; return 1; }
arm() { local name=$1 data=$2; shift 2  # train on data, then score on the dev slice
        step $L/adapters/$name python -m experiments.sft $data $L/adapters/$name "$@"
        step $L/dev/$name/results.json dev $name --adapter $L/adapters/$name; }
soup() { local name=$1; shift  # average these adapters' updates into one checkpoint, then score it
         step outputs/merged/$name python -m experiments.merge "${@/#/$L/adapters/}" outputs/merged/$name
         step $L/dev/$name/results.json dev $name --model outputs/merged/$name; }

# round 2: sample from E4 itself, search its (already shorter) replies, keep the shortest verified target
# (LoRA sampling needs more memory than the desktop leaves at 0.7)
step $L/rollouts_E4.jsonl env GPU_UTIL=0.6 python -m experiments.rollout data/pilot2_train.jsonl $L/rollouts_E4.jsonl --n 8 --seed 1 \
     --adapter $L/adapters/E4_s1
step $L/prefix_r2.jsonl python -m experiments.prefix $L/rollouts_E4.jsonl $L/prefix_r2.jsonl --max-cuts 8
step $L/prefix_r2_fa.jsonl python -m experiments.prefix $L/rollouts_E4.jsonl $L/prefix_r2_fa.jsonl --first-answer --max-cuts 8
step $L/prefix_r2_hard.jsonl python -m experiments.prefix $L/rollouts_E4.jsonl $L/prefix_r2_hard.jsonl --hard --max-cuts 8
build $L/E10.jsonl --replace $L/prefix_fa.jsonl $L/prefix_hard.jsonl $L/prefix_r2.jsonl $L/prefix_r2_fa.jsonl \
      $L/prefix_r2_hard.jsonl --answer-slack 1.5
arm E10_s1 $L/E10.jsonl --seed 1
echo "round 2 finished $(date +%T)"
