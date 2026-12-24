#!/usr/bin/env bash
# Pilot 3 on the laptop GPU: 1024 fresh training prompts from data/multi_train.jsonl (none of pilot 2's),
# weighted toward where E4 still spends tokens (math re-checking, IF answer loops, code). Same pipeline
# as pilot 2 + §2.6, then train on pilot 2's and pilot 3's E4-style targets together. Resumable.
#   bash experiments/scale.sh
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -e .venv-sys/bin/activate ]; then source .venv-sys/bin/activate; fi  # the laptop; a rented GPU has none
export HF_HUB_DISABLE_PROGRESS_BARS=1 GPU_UTIL=${GPU_UTIL:-0.7} EVAL_GPU_UTIL=${EVAL_GPU_UTIL:-0.65} MAX_SEQS=${MAX_SEQS:-64}
L=outputs/local Q=outputs/local/pilot3
mkdir -p $Q

step() { local out=$1; shift
         [ -e "$out" ] && echo "skip  $out" || { echo "run   $out $(date +%T)"; "$@" || { rm -rf "$out"; exit 1; }; }; }

step data/pilot3_train.jsonl python -m experiments.pilot3 data/pilot3_train.jsonl
step $Q/rollouts.jsonl python -m experiments.rollout data/pilot3_train.jsonl $Q/rollouts.jsonl --n 8
step $Q/prefix.jsonl python -m experiments.prefix $Q/rollouts.jsonl $Q/prefix.jsonl --max-cuts 8
step $Q/prefix_fa.jsonl python -m experiments.prefix $Q/rollouts.jsonl $Q/prefix_fa.jsonl --first-answer --max-cuts 8
step $Q/prefix_hard.jsonl python -m experiments.prefix $Q/rollouts.jsonl $Q/prefix_hard.jsonl --hard --max-cuts 8
step $Q/E4.jsonl python -m experiments.prefix --build $Q/prefix.jsonl $Q/E4.jsonl --cut 1 \
     --replace $Q/prefix_fa.jsonl $Q/prefix_hard.jsonl --answer-slack 1.5
step $L/E11.jsonl bash -c "cat $L/E4.jsonl $Q/E4.jsonl > $L/E11.jsonl"
step $L/adapters/E11_s1 python -m experiments.sft $L/E11.jsonl $L/adapters/E11_s1 --seed 1
for i in 1 2; do  # a second try: vLLM's start-up spike has hit the 6 GB card's limit once
    [ -e $L/dev/E11_s1/results.json ] && break
    rm -rf $L/dev/E11_s1
    python evaluate.py --questions questions_dev --smoke --samples 2 --out $L/dev/E11_s1 --adapter $L/adapters/E11_s1 || true
done
echo "scale finished $(date +%T)"
