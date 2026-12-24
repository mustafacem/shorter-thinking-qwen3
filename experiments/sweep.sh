#!/usr/bin/env bash
# Local follow-ups to pilot 2 (PLAN.md §2.6-2.7) on the laptop GPU: build targets from pilot 2's
# rollouts, train one arm per line, score each on the dev slice. Resumable: finished steps are skipped.
#   bash experiments/sweep.sh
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

# §2.6: first-answer cuts on math, verified cuts on hard prompts, and a looser answer guard
step $L/prefix_fa.jsonl python -m experiments.prefix $P/rollouts.jsonl $L/prefix_fa.jsonl --first-answer --max-cuts 8
step $L/prefix_hard.jsonl python -m experiments.prefix $P/rollouts.jsonl $L/prefix_hard.jsonl --hard --max-cuts 8
build $L/E2.jsonl --replace $L/prefix_fa.jsonl
build $L/E4.jsonl --replace $L/prefix_fa.jsonl $L/prefix_hard.jsonl --answer-slack 1.5
build $L/E9.jsonl --replace $L/prefix_fa.jsonl $L/prefix_hard.jsonl --answer-slack 2.0
arm E2_s1 $L/E2.jsonl --seed 1
arm E4_s1 $L/E4.jsonl --seed 1
arm E5_s1 $L/E4.jsonl --seed 1 --stop-weight 20
arm E6_s1 $L/E4.jsonl --seed 1 --stop-weight 5 --stop-tasks math
arm E7_s1 $L/E4.jsonl --seed 1 --stop-weight 2 --stop-tasks math
# §2.7
arm E4_s0 $L/E4.jsonl --seed 0                  # seed noise
arm E8_s1 $L/E4.jsonl --seed 1 --epochs 2       # more training on the same targets
arm E9_s1 $L/E9.jsonl --seed 1                  # answer slack 2.0: more IF and code cuts
# seeds moved E4 by 9 points (50% vs 59%): a second seed per candidate, and their soup
arm E9_s0 $L/E9.jsonl --seed 0
soup E9_soup E9_s0 E9_s1
# pilot 3 (experiments/scale.sh): twice the prompts, slack 2.0
Q=$L/pilot3
step $Q/E9.jsonl python -m experiments.prefix --build $Q/prefix.jsonl $Q/E9.jsonl --cut 1 \
     --replace $Q/prefix_fa.jsonl $Q/prefix_hard.jsonl --answer-slack 2.0
step $L/E12.jsonl bash -c "cat $L/E9.jsonl $Q/E9.jsonl > $L/E12.jsonl"
arm E12_s1 $L/E12.jsonl --seed 1
arm E12_s0 $L/E12.jsonl --seed 0
soup E12_soup E12_s0 E12_s1
soup E4_soup E4_s0 E4_s1
# §2.9: pilot 3's IF, code and call targets without its math (more IF data cut answer loops, more math
# cut SVAMP accuracy), and no cut whose whole thought is a filler opener such as "Okay, let's see."
build $L/E13_p2.jsonl --replace $L/prefix_fa.jsonl $L/prefix_hard.jsonl --answer-slack 2.0 --min-thought-words 8
step $Q/E13.jsonl python -m experiments.prefix --build $Q/prefix.jsonl $Q/E13.jsonl --cut 1 --replace $Q/prefix_fa.jsonl \
     $Q/prefix_hard.jsonl --answer-slack 2.0 --min-thought-words 8 --tasks ifeval code calls
step $L/E13.jsonl bash -c "cat $L/E13_p2.jsonl $Q/E13.jsonl > $L/E13.jsonl"
arm E13_s1 $L/E13.jsonl --seed 1
arm E13_s0 $L/E13.jsonl --seed 0
arm E14_s1 $L/E13_p2.jsonl --seed 1              # the filler rule alone, on E9's data
# §2.9: math targets from replies under a conciseness instruction, trained on the plain prompt
step data/concise_math.jsonl python -m experiments.concise prompts data/concise_math.jsonl
step $L/rollouts_concise.jsonl python -m experiments.rollout data/concise_math.jsonl $L/rollouts_concise.jsonl --n 4
step $L/E15.jsonl python -m experiments.concise targets $L/E9.jsonl $L/rollouts_concise.jsonl $L/E15.jsonl
arm E15_s1 $L/E15.jsonl --seed 1
arm E15_s0 $L/E15.jsonl --seed 0
echo "sweep finished $(date +%T)"
