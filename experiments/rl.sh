#!/usr/bin/env bash
# PLAN.md §2.10, on a rented GPU after the final evaluation: RL from E9_s1, scored on the dev slice every 25 steps.
#   setsid nohup bash experiments/rl.sh > outputs/rl.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1  # see remote.sh
while pgrep -f "^bash experiments/finals4[.]sh" > /dev/null; do sleep 30; done
python -m experiments.verify
python -m experiments.rl --adapter outputs/local/adapters/E9_s1 --out outputs/rl
echo "rl finished $(date +%T)"
