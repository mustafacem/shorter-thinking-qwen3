#!/usr/bin/env bash
# Run a pilot on a rented vast.ai GPU. The image pins the same vLLM (0.18.0) as local runs.
#   bash experiments/vast.sh offers                    # cheapest suitable RTX 4090s
#   bash experiments/vast.sh up OFFER_ID               # rent one (billing starts)
#   bash experiments/vast.sh push INSTANCE_ID [NAME]   # copy the repo, install, start experiments/NAME.sh
#   bash experiments/vast.sh log INSTANCE_ID [NAME]    # progress
#   bash experiments/vast.sh pull INSTANCE_ID [NAME]   # outputs/NAME and runs/dev -> outputs/vast/
#   bash experiments/vast.sh down INSTANCE_ID          # destroy (billing stops)
# NAME defaults to pilot. MBPP is regraded locally afterwards (evaluate.py --regrade): bwrap rarely
# works inside docker, and every arm should be graded by the same sandbox.
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE=vllm/vllm-openai:v0.18.0
cmd=$1 id=${2:-} name=${3:-pilot}

remote() {  # ssh://root@host:port -> ssh options
    local url; url=$(vastai ssh-url "$id"); url=${url#ssh://}
    HOST=${url%:*} PORT=${url##*:}
    SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
}

case $cmd in
offers) vastai search offers 'gpu_name=RTX_4090 num_gpus=1 rentable=true verified=true reliability>0.98 cuda_vers>=12.8 disk_space>=60 inet_down>=300 direct_port_count>=1' -o dph | head -8 ;;
up)     vastai create instance "$id" --image $IMAGE --disk 60 --ssh --direct --label qwen3-shorter-thinking ;;
push)   remote
        rsync -az -e "$SSH" --exclude '.venv*' --exclude outputs --exclude runs --exclude questions_dev \
              --exclude data/hf --exclude __pycache__ ./ "$HOST:/root/tc/"
        # base runs are reused across pilots: the dev slice (regraded locally) and held-out math
        if [ -d outputs/vast/dev/base ]; then
            $SSH "$HOST" "mkdir -p /root/tc/runs/dev /root/tc/outputs/$name"
            rsync -az -e "$SSH" outputs/vast/dev/base "$HOST:/root/tc/runs/dev/"
            rsync -az -e "$SSH" outputs/vast/pilot/heldout_base.jsonl "$HOST:/root/tc/outputs/$name/"
        fi
        if [ "$name" = remote ]; then  # experiments/remote.sh continues the laptop's work
            $SSH "$HOST" "mkdir -p /root/tc/outputs/vast/pilot2"
            rsync -az --partial --timeout=120 -e "$SSH" $(printf 'outputs/vast/pilot2/%s ' rollouts.jsonl prefix.jsonl) \
                  "$HOST:/root/tc/outputs/vast/pilot2/"
            rsync -az --partial --timeout=120 -e "$SSH" outputs/local "$HOST:/root/tc/outputs/"
        fi
        if [ "$name" = finals4 ]; then  # experiments/finals4.sh scores E9_s1's LoRA itself
            $SSH "$HOST" "mkdir -p /root/tc/outputs/local/adapters"
            rsync -az --partial --timeout=120 -e "$SSH" outputs/local/adapters/E9_s1 "$HOST:/root/tc/outputs/local/adapters/"
        fi
        if [ "$name" = finals3 ]; then  # experiments/finals3.sh needs only its three adapters
            $SSH "$HOST" "mkdir -p /root/tc/outputs/local/adapters /root/tc/outputs/vast/pilot2/adapters"
            rsync -az --partial --timeout=120 -e "$SSH" outputs/local/adapters/E7_s1 outputs/local/adapters/E6_s1 \
                  "$HOST:/root/tc/outputs/local/adapters/"
            rsync -az --partial --timeout=120 -e "$SSH" outputs/vast/pilot2/adapters/E_s1 "$HOST:/root/tc/outputs/vast/pilot2/adapters/"
        fi
        # dev_questions rebuilds questions_dev (seed 7, same slice); its symlinks are absolute paths
        # the vllm image has only python3; the pilots call python
        $SSH "$HOST" "set -e; ln -sf \"\$(which python3)\" /usr/local/bin/python; cd /root/tc
              pip install -q -r requirements.txt; python -m experiments.dev_questions
              # IFEval's grader needs punkt; utils/eval/benchmarks.py fetches it only when it builds the questions,
              # which a pushed checkout skips (a pure-eval run once lost IFEval to it)
              python -c 'import nltk; [nltk.download(p, quiet=True) for p in (\"punkt_tab\", \"punkt\")]'
              mkdir -p outputs; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
              GPU_UTIL=0.85 MAX_SEQS=256 setsid nohup bash experiments/$name.sh > outputs/$name.log 2>&1 < /dev/null &
              echo started" ;;
log)    remote
        $SSH "$HOST" "tr '\r' '\n' < /root/tc/outputs/$name.log |
              grep -E '^(run|skip) |Processed prompts|prompts x|prompts:|saved |finished|Traceback|Error' | tail -6" ;;
pull)   remote
        mkdir -p outputs/vast
        rsync -az --partial --timeout=120 -e "$SSH" "$HOST:/root/tc/outputs/$name" "$HOST:/root/tc/outputs/$name.log" outputs/vast/
        rsync -az --partial --timeout=120 -e "$SSH" "$HOST:/root/tc/runs/dev/" outputs/vast/dev/ ;;
down)   vastai destroy instance "$id" -y ;;
*)      echo "unknown command $cmd" >&2; exit 1 ;;
esac
