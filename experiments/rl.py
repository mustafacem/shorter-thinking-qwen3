"""Correctness-gated RL on top of a LoRA (PLAN.md §2.10).

SFT only ever shows the model good replies, so nothing tells it that stopping early and answering wrong
is bad. Here a wrong or capped reply earns 0, and a correct one earns more the shorter it is against the
prompt's other correct replies. Correctness outweighs length: a correct reply earns at least 1 - 2 * LENGTH.
A reply also counts as correct only if its thought is about the task. Without that, 50 steps taught the
model to think nothing but "Okay, let's see." on three benchmarks out of four.
Each step samples replies with the evaluation's sampling, grades them with experiments/verify.py, and
takes one policy-gradient step on the advantage within each prompt. Training prompts only.

    python -m experiments.rl --check
    python -m experiments.rl --adapter outputs/local/adapters/E9_s1 --out outputs/rl
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LENGTH = 0.25  # the weight of length in a correct reply's reward
MIX = {"math": 6, "ifeval": 5, "code": 3, "calls": 2}  # per step: the first two hold the remaining tokens
MIN_WORDS, MIN_TOPIC = 8, 3  # on E9's dev replies this passes 98% of real thoughts and no filler opener
COMMON = set("what that this with from have your will would about which their there they them then than when where "
             "given following answer response write should must each make into also does more some only using used".split())


def thinks(prompt, text):
    """The thought has at least MIN_WORDS words and uses MIN_TOPIC of the prompt's own distinctive words."""
    from experiments.data import words
    thought = re.findall(r"[a-z0-9]+", text.split("</think>")[0].replace("<think>", "").lower())
    topic = {w for w in words(prompt) if (len(w) >= 4 or w.isdigit()) and w not in COMMON}
    return len(thought) >= MIN_WORDS and len(topic & set(thought)) >= min(MIN_TOPIC, len(topic))


def advantages(samples):
    """Reward minus the prompt's mean. All wrong gives all zeros: nothing to learn from that prompt."""
    lengths = [s["n_tokens"] for s in samples if s["correct"]]
    if not lengths:
        return [0.0] * len(samples)
    typical = sum(lengths) / len(lengths)
    rewards = [(1 - LENGTH * min(s["n_tokens"] / typical, 2)) if s["correct"] else 0.0 for s in samples]
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]


def check():
    sample = lambda correct, n: {"correct": correct, "n_tokens": n}
    assert advantages([sample(False, 100), sample(False, 5)]) == [0.0, 0.0]
    short, long, wrong_short = advantages([sample(True, 50), sample(True, 150), sample(False, 10)])
    assert short > long > wrong_short and abs(short + long + wrong_short) < 1e-9
    assert long > 0 > wrong_short  # any correct reply beats any wrong one, however short
    same = advantages([sample(True, 80), sample(True, 80)])
    assert same == [0.0, 0.0]
    question = "Who won the world series in 2018? Find the winning team."
    assert not thinks(question, "<think>\nOkay, let's see.\n</think>\n\n[]")
    assert not thinks(question, "<think>\nOkay, I need to think about this carefully and answer it well.\n</think>\n\n[]")
    assert thinks(question, "<think>\nOkay, the user asks who won the world series in 2018.\n</think>\n\n[]")
    print("OK")


def batches(seed):
    """Endless per-task streams over pilot 2's and pilot 3's prompts, reshuffled each pass."""
    rows = {task: [] for task in MIX}
    for path in ("data/pilot3_train.jsonl", "data/pilot2_train.jsonl"):
        for r in map(json.loads, open(path)):
            rows[r["task"]].append(r)
    rng = random.Random(seed)
    streams = {task: iter(()) for task in MIX}

    def take(task):
        try:
            return next(streams[task])
        except StopIteration:
            rng.shuffle(rows[task])
            streams[task] = iter(rows[task])
            return next(streams[task])
    while True:
        yield [take(task) for task, n in MIX.items() for _ in range(n)]


def main():
    if sys.argv[1:] == ["--check"]:
        return check()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", required=True), parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--every", type=int, default=25, help="save a checkpoint and score it on the dev slice")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--gpu-util", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"  # transformers' threads deadlock a forked engine
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from experiments.rollout import CAP, MODEL, REVISION, grade
    from experiments.sft import completion_loss
    from utils.eval.recipe import SAMPLING

    out = Path(args.out)
    (out / "dev").mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    eos = tokenizer.eos_token_id
    rank = json.loads((Path(args.adapter) / "adapter_config.json").read_text())["r"]
    llm = LLM(model=MODEL, revision=REVISION, max_model_len=12288, gpu_memory_utilization=args.gpu_util, seed=args.seed,
              generation_config="vllm", enable_lora=True, max_lora_rank=rank, max_num_seqs=128)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    model.train()

    current = args.adapter
    stream = batches(args.seed)
    log = open(out / "log.jsonl", "a")
    for step in range(1, args.steps + 1):
        rows = next(stream)
        prompts = [tokenizer.apply_chat_template(r["prompt"], tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=True) for r in rows]
        params_ = [SamplingParams(n=args.n, max_tokens=CAP.get(r["task"], 4096), seed=args.seed + 100 * step,
                                  stop_token_ids=[eos], **SAMPLING) for r in rows]
        outputs = llm.generate([{"prompt_token_ids": p} for p in prompts], params_,
                               lora_request=LoRARequest(f"step{step}", step, str(Path(current).resolve())),
                               use_tqdm=False)
        samples = [[{"tokens": list(o.token_ids), "n_tokens": len(o.token_ids),
                     "truncated": not (o.token_ids and o.token_ids[-1] == eos),
                     "text": tokenizer.decode(o.token_ids, skip_special_tokens=True)} for o in output.outputs]
                   for output in outputs]
        flat = [(r, s) for r, group in zip(rows, samples) for s in group]
        with ThreadPoolExecutor(16) as pool:  # code runs in a sandboxed subprocess per sample
            for (r, s), ok in zip(flat, pool.map(lambda pair: grade(pair[0], pair[1]["text"], pair[1]["truncated"]), flat)):
                s["graded"], s["thinks"] = bool(ok), thinks(r["prompt"][-1]["content"], s["text"])
                s["correct"] = s["graded"] and s["thinks"]

        for prompt, group in zip(prompts, samples):
            for s, advantage in zip(group, advantages(group)):
                if advantage and s["tokens"]:
                    ids = torch.tensor([prompt + s["tokens"]], device="cuda")
                    loss = advantage * completion_loss(model, ids, len(prompt)) / len(flat)
                    loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step(), optimizer.zero_grad()

        current = out / "latest"
        model.save_pretrained(current)
        stats = {"step": step}
        for task in MIX:
            mine = [s for r, s in flat if r["task"] == task]
            stats[task] = {"tokens": round(sum(s["n_tokens"] for s in mine) / len(mine)),
                           "correct": round(sum(s["graded"] for s in mine) / len(mine), 3),
                           "thinks": round(sum(s["thinks"] for s in mine) / len(mine), 3),
                           "capped": sum(s["truncated"] for s in mine)}
        print(json.dumps(stats), file=log, flush=True)
        print(json.dumps(stats), flush=True)

        if step % args.every == 0:
            name = f"s{step}"
            model.save_pretrained(out / name)
            torch.cuda.empty_cache()
            subprocess.run([sys.executable, "evaluate.py", "--questions", "questions_dev", "--smoke", "--samples", "2",
                            "--out", str(out / "dev" / name), "--adapter", str(out / name)],
                           env=dict(os.environ, EVAL_GPU_UTIL="0.2", MAX_SEQS="128"), check=False)


if __name__ == "__main__":
    main()
