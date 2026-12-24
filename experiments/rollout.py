"""Sample N replies per prompt at the evaluation's sampling settings, grade them, write JSONL.

    python -m experiments.rollout data/train.jsonl outputs/rollouts/gsm8k.jsonl --source gsm8k --limit 1000

Input rows are utils/train/prepare_data.py rows ({"prompt", "answer", "task", "source"}).
Math is graded with the evaluation's strict SVAMP grader, not the lenient training reward,
so a reply kept here has the exact "Final answer: <number>" shape SVAMP wants.
Each output row keeps the sampled token ids, so training never re-tokenizes.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.verify import grade
from utils.eval.benchmarks import NUMERIC_INSTRUCTION
from utils.eval.graders import split_thinking
from utils.eval.recipe import SAMPLING

MODEL, REVISION = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
CAP = {"code": 8192}  # the eval's caps: 8192 for MBPP, 4096 for the rest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input"), parser.add_argument("output")
    parser.add_argument("--source", help="keep only rows from this source")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip", type=int, default=0, help="drop the first rows (held-out slices)")
    parser.add_argument("--svamp-wording", action="store_true", help="ask half the math rows in SVAMP's wording")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter")
    parser.add_argument("--gpu-util", type=float, default=float(os.environ.get("GPU_UTIL", 0.75)))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    rows = [json.loads(line) for line in Path(args.input).read_text().splitlines()]
    rows = [r for r in rows if not args.source or r["source"] == args.source][args.skip:][:args.limit]
    if args.svamp_wording:
        # every other math row asks in SVAMP's stricter wording, so neither phrasing becomes the only one
        for r in rows[::2]:
            if r["task"] == "math":
                question = r["prompt"][-1]["content"].rsplit("\n\n", 1)[0]
                r["prompt"] = [{"role": "user", "content": question + NUMERIC_INSTRUCTION}]
    revision = REVISION if args.model == MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    eos_ids = {tokenizer.eos_token_id}  # <|im_end|> only, as evaluate.py stops and grades
    open_id, close_id = (tokenizer.convert_tokens_to_ids(t) for t in ("<think>", "</think>"))
    prompts = [tokenizer.apply_chat_template(r["prompt"], tokenize=True, add_generation_prompt=True,
                                             enable_thinking=True) for r in rows]

    rank = json.loads((Path(args.adapter) / "adapter_config.json").read_text())["r"] if args.adapter else None
    caps = [CAP.get(r["task"], args.max_tokens) for r in rows]
    llm = LLM(model=args.model, revision=revision, max_model_len=max(caps) + 4096,  # the eval's prompt budget
              gpu_memory_utilization=args.gpu_util, seed=args.seed, generation_config="vllm",
              # the sampler's top-k/top-p copies of 256 x vocab logits overflow a 6 GB card
              max_num_seqs=int(os.environ["MAX_SEQS"]) if "MAX_SEQS" in os.environ else None,
              enable_lora=rank is not None, max_lora_rank=rank or 16)
    lora = LoRARequest("candidate", 1, str(Path(args.adapter).resolve())) if args.adapter else None
    params = [SamplingParams(n=args.n, max_tokens=cap, seed=args.seed, stop_token_ids=list(eos_ids), **SAMPLING)
              for cap in caps]
    outputs = llm.generate([{"prompt_token_ids": p} for p in prompts], params, lora_request=lora)

    samples = []
    for row, out in zip(rows, outputs):
        for o in out.outputs:
            tokens = list(o.token_ids)
            _, reasoning, boundary = split_thinking(tokens, open_id, close_id, eos_ids)
            samples.append((row, {"tokens": tokens, "n_tokens": len(tokens), "reasoning_tokens": reasoning,
                                  "truncated": not (tokens and tokens[-1] in eos_ids), "boundary_error": boundary,
                                  "text": tokenizer.decode(tokens, skip_special_tokens=True)}))
    with ThreadPoolExecutor(16) as pool:  # code runs in a sandboxed subprocess per sample
        verdicts = pool.map(lambda pair: grade(pair[0], pair[1]["text"], pair[1]["truncated"]), samples)
        for (_, sample), ok in zip(samples, verdicts):
            sample["correct"] = bool(ok)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as stream:
        for i, (row, ids) in enumerate(zip(rows, prompts)):
            mine = [s for _, s in samples[i * args.n:(i + 1) * args.n]]
            stream.write(json.dumps(dict(row, prompt_ids=ids, samples=mine)) + "\n")
    solved = [sum(s["correct"] for s in json.loads(l)["samples"]) / args.n for l in open(args.output)]
    print(f"{len(rows)} prompts x {args.n}; mean pass rate {sum(solved) / len(solved):.2%}; "
          f"easy (>0.5) {sum(p > 0.5 for p in solved)}, all-correct {sum(p == 1 for p in solved)}")


if __name__ == "__main__":
    main()
