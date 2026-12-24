"""Find how early a reply could have stopped thinking, and build SFT targets.

    python -m experiments.prefix rollouts.jsonl prefix.jsonl --rescue
    python -m experiments.prefix --build prefix.jsonl targets.jsonl --cut 1 --rescue

Only prompts with at least one correct reply take part (0/8 prompts have no fallback target).
- Easy prompts (pass rate > 0.5): cut the shortest correct reply's thinking at paragraph (or
  sentence) boundaries.
- Hard prompts, with --rescue: cut the first failed reply at most --rescue-cuts interior
  boundaries. A failed reply's prefix can still be enough to answer from.
- With --first-answer, math prompts only: of the correct replies, take the one whose thinking
  reaches the reference answer earliest, and cut at the paragraph break right after it (and
  at grid points before it). Thinking past that point mostly re-checks the answer.
- With --hard, other hard prompts: cut their shortest correct reply as for easy prompts. The
  7/8 recheck guards against a lucky reply; the build otherwise keeps their median reply.
  `--build --replace` then swaps these cuts into another build's targets where shorter.

A cut is closed with </think> and screened with K answers; it passes when all K are correct.
Each prompt then nominates its first passing cut, and only that one is rechecked on fresh
continuations (>= n-1 of n). If the recheck fails, the prompt falls back; there is no retry,
because retrying turns noise into selections. Prefixes are verbatim model text.
"""

import argparse
import json
import os
import re
from pathlib import Path

from experiments.rollout import MODEL, REVISION, grade
from utils.eval.recipe import SAMPLING

BOUNDARY = {"paragraph": r"\n\n+", "sentence": r"(?<=[.!?])\s+"}
SPLIT = {"calls": "sentence"}  # call thoughts are short; paragraph cuts were too coarse in the probe
ANSWER_TOKENS = {"code": 1024, "ifeval": 1024}  # a code block or a 300-word essay outgrows 256


def cut_points(thought, split, most=None):
    """Character offsets where the thinking may stop; the full thought is always the last one.
    With `most`, an evenly spaced subset: the search costs K answers per cut, and a long math
    thought has 70+ paragraphs, so resolution beyond 1/most of the thought is not worth it."""
    ends = [e for e in [m.start() for m in re.finditer(BOUNDARY[split], thought)] + [len(thought)]
            if thought[:e].strip()]
    if most and len(ends) > most:
        ends = [ends[round(i * (len(ends) - 1) / (most - 1))] for i in range(most)]
    return ends


def first_answer_end(thought, answer):
    """The paragraph break after the reference answer first appears in the thought, or None."""
    a = str(answer).replace(",", "")
    a = a[:-2] if a.endswith(".0") else a
    digits = ",?".join(re.escape(ch) for ch in a)  # 1200 also matches 1,200
    m = re.search(rf"(?<![\d.,]){digits}(?![\d])", thought)
    return next((e for e in cut_points(thought, "paragraph") if e >= m.end()), None) if m else None


def search(args):
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    eos = [tokenizer.eos_token_id]  # evaluate.py counts any other ending as truncated
    close_id = tokenizer.convert_tokens_to_ids("</think>")
    answer_len = lambda ids: len(ids) - ids.index(close_id) - 1
    thought_of = lambda text: text.split("<think>", 1)[1].split("</think>", 1)[0].strip()
    rows = []
    for row in map(json.loads, open(args.input)):
        ended = lambda s: close_id in s["tokens"] and s["tokens"][-1] in eos
        correct = sorted((s for s in row["samples"] if s["correct"] and ended(s)), key=lambda s: s["n_tokens"])
        if not correct:
            continue
        pass_rate = sum(s["correct"] for s in row["samples"]) / len(row["samples"])
        split = SPLIT.get(row["task"], args.split)
        median = correct[len(correct) // 2]["tokens"]
        out = {"prompt_ids": row["prompt_ids"], "source": row["source"], "task": row["task"], "pass_rate": pass_rate,
               "full_ids": correct[0]["tokens"], "full_answer_len": answer_len(correct[0]["tokens"]),
               "median_ids": median, "median_answer_len": answer_len(median), "kind": None, "cuts": []}
        if args.first_answer:
            if row["task"] != "math":
                continue
            found = [(first_answer_end(thought_of(s["text"]), row["answer"]), s) for s in correct]
            found = [(e, s) for e, s in found if e is not None]
            if not found:
                continue
            first, sample = min(found, key=lambda f: f[0])
            thought = thought_of(sample["text"])
            out.update(kind="answer", full_ids=sample["tokens"], full_answer_len=answer_len(sample["tokens"]))
            ends = [e for e in cut_points(thought, split, args.max_cuts) if e < first] + [first]
        elif args.hard:
            if pass_rate > 0.5 or row["task"] == "math":  # math: --first-answer covers every prompt
                continue
            thought = thought_of(correct[0]["text"])
            out["kind"], ends = "hard", cut_points(thought, split, args.max_cuts)
        elif pass_rate > 0.5:
            thought = thought_of(correct[0]["text"])
            out["kind"], ends = "easy", cut_points(thought, split, args.max_cuts)
        elif args.rescue and (failed := next((s for s in row["samples"] if not s["correct"]), None)):
            thought = thought_of(failed["text"])
            out["kind"], ends = "rescue", cut_points(thought, split, args.rescue_cuts + 1)[:-1]  # interior cuts only
        else:
            ends = []
        for e in ends:
            out["cuts"].append({"end": e, "prefix_ids": tokenizer.encode("<think>\n" + thought[:e] + "\n</think>\n\n",
                                                                         add_special_tokens=False)})
        rows.append((row, out))

    llm = LLM(model=MODEL, revision=REVISION, max_model_len=16384, gpu_memory_utilization=args.gpu_util,
              seed=args.seed, generation_config="vllm",
              max_num_seqs=int(os.environ["MAX_SEQS"]) if "MAX_SEQS" in os.environ else None)
    sampling = lambda row, n, seed: SamplingParams(n=n, max_tokens=ANSWER_TOKENS.get(row["task"], args.answer_tokens),
                                                   seed=seed, stop_token_ids=eos, **SAMPLING)

    def judged(row, prefix, out):
        """Grade the assembled reply, prefix included, as the evaluation would see it."""
        answers = [list(o.token_ids) for o in out.outputs]
        ok = [bool(a) and a[-1] in eos and grade(row, tokenizer.decode(prefix + a, skip_special_tokens=True), False)
              for a in answers]
        return answers, ok

    jobs = [(row, c) for row, out in rows for c in out["cuts"]]
    for (row, c), result in zip(jobs, llm.generate([{"prompt_token_ids": row["prompt_ids"] + c["prefix_ids"]} for row, c in jobs],
                                                   [sampling(row, args.k, args.seed) for row, _ in jobs])):
        answers, ok = judged(row, c["prefix_ids"], result)
        c["passed"] = all(ok)
        c["answer_ids"] = min((a for a, g in zip(answers, ok) if g), key=len, default=None)

    # One nomination per prompt, rechecked once. vLLM seeds the i-th of n samples with seed + i,
    # so the recheck starts past the screening seeds and never replays a screening answer.
    nominated = [(row, next(c for c in out["cuts"] if c["passed"])) for row, out in rows if any(c["passed"] for c in out["cuts"])]
    outs = llm.generate([{"prompt_token_ids": row["prompt_ids"] + c["prefix_ids"]} for row, c in nominated],
                        [sampling(row, args.recheck, args.seed + args.k) for row, _ in nominated])
    for (row, c), result in zip(nominated, outs):
        c["verified"] = sum(judged(row, c["prefix_ids"], result)[1]) >= args.recheck - 1

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as stream:
        for _, out in rows:
            stream.write(json.dumps(out) + "\n")
    summarize(args.output)


def chosen(r, rescue=False, slack=1.0):
    """The verified cut a target may use, or None. Its answer must be no longer than `slack` times
    the fallback's own answer (so removed reasoning cannot reappear after </think>), and the whole
    target shorter."""
    if r["kind"] in ("easy", "answer", "hard"):
        fallback, answer = r["full_ids"], r["full_answer_len"]
    elif r["kind"] == "rescue" and rescue:
        fallback, answer = r["median_ids"], r["median_answer_len"]
    else:
        return None
    return next((c for c in r["cuts"] if c.get("verified") and len(c["answer_ids"]) <= slack * answer
                 and len(c["prefix_ids"]) + len(c["answer_ids"]) < len(fallback)), None)


def summarize(path):
    rows = [json.loads(line) for line in open(path)]
    for kind, fallback in (("easy", "full_ids"), ("answer", "full_ids"), ("hard", "full_ids"), ("rescue", "median_ids")):
        mine = [r for r in rows if r["kind"] == kind]
        if not mine:
            continue
        picks = [chosen(r, rescue=True) for r in mine]
        kept = sum(len(c["prefix_ids"]) + len(c["answer_ids"]) if c else len(r[fallback]) for r, c in zip(mine, picks))
        print(f"{kind:6} {len(mine)} prompts: {sum(any(c['passed'] for c in r['cuts']) for r in mine)} nominated, "
              f"{sum(c is not None for c in picks)} verified and used; tokens {kept / sum(len(r[fallback]) for r in mine):.0%} of the fallback")


def build(args):
    """SFT targets: easy prompts get the shortest correct reply (--cut 0) or its verified cut (--cut 1);
    hard prompts get the median correct reply, or with --rescue their verified rescue cut.
    --replace FILES: a verified cut from those searches replaces the target when it is shorter.
    --min-thought-words N: a cut whose whole thought is shorter, a filler opener such as "Okay,
    let's see.", is refused; the target keeps its fallback. --tasks: write only these tasks."""
    pick = chosen
    if args.min_thought_words:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        words = lambda c: len(tokenizer.decode(c["prefix_ids"]).split("</think>")[0].replace("<think>", "").split())
        pick = lambda *a, **k: c if (c := chosen(*a, **k)) and words(c) >= args.min_thought_words else None
    better = {}
    for path in args.replace or []:
        for r in map(json.loads, open(path)):
            if c := pick(r, slack=args.answer_slack):
                key, ids = tuple(r["prompt_ids"]), c["prefix_ids"] + c["answer_ids"]
                better[key] = min(better.get(key, ids), ids, key=len)
    with open(args.output, "w") as stream:
        for r in map(json.loads, open(args.input)):
            if args.tasks and r["task"] not in args.tasks:
                continue
            c = pick(r, args.rescue, args.answer_slack) if args.cut else None
            if c:
                completion = c["prefix_ids"] + c["answer_ids"]
            else:
                completion = r["full_ids"] if r["pass_rate"] > 0.5 else r["median_ids"]
            alternative = better.get(tuple(r["prompt_ids"]))
            if alternative and len(alternative) < len(completion):
                completion = alternative
            stream.write(json.dumps({"prompt_ids": r["prompt_ids"], "completion_ids": completion,
                                     "source": r["source"], "task": r["task"]}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input"), parser.add_argument("output")
    parser.add_argument("--build", action="store_true", help="write SFT targets from a finished search")
    parser.add_argument("--cut", type=int, choices=(0, 1), default=1, help="with --build: 1 uses verified cuts, 0 keeps full replies")
    parser.add_argument("--rescue", action="store_true", help="search (or, with --build, use) rescue cuts on hard prompts")
    parser.add_argument("--rescue-cuts", type=int, default=4, help="interior cuts searched per failed reply")
    parser.add_argument("--split", choices=BOUNDARY, default="paragraph")
    parser.add_argument("--first-answer", action="store_true", help="math only: cut right after the answer first appears")
    parser.add_argument("--hard", action="store_true", help="non-math hard prompts: cut their shortest correct reply")
    parser.add_argument("--replace", nargs="+", help="with --build: searches (--first-answer, --hard) whose shorter verified cuts replace targets")
    parser.add_argument("--min-thought-words", type=int, default=0, help="with --build: refuse cuts whose thought is shorter")
    parser.add_argument("--tasks", nargs="+", help="with --build: write only these tasks (math, calls, code, ifeval)")
    parser.add_argument("--answer-slack", type=float, default=1.0,
                        help="with --build: a cut's answer may be this many times the fallback's answer")
    parser.add_argument("--max-cuts", type=int, help="search at most this many evenly spaced cuts per reply")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--recheck", type=int, default=8, help="fresh continuations for the nominated cut; pass >= n-1")
    parser.add_argument("--answer-tokens", type=int, default=256)
    parser.add_argument("--gpu-util", type=float, default=float(os.environ.get("GPU_UTIL", 0.75)))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build(args) if args.build else search(args)


if __name__ == "__main__":
    main()
