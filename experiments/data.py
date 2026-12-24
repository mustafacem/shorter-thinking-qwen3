"""Multi-domain training prompts shaped like the evaluation's own questions (PLAN.md Phase 1).

    python -m experiments.data --per-domain 2000      # writes data/multi_train.jsonl, data/multi_val.jsonl
    python -m experiments.data --per-domain 256 --name pilot2

Each row carries what experiments/verify.py needs to grade a reply:

- math: GSM8K rows from data/train.jsonl past the pilot's 1024. Every other one is in SVAMP's wording.
- calls: BFCL's own system prompt over BFCL-style function docs. ToolACE first turns give the
  reference calls; 30% are xlam-irrelevance rows, where the reference is no call at all.
- code: KodCode, framed like MBPP (instruction + name reminder). Its pytest tests run as asserts.
- ifeval: IF_multi_constraints rows whose constraints all exist in the vendored IFEval registry.

Rows sharing any 13-word span with a benchmark question are dropped, with the eval's prompt
templates stripped first. Train/val are split by family (API set, problem, base prompt), never by row.
"""

import argparse
import ast
import hashlib
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from utils.eval.benchmarks import (MBPP_INSTRUCTION, MBPP_NAME_REMINDER, NUMERIC_INSTRUCTION, bfcl_system_prompt,
                                   paths)
from utils.eval.graders import decode_calls
from utils.train.prepare_data import CHOICE_INSTRUCTION, MATH_INSTRUCTION

HF = Path("data/hf")
QUESTIONS = Path("questions")
IDENTIFIER = re.compile(r"^[A-Za-z_][\w.]*$")
TYPES = {"str": "string", "int": "integer", "float": "float", "bool": "boolean", "list": "array",
         "dict": "dict", "object": "dict", "number": "float", "any": "any", "tuple": "tuple"}
# shared instructions; left in, they make 13-gram matches between unrelated questions
TEMPLATES = [MBPP_INSTRUCTION, NUMERIC_INSTRUCTION.strip(), *MBPP_NAME_REMINDER.split("{name}"), MATH_INSTRUCTION,
             CHOICE_INSTRUCTION]


def words(text):
    for template in TEMPLATES:
        text = text.replace(template, " ")
    return re.findall(r"[a-z0-9]+", text.lower())


def grams(text, n=13):
    w = words(text)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def benchmark_grams():
    """The benchmarks, plus the pilot's held-out GSM8K slice (IF_multi_constraints quotes GSM8K problems)."""
    seen = set()
    for q in map(json.loads, open(paths(QUESTIONS)["questions"])):
        seen |= grams(" ".join(m["content"] for m in q["messages"] if m["role"] == "user"))
        if "function" in q:
            seen |= grams(json.dumps(q["function"]))
    gsm8k = [r for r in map(json.loads, open("data/train.jsonl")) if r["source"] == "gsm8k"]
    for r in gsm8k[512:1024]:
        seen |= grams(r["prompt"][-1]["content"])
    return seen


def family_is_val(key):
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % 20 == 0


def bfcl_doc(fn):
    """ToolACE (JSON schema) or xlam ({param: {"type": "str, optional"}}) -> BFCL's function format."""
    params = fn.get("parameters") or {}
    if params.get("type") in ("dict", "object") and "properties" in params:  # xlam has a parameter named "properties"
        props, required = params["properties"], params.get("required") or fn.get("required") or []
    else:
        props = params
        required = [p for p, v in params.items() if "optional" not in str(v.get("type", "")) and "default" not in v]
    out = {}
    for name, spec in props.items():
        kind = str(spec.get("type", "string")).split(",")[0].strip()
        low = kind.lower()
        kind = TYPES.get(low, "array" if low.startswith("list") else "dict" if low.startswith("dict") else kind)
        out[name] = dict(spec, type=kind)
    return {"name": fn["name"], "description": fn.get("description", ""),
            "parameters": {"type": "dict", "properties": out, "required": list(required)}}


def math_rows():
    rows = [json.loads(line) for line in open("data/train.jsonl")]
    rows = [r for r in rows if r["source"] == "gsm8k"][1024:]  # 0-511 trained the pilot, 512-1023 are its held-out set
    for i, r in enumerate(rows):
        if i % 2 == 0:
            question = r["prompt"][-1]["content"].rsplit("\n\n", 1)[0]
            r["prompt"] = [{"role": "user", "content": question + NUMERIC_INSTRUCTION}]
        yield dict(r, id=f"gsm8k-{i}", family=f"gsm8k-{i}", check=r["prompt"][-1]["content"])


def call_rows():
    bfcl = paths(QUESTIONS)["bfcl"]
    decoder = json.JSONDecoder()
    for i, row in enumerate(json.load(open(HF / "ToolACE/data.json"))):
        if "invoke:\n" not in row["system"]:
            continue
        functions = decoder.raw_decode(row["system"].split("invoke:\n", 1)[1])[0]
        turns = row["conversations"]
        if not (all(IDENTIFIER.match(f["name"]) for f in functions) and len(turns) > 1
                and turns[0]["from"] == "user" and turns[1]["from"] == "assistant"):
            continue
        try:
            reference = decode_calls(turns[1]["value"])
        except (ValueError, SyntaxError, TypeError, RecursionError):
            continue
        # BFCL simple/multiple ask for one call with flat arguments; nested multi-call rows are far harder
        nested = lambda v: isinstance(v, dict) or (isinstance(v, list) and any(isinstance(x, (dict, list)) for x in v))
        if len(reference) != 1 or any(nested(v) for v in next(iter(reference[0].values())).values()):
            continue
        docs = [bfcl_doc(f) for f in functions]
        yield {"id": f"toolace-{i}", "source": "toolace", "task": "calls", "function": docs, "reference": reference,
               "family": ",".join(sorted(f["name"] for f in functions)),
               "prompt": [{"role": "system", "content": bfcl_system_prompt(bfcl, docs)},
                          {"role": "user", "content": turns[0]["value"]}],
               "check": turns[0]["value"] + " " + json.dumps(docs)}


def irrelevance_rows():
    bfcl = paths(QUESTIONS)["bfcl"]
    for i, row in enumerate(json.load(open(HF / "xlam-irrelevance-7.5k/xlam-7.5k-irrelevancek.json"))):
        functions = json.loads(row["tools"])
        if row["answers"] != "[]" or not all(IDENTIFIER.match(f["name"]) for f in functions):
            continue
        docs = [bfcl_doc(f) for f in functions]
        yield {"id": f"xlam-irr-{i}", "source": "xlam-irrelevance", "task": "calls", "function": docs, "reference": [],
               "family": ",".join(sorted(f["name"] for f in functions)),
               "prompt": [{"role": "system", "content": bfcl_system_prompt(bfcl, docs)},
                          {"role": "user", "content": row["query"]}],
               "check": row["query"] + " " + json.dumps(docs)}


def code_rows():
    table = pd.read_parquet(HF / "KodCode-Light-RL-10K/data/train-00000-of-00001.parquet")
    for _, row in table.iterrows():
        if (len(row["test_info"]) != 1 or row["subset"] in ("Package", "Prefill", "Docs") or "class " in row["solution"]
                or re.search(r"def test_\w+\(\s*\w", row["test"]) or row["gpt_difficulty"] == "hard"):
            continue
        name = row["test_info"][0]["function_name"]
        tests = "\n".join(line for line in row["test"].splitlines() if not re.match(r"\s*from solution import", line))
        yield {"id": row["question_id"], "source": "kodcode", "task": "code", "entry_point": name, "tests": tests,
               "solution": row["solution"], "family": row["question_id"],
               "prompt": [{"role": "user", "content": f"{MBPP_INSTRUCTION}\n\n{row['question']}\n"
                                                      f"{MBPP_NAME_REMINDER.format(name=name)}"}],
               "check": row["question"]}


def ifeval_rows():
    sys.path.insert(0, str(paths(QUESTIONS)["ifeval"].parent))
    from instruction_following_eval.instructions_registry import INSTRUCTION_DICT
    table = pd.read_parquet(HF / "IF_multi_constraints_upto5/data/train-00000-of-00001.parquet")
    for _, row in table.iterrows():
        messages, truth = list(row["messages"]), ast.literal_eval(row["ground_truth"])[0]
        prompt = messages[-1]["content"]
        if (len(messages) != 1 or not all(i in INSTRUCTION_DICT for i in truth["instruction_id"])
                or sum(c.isascii() for c in prompt) < 0.98 * len(prompt)
                or not arguments_kept(truth["instruction_id"], truth["kwargs"], INSTRUCTION_DICT)):
            continue
        base = prompt
        for constraint in row["constraint"].split("\t"):
            base = base.replace(constraint, "")
        yield {"id": row["key"], "source": "if-multi", "task": "ifeval", "instruction_id_list": truth["instruction_id"],
               "kwargs": truth["kwargs"], "original_prompt": prompt, "family": base.strip(),
               "prompt": [{"role": "user", "content": prompt}], "check": base}


def solution_passes(rows):
    """Code rows whose own solution passes their tests in this sandbox, so a failure always means the
    reply, and whose tests reject a function that returns None, so a pass means something."""
    from experiments.verify import grade
    reply = lambda code: f"<think>\n\n</think>\n\n```python\n{code}\n```"
    noop = lambda r: f"def {r['entry_point']}(*args, **kwargs):\n    return None"
    keep = lambda r: grade(r, reply(r["solution"]), False) and not grade(r, reply(noop(r)), False)
    with ThreadPoolExecutor(16) as pool:
        return [r for r, ok in zip(rows, pool.map(keep, rows)) if ok]


def arguments_kept(instruction_ids, kwargs, registry):
    """IFEval checkers silently draw a random value for an argument they find invalid (e.g. a word
    in paragraph N+1 of an N-paragraph reply), which would grade a different task than the prompt asks."""
    for instruction_id, given in zip(instruction_ids, kwargs):
        given = {k: v for k, v in (given or {}).items() if v is not None}
        instruction = registry[instruction_id](instruction_id)
        try:
            instruction.build_description(**given)
        except (TypeError, ValueError):
            return False
        used = instruction.get_instruction_args() or {}
        if any(k in used and used[k] != v for k, v in given.items()):
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-domain", type=int, default=2000)
    parser.add_argument("--val", type=int, default=100)
    parser.add_argument("--irrelevance", type=float, default=0.3, help="share of the call rows")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="multi", help="writes data/NAME_train.jsonl and data/NAME_val.jsonl")
    args = parser.parse_args()

    seen = benchmark_grams()
    rng = random.Random(args.seed)
    plan = {"math": [(math_rows, 1.0)], "code": [(code_rows, 1.0)], "ifeval": [(ifeval_rows, 1.0)],
            "calls": [(call_rows, 1 - args.irrelevance), (irrelevance_rows, args.irrelevance)]}
    train, val, taken = [], [], set()  # taken: grams of rows kept in earlier domains
    for domain, sources in plan.items():
        accepted = set()
        for source, share in sources:
            rows, families, dropped, crossed = [], set(), 0, 0
            for row in source():
                if row["family"] in families:
                    continue  # one row per family: same API set, problem or base prompt
                row_grams = grams(row["check"])
                if row_grams & seen:
                    dropped += 1
                    continue
                if row_grams & taken:
                    crossed += 1  # e.g. an IF prompt wrapped around a GSM8K problem we train on
                    continue
                families.add(row["family"])
                rows.append(row)
            rng.shuffle(rows)
            if domain == "code":
                rows = solution_passes(rows)
            is_val = [family_is_val(r["family"]) for r in rows]
            want = round(args.per_domain * share)
            picked_train = [r for r, v in zip(rows, is_val) if not v][:want]
            picked_val = [r for r, v in zip(rows, is_val) if v][:round(args.val * share)]
            train += picked_train
            val += picked_val
            for r in picked_train + picked_val:
                accepted |= grams(r["check"])
            print(f"{domain:6} {source.__name__:17} {len(rows):6} unique families, {dropped:4} contaminated, "
                  f"{crossed:3} cross-domain dropped -> {len(picked_train)} train, {len(picked_val)} val")
        taken |= accepted
    for name, rows in (("train", train), ("val", val)):
        with open(f"data/{args.name}_{name}.jsonl", "w") as stream:
            for r in rows:
                r.pop("check")
                stream.write(json.dumps(r) + "\n")
        print(f"data/{args.name}_{name}.jsonl: {len(rows)} rows")


if __name__ == "__main__":
    main()
