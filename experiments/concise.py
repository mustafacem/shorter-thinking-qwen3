"""Math targets from the model's own replies under a conciseness instruction (PLAN.md §2.9).

The instruction only generates the targets. Training and evaluation use the plain prompt, so
nothing about the evaluation's prompt changes. A math prompt with at least half its replies correct
takes the median-length correct reply, when that is shorter than its current target.

    python -m experiments.concise prompts data/concise_math.jsonl
    python -m experiments.rollout data/concise_math.jsonl outputs/local/rollouts_concise.jsonl --n 4
    python -m experiments.concise targets outputs/local/E9.jsonl outputs/local/rollouts_concise.jsonl outputs/local/E15.jsonl
"""

import json
import sys

from experiments.teacher_probe import INSTRUCTION

ROWS, PLAIN = "data/pilot2_train.jsonl", "outputs/vast/pilot2/rollouts.jsonl"


def prompts(out):
    with open(out, "w") as stream:
        for r in map(json.loads, open(ROWS)):
            if r["task"] == "math":
                content = INSTRUCTION + r["prompt"][-1]["content"]
                stream.write(json.dumps(dict(r, prompt=[{"role": "user", "content": content}])) + "\n")


def replacement(row):
    """The median correct reply, or None when fewer than half are correct."""
    good = sorted((s for s in row["samples"] if s["correct"] and not s["truncated"] and "</think>" in s["text"]),
                  key=lambda s: s["n_tokens"])
    return good[len(good) // 2]["tokens"] if 2 * len(good) >= len(row["samples"]) else None


def targets(base, rollouts, out):
    plain = {r["id"]: tuple(r["prompt_ids"]) for r in map(json.loads, open(PLAIN)) if r["task"] == "math"}
    better = {plain[r["id"]]: ids for r in map(json.loads, open(rollouts)) if (ids := replacement(r))}
    before, after, used = [], [], 0
    with open(out, "w") as stream:
        for r in map(json.loads, open(base)):
            ids = better.get(tuple(r["prompt_ids"]))
            if r["task"] == "math":
                before.append(len(r["completion_ids"]))
                if ids and len(ids) < len(r["completion_ids"]):
                    r["completion_ids"], used = ids, used + 1
                after.append(len(r["completion_ids"]))
            stream.write(json.dumps(r) + "\n")
    print(f"math targets replaced {used} of {len(before)}; mean length {sum(before) / len(before):.0f} -> {sum(after) / len(after):.0f}")


def check():
    row = {"samples": [{"correct": c, "truncated": t, "text": "<think>x</think>y", "n_tokens": n, "tokens": [n]}
                       for c, t, n in [(True, False, 30), (True, False, 10), (False, False, 5), (True, True, 7)]]}
    assert replacement(row) == [30]  # 10 and 30 count; the wrong and the capped replies do not
    row["samples"] = row["samples"][1:3] + row["samples"][2:4]
    assert replacement(row) is None  # 1 of 4 correct and uncapped
    print("OK")


if __name__ == "__main__":
    {"prompts": prompts, "targets": targets, "check": check}[sys.argv[1]](*sys.argv[2:])
