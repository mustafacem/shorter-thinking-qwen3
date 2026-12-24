"""Can Qwen3-0.6B follow a conciseness instruction? The kill test for OPSDC (arXiv 2603.05433, PLAN.md §2.9).

OPSDC distils a model toward itself under such an instruction, so a model that cannot follow it has
nothing to teach. The paper tested nothing below 8B. This measures SVAMP and IFEval on the dev slice with
the instruction prepended; it is a measurement, not an evaluation (the instruction would only ever be
used during training). Killed unless SVAMP tokens fall >= 30% with accuracy within 2 pt of the same
model without the instruction.

    python -m experiments.teacher_probe build
    python -m experiments.rollout data/teacher_on.jsonl outputs/local/teacher_on_base.jsonl --n 2
    python -m experiments.rollout data/teacher_on.jsonl outputs/local/teacher_on_E9.jsonl --n 2 --adapter outputs/local/adapters/E9_s1
    python -m experiments.rollout data/teacher_off.jsonl outputs/local/teacher_off_E9.jsonl --n 2 --adapter outputs/local/adapters/E9_s1
    python -m experiments.rollout data/teacher_off.jsonl outputs/local/teacher_off_base.jsonl --n 2
    python -m experiments.teacher_probe report
"""

import json
import statistics as st
import sys

INSTRUCTION = ("Answer the following concisely and correctly. Be direct: avoid unnecessary elaboration, redundant "
               "steps, or restating the problem. Focus only on the key reasoning steps needed to reach the answer.\n\n")
TASK = {"svamp": "math", "ifeval": "ifeval"}


def build():
    dev = {json.loads(line)["id"] for line in open("outputs/vast/dev/base/records.jsonl")}
    for name, prefix in (("on", INSTRUCTION), ("off", "")):
        with open(f"data/teacher_{name}.jsonl", "w") as out:
            for q in map(json.loads, open("questions/questions.jsonl")):
                if q["id"] in dev and q["dataset"] in TASK:
                    content = prefix + q["messages"][-1]["content"]
                    out.write(json.dumps(dict(q, task=TASK[q["dataset"]], source=q["dataset"],
                                              prompt=[{"role": "user", "content": content}])) + "\n")


def load(name):
    rows = {}
    for r in map(json.loads, open(f"outputs/local/teacher_{name}.jsonl")):
        rows.setdefault(r["source"], []).extend(r["samples"])
    return rows


def report():
    for model in ("base", "E9"):
        on, off = load(f"on_{model}"), load(f"off_{model}")
        for source in TASK:
            mean = lambda rows, key: st.mean(s[key] for s in rows[source])
            saved = 1 - mean(on, "n_tokens") / mean(off, "n_tokens")
            print(f"{model:4} {source:6} tokens {mean(off, 'n_tokens'):5.0f} -> {mean(on, 'n_tokens'):5.0f} ({saved:+.0%})  "
                  f"accuracy {100 * mean(off, 'correct'):.1f} -> {100 * mean(on, 'correct'):.1f} "
                  f"({100 * (mean(on, 'correct') - mean(off, 'correct')):+.1f} pt)")
        svamp = 1 - st.mean(s["n_tokens"] for s in on["svamp"]) / st.mean(s["n_tokens"] for s in off["svamp"])
        drop = 100 * (st.mean(s["correct"] for s in off["svamp"]) - st.mean(s["correct"] for s in on["svamp"]))
        print(f"{model:4} verdict: {'worth trying' if svamp >= 0.30 and drop <= 2 else 'KILL'} (SVAMP {svamp:+.0%}, {-drop:+.1f} pt)")


if __name__ == "__main__":
    {"build": build, "report": report}[sys.argv[1]]()
