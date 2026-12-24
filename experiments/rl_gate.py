"""The rule-1 gate of PLAN.md §2.10 on dev-slice runs: does the model still think before it answers?

Passes when filler (a thought under 10 tokens) is in at most 5% of replies, the median thought is at
least 15 tokens on every benchmark, and no one thought string is in more than 5% of a benchmark's replies.

    python -m experiments.rl_gate outputs/local/dev/E9_s1 outputs/rl/dev/s25
"""

import collections
import math
import statistics as st
import sys

from utils.eval.compare import average_group, load


def gate(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[average_group(r["dataset"])].append(r)
    filler = sum(r["reasoning_tokens"] < 10 for r in rows) / len(rows)
    medians = {g: st.median(r["reasoning_tokens"] for r in v) for g, v in groups.items()}
    repeated = {g: collections.Counter(r["text"].split("</think>")[0].strip() for r in v).most_common(1)[0][1] / len(v)
                for g, v in groups.items()}
    return {"filler": filler, "medians": medians, "repeated": repeated,
            "passes": filler <= 0.05 and min(medians.values()) >= 15 and max(repeated.values()) <= 0.05}


def macro(rows, base):
    """Macro tokens saved and accuracy change against the dev base; a row that failed to grade is flagged."""
    key = lambda r: (r["id"], r["sample_index"])
    by_key = {key(r): r for r in base}
    pairs = collections.defaultdict(lambda: ([], []))
    for r in rows:
        g = pairs[average_group(r["dataset"])]
        g[0].append(by_key[key(r)]), g[1].append(r)
    ratios, changes, cells = [], [], []
    for name, (left, right) in sorted(pairs.items()):
        ratio = sum(r["output_tokens"] for r in right) / sum(r["output_tokens"] for r in left)
        change = 100 * (sum(bool(r["correct"]) for r in right) / len(right) - sum(bool(r["correct"]) for r in left) / len(left))
        ratios.append(ratio), changes.append(change)
        cells.append(f"{name} {1 - ratio:+.0%}/{change:+.1f}")
    return 1 - math.exp(sum(map(math.log, ratios)) / len(ratios)), sum(changes) / len(changes), " | ".join(cells)


def main():
    base = load("outputs/vast/dev/base")[1]
    for path in sys.argv[1:]:
        rows = load(path)[1]
        saved, change, cells = macro(rows, base)
        g = gate(rows)
        ungraded = sum(r["correct"] is None for r in rows)
        print(f"{path}\n  {saved:.1%} / {change:+.1f} pt | {cells}" + (f" | {ungraded} UNGRADED: regrade first" if ungraded else "") +
              f"\n  gate {'PASS' if g['passes'] else 'FAIL'}: filler {g['filler']:.1%}, median thought "
              f"{ {k: int(v) for k, v in g['medians'].items()} }, most repeated thought "
              f"{ {k: f'{v:.0%}' for k, v in g['repeated'].items()} }")


if __name__ == "__main__":
    main()
