"""Pilot readout: held-out math and the dev slice, paired by prompt with the evaluation's bootstrap.

    python -m experiments.analyze outputs/vast/pilot outputs/vast/dev --arms A0 A1           # PLAN.md §2.2
    python -m experiments.analyze outputs/vast/pilot2 outputs/vast/dev --arms B0 E B1        # PLAN.md §2.4

Both seeds of an arm are pooled per prompt. The base run is counted once per seed so the rows
line up; that leaves every ratio and difference unchanged. Every arm is compared with base and
with each arm listed before it. The preregistered kill rules are applied at the end.
"""

import argparse
import itertools
import json
from pathlib import Path

from utils.eval.compare import average, average_group, load as load_run
from utils.eval.stats import compare_runs
from utils.train.rewards import is_task_correct


def load(path, seed):
    rows = []
    for i, line in enumerate(open(path)):
        r = json.loads(line)
        for j, s in enumerate(r["samples"]):
            rows.append({"id": i, "sample_index": 2 * seed + j, "correct": s["correct"],
                         "output_tokens": s["n_tokens"], "truncated": s["truncated"],
                         "lenient": not s["truncated"] and is_task_correct(s["text"], r["answer"], "math")})
    return rows


def describe(name, rows):
    n = len(rows)
    print(f"{name:5} tokens {sum(r['output_tokens'] for r in rows) / n:7.1f}  strict {sum(r['correct'] for r in rows) / n:6.1%}"
          f"  lenient {sum(r['lenient'] for r in rows) / n:6.1%}  truncated {sum(r['truncated'] for r in rows) / n:5.1%}")


def dev_rows(dev, arm):
    """Both seeds of an arm (or base twice), sample_index offset per seed, sorted for pairing."""
    rows = []
    for seed in (0, 1):
        for r in load_run(dev / (arm if arm == "base" else f"{arm}_s{seed}"))[1]:
            rows.append(dict(r, sample_index=2 * seed + r["sample_index"]))
    return sorted(rows, key=lambda r: (r["id"], r["sample_index"]))


def dev(dev_dir, arms):
    """Per-benchmark paired intervals, the macro average with its interval, format damage, and the
    capped-token mass on the base-defined hard cohort. Returns {(before, after): results}."""
    runs = {arm: dev_rows(dev_dir, arm) for arm in ["base", *arms]}
    hard = {r["id"] for r in runs["base"] if not r["correct"]}  # base missed at least one of its 2 samples
    for name, rows in runs.items():
        stray = sum("Final answer:" in (r["response"] or "") for r in rows if r["dataset"] != "svamp")
        parse = sum(bool(r["parse_error"]) for r in rows if r["dataset"].startswith("bfcl_"))
        cohort = [r for r in rows if r["id"] in hard]
        capped = sum(r["output_tokens"] for r in cohort if r["truncated"]) / sum(r["output_tokens"] for r in cohort)
        print(f"{name:5} stray 'Final answer:' outside SVAMP {stray:3}  BFCL parse errors {parse:3}  "
              f"truncated {sum(r['truncated'] for r in rows) / len(rows):5.1%}  hard cohort: "
              f"{sum(r['output_tokens'] for r in cohort) / len(cohort):5.0f} tok, {capped:4.0%} of them capped")
    results = {}
    for before, after in pairs(arms):
        pooled = {}
        for left, right in zip(runs[before], runs[after]):
            assert (left["id"], left["sample_index"]) == (right["id"], right["sample_index"])
            group = pooled.setdefault(average_group(left["dataset"]), ([], []))
            group[0].append(left), group[1].append(right)
        cells, domains = [], {}
        for name, (left, right) in sorted(pooled.items()):
            domains[name] = compare_runs(left, right)["accuracy_delta"]
            saved = 1 - sum(r["output_tokens"] for r in right) / sum(r["output_tokens"] for r in left)
            cells.append(f"{name} {saved:+.0%} tok, acc [{100 * domains[name][0]:+.1f},{100 * domains[name][1]:+.1f}]")
        avg = average(pooled)
        (s_lo, s_hi), (a_lo, a_hi) = avg["intervals"]["token_reduction"], avg["intervals"]["accuracy_delta"]
        results[before, after] = {"domains": domains, "saved": (s_lo, s_hi)}
        print(f"{after} vs {before}: " + " | ".join(cells))
        print(f"    macro: tokens saved {avg['token_reduction']:+.1%} [{s_lo:+.1%}, {s_hi:+.1%}], "
              f"accuracy {100 * avg['accuracy_delta']:+.1f} pt [{100 * a_lo:+.1f}, {100 * a_hi:+.1f}]")
    return results


def pairs(arms):
    return [("base", a) for a in arms] + list(itertools.combinations(arms, 2))


def heldout(pilot, arms):
    runs = {"base": load(pilot / "heldout_base.jsonl", 0) + load(pilot / "heldout_base.jsonl", 1)}
    for arm in arms:
        runs[arm] = load(pilot / f"heldout_{arm}_s0.jsonl", 0) + load(pilot / f"heldout_{arm}_s1.jsonl", 1)
    for name, rows in runs.items():
        describe(name, rows)
    results = {}
    for before, after in pairs(arms):
        result = compare_runs(runs[before], runs[after])
        (s_lo, s_hi), (a_lo, a_hi) = result["token_reduction"], result["accuracy_delta"]
        results[before, after] = {"saved": (s_lo, s_hi), "accuracy": (a_lo, a_hi)}
        print(f"{after} vs {before}: tokens saved [{s_lo:+.1%}, {s_hi:+.1%}]  accuracy [{100 * a_lo:+.1f}, {100 * a_hi:+.1f}] pt")
    return results


def verdicts(held, devs):
    """PLAN.md §2.4. Killed below the margin, advanced above it, inconclusive in between."""
    s_lo, s_hi = devs["E", "B1"]["saved"]
    rescue = "KILL" if s_hi < 0.05 else "advance" if s_lo > 0.05 else "inconclusive"
    bounds = [b for control in ("base", "B0", "E") for b in devs[control, "B1"]["domains"].values()]
    bounds += [held[control, "B1"]["accuracy"] for control in ("base", "B0", "E")]  # math is a domain too
    b1 = "KILL" if min(hi for _, hi in bounds) < -0.01 else "advance" if min(lo for lo, _ in bounds) > -0.01 else "inconclusive"
    print(f"\nrescue (B1 vs E dev macro savings [{s_lo:+.1%}, {s_hi:+.1%}] vs 5%): {rescue}")
    print(f"B1 (worst domain accuracy bounds vs base, B0, E: lower {100 * min(lo for lo, _ in bounds):+.1f}, "
          f"upper {100 * min(hi for _, hi in bounds):+.1f} pt vs -1): {b1}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pilot"), parser.add_argument("dev")
    parser.add_argument("--arms", nargs="+", default=["A0", "A1"])
    args = parser.parse_args()
    devs = dev(Path(args.dev), args.arms)
    print()
    held = heldout(Path(args.pilot), args.arms)
    if args.arms == ["B0", "E", "B1"]:
        verdicts(held, devs)


if __name__ == "__main__":
    main()
