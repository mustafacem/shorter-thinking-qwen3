"""A fixed development slice of the frozen questions, served as a --smoke selection.

    python -m experiments.dev_questions --per-benchmark 120      # writes questions_dev/
    EVAL_GPU_UTIL=0.7 python evaluate.py --questions questions_dev --smoke --samples 2 --out runs/dev/base

Questions keep their seed_index from the full list, so a dev generation is the very one a
full run would draw. compare.py pairs two dev runs like any other selection. BFCL is
stratified evenly over its three subsets. Development only: final numbers use the full set.
"""

import argparse
import json
import random
from pathlib import Path

from utils.eval.benchmarks import paths, sha256

GROUPS = {"mbpp": ["mbpp"], "svamp": ["svamp"], "ifeval": ["ifeval"],
          "bfcl": ["bfcl_simple_python", "bfcl_multiple", "bfcl_irrelevance"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="questions")
    parser.add_argument("--out", default="questions_dev")
    parser.add_argument("--per-benchmark", type=int, default=120)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    source, out = Path(args.source).resolve(), Path(args.out)
    out.mkdir(exist_ok=True)
    for name in ("questions.jsonl", "vendor", "raw"):  # the graders and the full list stay shared
        link = out / name
        if not link.exists():
            link.symlink_to(source / name)
    questions = [json.loads(line) for line in paths(source)["questions"].read_text().splitlines()]
    rng = random.Random(args.seed)
    chosen = []
    for datasets in GROUPS.values():
        share = args.per_benchmark // len(datasets)
        for dataset in datasets:
            rows = [q for q in questions if q["dataset"] == dataset]
            chosen += rng.sample(rows, min(share, len(rows)))
    chosen.sort(key=lambda q: q["seed_index"])
    paths(out)["smoke"].write_text("".join(json.dumps(q) + "\n" for q in chosen))
    manifest = json.loads(paths(source)["manifest"].read_text())
    manifest.update(smoke_sha256=sha256(paths(out)["smoke"]), smoke_total=len(chosen))
    paths(out)["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{out}: {len(chosen)} dev questions")


if __name__ == "__main__":
    main()
