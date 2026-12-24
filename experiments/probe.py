"""Does the hidden state know when the thinking is already enough? (PLAN.md §2.6)

The stop decision is made at the end of a sentence. If the model ends the line (".\n"),
</think> follows with p ~ 1. If it ends the paragraph (".\n\n"), it keeps thinking.
At every interior paragraph break the prefix search tested, this takes the final hidden state
where that choice is made. The label is whether the forced answer from that cut passed (K=2).
Three predictors are compared under grouped cross-validation:
- a linear probe on the hidden state
- the model's own preference for ending the line there
- the length of thought so far, plus the task (known while generating)
- the cut's relative position in the thought, plus the task (hindsight: needs the final length)

    python -m experiments.probe outputs/vast/pilot2 outputs/merged/E_s1
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer


def newline_ids(tok):
    """Tokens that end a line, and tokens that end a paragraph (byte-level 'Ċ' is a newline)."""
    vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
    double = [i for i, t in enumerate(vocab) if t and t.endswith("ĊĊ")]
    single = [i for i, t in enumerate(vocab) if t and t.endswith("Ċ") and not t.endswith("ĊĊ")]
    return single, double


def collect(pilot, model_dir):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    single, double = newline_ids(tok)
    samples = {}
    for r in map(json.loads, open(pilot / "rollouts.jsonl")):
        samples[tuple(r["prompt_ids"])] = r["samples"]
    out = {"h": [], "own": [], "position": [], "chars": [], "label": [], "group": [], "task": []}
    skipped = 0
    for g, row in enumerate(map(json.loads, open(pilot / "prefix.jsonl"))):
        cuts = [c for c in row["cuts"] if "passed" in c]
        if not cuts:
            continue
        pool = samples[tuple(row["prompt_ids"])]
        source = (next(s for s in pool if s["tokens"] == row["full_ids"]) if row["kind"] == "easy"
                  else next(s for s in pool if not s["correct"]))
        tokens = source["tokens"]
        text = tok.decode(tokens)
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        if enc.input_ids != tokens:  # re-encoding must reproduce the sampled tokens to map offsets
            skipped += 1
            continue
        start = text.index("<think>") + len("<think>")
        thought = text[start:].split("</think>", 1)[0]
        start += len(thought) - len(thought.lstrip())
        length = len(thought.strip())
        positions, labels, rel, chars = [], [], [], []
        for c in cuts:
            if c["end"] >= length:  # the natural end: the model stopped there itself
                continue
            at = start + c["end"]
            j = next(j for j, (a, b) in enumerate(enc.offset_mapping) if a <= at < b)
            if tokens[j] not in double:  # the break must sit in a paragraph-ending token
                continue
            positions.append(len(row["prompt_ids"]) + j - 1)
            labels.append(c["passed"])
            rel.append(c["end"] / length)
            chars.append(c["end"])
        if not positions:
            continue
        with torch.no_grad():
            h = model.model(torch.tensor([row["prompt_ids"] + tokens]).cuda()).last_hidden_state[0, positions]
            logp = model.lm_head(h).float().log_softmax(-1)
        out["h"].append(h.float().cpu())
        out["own"] += (logp[:, single].logsumexp(-1) - logp[:, double].logsumexp(-1)).tolist()
        out["position"] += rel
        out["chars"] += chars
        out["label"] += labels
        out["group"] += [g] * len(positions)
        out["task"] += [row["source"]] * len(positions)
    out["h"] = torch.cat(out["h"]).numpy()
    print(f"{len(out['label'])} interior breaks from {len(set(out['group']))} replies; {skipped} replies did not re-encode")
    return out


def cross_validated(X, y, groups, C):
    scores = np.zeros(len(y))
    for train, test in GroupKFold(5).split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        scores[test] = clf.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    return scores


def report(d):
    y, groups, tasks = np.array(d["label"]), np.array(d["group"]), np.array(d["task"])
    onehot = (tasks[:, None] == np.unique(tasks)[None]).astype(float)
    base = np.column_stack([d["position"], onehot])  # needs the thought's final length: hindsight
    online = np.column_stack([np.log1p(d["chars"]), onehot])  # what is known while generating
    predictors = {
        "model's own line-end preference": np.array(d["own"]),
        "length so far + task (online)": cross_validated(online, y, groups, 1.0),
        "position + task (hindsight)": cross_validated(base, y, groups, 1.0),
        "probe (hidden state)": cross_validated(d["h"], y, groups, 0.01),
        "probe + length so far + task": cross_validated(np.column_stack([d["h"], online]), y, groups, 0.01),
    }
    print(f"{'':34}{'all':>7}" + "".join(f"{t[:10]:>12}" for t in np.unique(tasks)))
    print(f"{'positives':34}{y.mean():7.0%}" + "".join(f"{y[tasks == t].mean():12.0%}" for t in np.unique(tasks)))
    for name, s in predictors.items():
        cells = [roc_auc_score(y[tasks == t], s[tasks == t]) if len(set(y[tasks == t])) > 1 else float("nan")
                 for t in np.unique(tasks)]
        print(f"{name:34}{roc_auc_score(y, s):7.3f}" + "".join(f"{c:12.3f}" for c in cells))
    return predictors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pilot", type=Path), parser.add_argument("model")
    parser.add_argument("--cache", type=Path, default=Path("outputs/probe/features.pt"))
    args = parser.parse_args()
    if args.cache.exists():
        d = torch.load(args.cache, weights_only=False)
    else:
        d = collect(args.pilot, args.model)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(d, args.cache)
    report(d)


if __name__ == "__main__":
    main()
