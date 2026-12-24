"""1024 fresh training prompts from data/multi_train.jsonl, none of pilot 2's.

    python -m experiments.pilot3 data/pilot3_train.jsonl

Math 320, IF 384, code 256, calls 64 (70% ToolACE): the first unused rows of each source, weighted toward
where the first SFT checkpoints still spent tokens.
"""

import json
import sys

WANT = {"gsm8k": 320, "if-multi": 384, "kodcode": 256, "toolace": 45, "xlam-irrelevance": 19}


def main(out):
    used = {json.loads(line)["id"] for line in open("data/pilot2_train.jsonl")}
    taken = dict.fromkeys(WANT, 0)
    with open(out, "w") as stream:
        for line in open("data/multi_train.jsonl"):
            r = json.loads(line)
            if r["id"] not in used and taken[r["source"]] < WANT[r["source"]]:
                taken[r["source"]] += 1
                stream.write(line)
    assert taken == WANT, taken
    print(taken)


if __name__ == "__main__":
    main(sys.argv[1])
