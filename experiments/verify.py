"""grade(row, text, truncated) for every training task, built from the evaluation's own pieces.

- math: graders.grade_numeric, the strict SVAMP grader.
- multiple_choice: rewards.is_task_correct.
- calls: graders.decode_calls, then the same calls as the reference (any order, 1 == 1.0).
  Irrelevance needs deliberate abstention: `[]` or prose that names no offered function.
  BFCL's own grader accepts any malformed call there, which would teach broken calls.
- code: MBPP's evalplus sanitize, then the row's tests, run under bwrap like the eval's sandbox.
- ifeval: the vendored IFEval verifiers (graders.load_ifeval), applied to the response only.

    python -m experiments.verify        # self-check: known-good and known-bad replies per task
"""

import functools
import json
import re
import secrets
import subprocess
import sys
from pathlib import Path

from utils.eval import sandbox
from utils.eval.benchmarks import paths
from utils.eval.graders import decode_calls, grade_numeric, load_ifeval, load_sanitize, mbpp_code
from utils.train.rewards import is_task_correct

QUESTIONS = Path("questions")
RUN_TESTS = "\n\nfor _name, _test in list(globals().items()):\n    if _name.startswith('test_') and callable(_test):\n        _test()\n"


def grade(row, text, truncated):
    task = row["task"]
    if task == "math":
        return grade_numeric(text, row["answer"], truncated)[0]
    if truncated or "</think>" not in text:
        return False
    if task == "multiple_choice":
        return is_task_correct(text, row["answer"], task)
    response = text.split("</think>", 1)[1]
    if task == "calls":
        return calls_correct(row, response)
    if task == "code":
        code, error = mbpp_code(response, row["entry_point"], sanitizer(), False)
        return error is None and run_sandboxed(code + "\n\n" + row["tests"] + RUN_TESTS)
    if task == "ifeval":
        return ifeval_grader()(row, response)[0]
    raise ValueError(f"Unknown task: {task!r}")


def canonical(value):
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    return value


def calls_correct(row, response):
    try:
        calls = decode_calls(response)
    except (ValueError, SyntaxError, TypeError, RecursionError):
        calls = None
    if not row["reference"]:  # deliberate: `[]`, or prose that names no offered function as a call
        named = any(re.search(rf"\b{re.escape(f['name'])}\s*\(", response) for f in row["function"])
        return calls == [] or (calls is None and bool(response.strip()) and not named)
    key = lambda calls: sorted(json.dumps(canonical(c), sort_keys=True) for c in calls)
    try:
        return calls is not None and key(calls) == key(row["reference"])
    except TypeError:  # literals JSON cannot hold (..., sets, bytes, tuple keys) never match a JSON reference
        return False


@functools.cache
def sanitizer():
    return load_sanitize(paths(QUESTIONS)["evalplus"])


@functools.cache
def ifeval_grader():
    import nltk  # sentence counts need punkt; the eval fetches it while building questions, which may not have run here
    for package in ("punkt_tab", "punkt"):
        assert nltk.download(package, quiet=True), f"NLTK {package} is needed to grade IFEval"
    return load_ifeval(paths(QUESTIONS)["ifeval"])


def run_sandboxed(program, seconds=10):
    """Exit status 0 within the time limit, after the last line ran (a code that calls exit(0) passes nothing). bwrap as in utils/eval/sandbox.py (read-only system, no
    network, memory cap); where bwrap cannot run (docker), the caps alone, as the eval falls back."""
    environment, runtime = Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()
    limits = ["/usr/bin/prlimit", f"--as={sandbox.MEMORY_BYTES}", f"--cpu={seconds}", "--"]
    if sandbox.have_bwrap():
        command = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
                   "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
        for path in dict.fromkeys(p for p in (Path("/usr"), Path("/lib"), Path("/lib64"), environment, runtime) if p.exists()):
            command += ["--ro-bind", str(path), str(path)]
        command += sandbox.runtime_alias(environment, runtime) + ["--chdir", "/tmp", "--setenv", "HOME", "/tmp",
                                                                   "--setenv", "OPENBLAS_NUM_THREADS", "1", *limits,
                                                                   str(environment / "bin/python"), "-"]
        env = None
    else:
        # as the eval's fallback: the running interpreter (a docker image's prefix may have only python3)
        command, env = limits + [sys.executable, "-"], {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "OPENBLAS_NUM_THREADS": "1"}
    done = secrets.token_hex(8)
    try:
        finished = subprocess.run(command, input=f"{program}\nprint({done!r})\n", text=True, capture_output=True,
                                  env=env, cwd="/tmp", timeout=seconds + 5)  # model code never runs in the repo
        return finished.returncode == 0 and done in finished.stdout
    except subprocess.TimeoutExpired:
        return False


def as_reply(calls):
    return "[" + ", ".join(f"{n}({', '.join(f'{k}={v!r}' for k, v in a.items())})" for c in calls for n, a in c.items()) + "]"


def check():
    think = lambda answer: f"<think>\nok\n</think>\n\n{answer}"
    rows = {r["task"] + ("-irr" if r.get("reference") == [] else ""): r
            for r in map(json.loads, open("data/pilot2_val.jsonl"))}
    math, calls, irr, code, ifeval = (rows[k] for k in ("math", "calls", "calls-irr", "code", "ifeval"))
    assert grade(math, f"Final answer: {math['answer']}", False) and not grade(math, "Final answer: -1", False)
    assert grade(calls, think(as_reply(calls["reference"])), False), as_reply(calls["reference"])
    (name, arguments), = calls["reference"][0].items()
    wrong = [{name: dict(arguments, **{next(iter(arguments)): "WRONG"})}] + calls["reference"][1:]
    assert not grade(calls, think(as_reply(wrong)), False)
    assert not grade(calls, think(as_reply(calls["reference"])), True)  # truncated
    first = next(iter(arguments))
    assert not grade(calls, think(f"[{name}({first}=...)]"), False) and not grade(calls, think(f"[{name}({first}={{(1, 2): 3}})]"), False)
    name = irr["function"][0]["name"]
    assert grade(irr, think("[]"), False) and grade(irr, think("None of these functions can answer that."), False)
    assert not grade(irr, think(f"[{name}()]"), False) and not grade(irr, think(f"{name}(x="), False)
    assert not grade(irr, think(""), False) and not grade(irr, think(f"[{name} (x="), False)
    good = f"```python\n{code['solution']}\n```"
    assert grade(code, think(good), False), code["id"]
    assert not grade(code, think(f"```python\ndef {code['entry_point']}(*a, **k):\n    return None\n```"), False)
    assert not grade(code, think(f"```python\ndef {code['entry_point']}(*a, **k):\n    while True: pass\n```"), False)
    assert not grade(code, think(f"```python\ndef {code['entry_point']}(*a, **k):\n    raise SystemExit(0)\n```"), False)
    no_comma = dict(ifeval, id="check", instruction_id_list=["punctuation:no_comma"], kwargs=[None])
    assert grade(no_comma, think("Hello world"), False) and not grade(no_comma, think("Hello, world"), False)
    short = dict(no_comma, instruction_id_list=["length_constraints:number_sentences"],
                 kwargs=[{"num_sentences": 2, "relation": "less than"}])
    assert grade(short, think("One."), False) and not grade(short, think("One. Two. Three."), False)
    print(f"OK: verifiers accept known-good and reject known-bad replies "
          f"(sandbox: {'bwrap' if sandbox.have_bwrap() else 'limits only'})")


if __name__ == "__main__":
    check()
