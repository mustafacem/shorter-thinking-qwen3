# Shorter thinking for Qwen3-0.6B: verified early stops, then correctness-gated RL

**Result (full evaluation: 2,759 questions × 8 samples; the submitted LoRA on the Hub-id base model, against that base):**

| | tokens saved | accuracy change |
|---|---|---|
| **submitted checkpoint (RL step 100)** | **73.3%** [72.3, 74.4] | **−2.42 pt** [−3.42, −1.43] |
| same, counting capped IFEval replies as wrong (see "Notes on the harness") | 73.3% | −2.51 pt |
| same, on the 2,279 questions outside the dev slice used for model selection (see "How the model was chosen") | 73.3% [72.1, 74.5] | −2.14 pt [−3.41, −0.94] |

That is 0.03 pt lost per 1% saved. The model is a LoRA (rank 16) on Qwen3-0.6B, trained in two stages on non-benchmark
prompts: first on its own replies, shortened where it was verified to still answer correctly; then by reinforcement
learning that rewards correct, shorter replies. Nothing about the prompt, the sampling or the token cap changes.
Every reply opens with a thought about the task (median length: BFCL 23 tokens, IFEval 43, MBPP 55, SVAMP 221).

## Motivation

Before training anything, we measured where the base model's tokens go:

- **Thinking is 86–98% of all tokens** on every benchmark.
- **Much of it comes after the work is done.** On SVAMP, about half of each correct thought follows
  the first appearance of the final answer ("Wait, let me check…").
- **Easy tasks get long deliberation.** On BFCL, the model re-derives physics and arithmetic before
  writing a single call.

A forced-early-answer probe showed the waste is real. We cut a base reply's thinking at a paragraph
break, closed it with `</think>`, and let the model answer. The earliest cut that still answered correctly
kept accuracy, using only 54% of the tokens on SVAMP, 74% on BFCL and 82% on IFEval. That probe was
small: 5 questions × 4 samples per benchmark.

Related work points the same way:
- ThinkBrake (arXiv 2510.00546) finds an oracle stop point cuts most BFCL thinking.
- *First Try Matters* (2510.08308) finds most reflections only confirm an answer already reached.
- Small models learn reasoning better from shorter chains and smaller teachers (2502.12143).
- RL on Qwen3-0.6B itself can shorten reasoning while keeping accuracy (2602.20945).

So the plan: **teach the model to stop where it could already have stopped, using only its own text.** That
worked on code and function calls, but not on math or instruction following (see "What did not work"). Fine-tuning
only ever shows good replies, so nothing tells the model that stopping early and answering wrong is bad.
RL can say exactly that, so it became the second stage.

## Method (`experiments/`)

1. **Training prompts (`data.py`).** These come from sources that are not the benchmarks:
   - GSM8K train (math)
   - ToolACE (function calls), plus xlam-irrelevance (requests no offered function fits)
   - KodCode (Python functions with tests)
   - allenai/IF_multi_constraints (instruction following)

   Prompts are wrapped in the evaluation's own instruction templates.
   - Rows are dropped if they share a 13-gram with any evaluation question or BFCL function document, after the shared templates are stripped.
   - Rows also overlapping the GSM8K slice we hold out for testing are dropped.
   - One row is kept per family, with de-duplication across domains.
   - Code rows must have tests that a no-op solution fails.

   Two stricter audits, run later, compared every training prompt with every benchmark question. One masked numbers and compared word n-grams; the only large overlap was IFEval's standard constraint wording around unrelated tasks. The other compared MBPP entry points and docstrings with the code rows of both prompt sets and found two shared generic tasks. `Mbpp/604` (reverse the words in a string) has four independently worded equivalents; base and the submitted model both solve it 8/8. `Mbpp/733` (first occurrence in a sorted array) has one close variant, in descending order, among RL's prompts; the model scores 8/8 there and base 5/8, which moves the average by about 0.03 pt.
2. **Sampling (`rollout.py`).** The base model answers each of 1,024 prompts 8 times, with the evaluation's sampling (T 0.6, top-p 0.95, top-k 20) and caps. 767 prompts have at least one correct reply: 224 math, 153 IF, 181 code, 135 calls, 74 irrelevance.

   Verifiers (`verify.py`) mirror the evaluation's graders:
   - math: the numeric `Final answer:` line
   - function calls: calls matched order-insensitively; abstention must name no offered function
   - code: unit tests in a sandbox, which must run to completion
   - instruction following: the IFEval registry's checkers

   A self-check of known-good and known-bad replies runs before every batch.
3. **Verified cut search (`prefix.py`).** Take a correct reply and cut its thinking at up to 8 evenly
   spaced paragraph breaks (sentence breaks for function calls). Close each cut with `</think>` and sample 2 answers.
   - The first cut where both answers pass is the nominee. **It is used only if 7 of 8 fresh continuations also pass.** Each search makes one nomination with no retries, because retrying turns sampling noise into selection. A prompt can go through two searches (below), and its shortest verified result wins, so some selection remains.
   - Two guards: the whole reply must get shorter, and the answer after the cut may be at most 2× the original reply's answer. Otherwise the reasoning could simply move past `</think>`.

   Cuts are searched in three places:
   - **easy prompts** (more than 4 of 8 replies correct): the shortest correct reply;
   - **hard prompts** (4 or fewer correct): the same search on the shortest correct reply. The fallback here is the *median* correct reply, so a lucky short reply is never taught as-is;
   - **math**: also the paragraph break right after the reference answer first appears, in the correct reply that reaches it earliest.

   Each prompt's target is its shortest verified option, or the fallback. Targets are the model's own
   tokens; only where `</think>` falls is new.

   Mean target length fell from 1,045 to 606 tokens on math, 971 to 696 on IF, 1,564 to 836 on code, 161 to 93 on calls and 211 to 36 on irrelevance. The "before" figures are the shortest correct replies.
4. **LoRA SFT (`sft.py`), giving checkpoint E9.** Settings:
   - rank 16, α 32, on all attention and MLP projections
   - learning rate 1e-4, one epoch, batch 16: 47 updates
   - loss on the completion only, computed on the exact sampled token ids

   This takes about 12 minutes on a 6 GB laptop GPU.
5. **Correctness-gated RL (`rl.py`), from E9.** 100 steps, about 40 seconds each on an RTX 4090.
   - Each step samples 8 replies for each of 16 training prompts (6 math, 5 IF, 3 code, 2 calls), with the evaluation's sampling and caps, and grades them with the verifiers.
   - **Reward:** a wrong or capped reply earns 0. A correct one earns `1 − 0.25 × min(length / the prompt's mean correct length, 2)`, so any correct reply beats any wrong one, however short.
   - **A reply counts as correct only if its thought is about the task:** at least 8 words, and at least 3 of the prompt's own distinctive words. Without this rule the model learned to think nothing at all (see "What did not work").
   - One policy-gradient step on the reward minus the prompt's mean: AdamW, learning rate 3e-5, gradient clip 1.0.
6. **Merge (`merge.py`).** The LoRA can be folded into a stock bf16 checkpoint; the submitted one passes. A check compares greedy text from vLLM and transformers: they may diverge only at a near-tie, below 0.25 logits.

## Results

**Full evaluation of the submitted checkpoint against base** (the LoRA on the Hub-id base, against that base; `compare.py`):

| benchmark | tokens per reply, base → model | tokens saved | accuracy, base → model | change (pt) |
|---|---|---|---|---|
| BFCL irrelevance | 216 → 37 | 83.0% | 84.0 → 86.9 | +2.9 |
| BFCL multiple | 217 → 48 | 77.9% | 75.7 → 73.5 | −2.2 |
| BFCL simple_python | 196 → 49 | 75.1% | 83.1 → 80.2 | −2.9 |
| IFEval | 690 → 301 | 56.3% | 58.0 → 59.0 | +1.0 |
| MBPP+ | 2,125 → 239 | 88.8% | 52.2 → 45.8 | −6.4 |
| SVAMP | 692 → 326 | 52.9% | 88.5 → 85.3 | −3.2 |
| **average** (geometric for tokens) | | **73.3%** | | **−2.42** |

**The length–accuracy curve** (full evaluation):

| checkpoint | tokens saved | accuracy | what it is |
|---|---|---|---|
| E | 50.8% | −0.97 | SFT, cuts on easy prompts only (first multi-domain pilot) |
| E7 | 60.5% | −2.10 | SFT, E9's recipe with answer guard 1.5× and the loss on the stop token weighted 2× (math only) |
| E9 | 63.2% | −2.01 | SFT with the full method above |
| E6 | 64.7% | −5.59 | as E7, weighted 5×: SVAMP −16.7 pt |
| **RL step 100 (submitted)** | **73.3%** | **−2.42** | E9 plus RL |
| RL v3 step 75 | 78.6% | −3.50 | 75 further RL steps at a third of the learning rate |
| RL v3 step 100 | 80.4% | −4.16 | 100 further steps: SVAMP −9.1 pt, MBPP −8.1 pt |

E, E7 and E6 were measured as merged checkpoints against base from a local copy. E9 and the RL checkpoints were measured as LoRAs against the Hub-id base (E9 merged: 61.3%, −1.75). Fine-tuning alone bends sharply past E9: against merged E9, E6 buys 3.4 more points for 3.8 pt. RL moved past that bend, gaining 10 points for 0.4 pt. Further RL keeps saving but costs more: v3 step 75 gains 5.3 points for 1.08 pt, or 4.9 points per accuracy point, just under the 5 our preregistered rule required, and v3 step 100 gains 7.1 for 1.74. So step 100 stays the submission, and the v3 checkpoints are under `other-checkpoints/`. Their loss falls on SVAMP and MBPP; on the questions outside the dev slice they score 78.7%, −3.17 pt and 80.2%, −3.79 pt.

**What RL changed, against E9:**
- **SVAMP** went from 17.5% to 52.9% saved, for −1.3 pt more. The share of each correct thought after the answer first appears fell from 48% (base 52%) to 38%, and the median thought from 330 to 221 tokens, still real arithmetic.
- **IFEval** went from 31.7% to 56.3% saved, with accuracy no worse.
- **Filler thoughts** ("Okay, let's see." alone) went from 5.4% of replies to 0.0%.
- **BFCL multiple's over-abstention** (answering `[]` to an answerable request) fell from 10.4% of replies to 3.1% (base 0.5%).

**How the model was chosen.** The dev slice is 480 of the evaluation's own questions (120 per benchmark,
never trained on). We used it to choose arms, seeds and the RL checkpoint, which biases it, so the table at the top also gives the
score on the other 2,279 questions: 73.3%, −2.14 pt, in line with the full set (the dev slice itself: 73.9%, −3.31 pt).
Three more things a reader should know:
- E9 is the better of two seeds on the dev slice (seed 0 scored 54.8%, −1.5 pt, against 61.0%, −0.4 pt), so expect a retrained model to save a few points less.
- RL ran with one seed, and its dev accuracy swung widely between checkpoints: −3.0, −8.0, −5.4 and −1.9 pt at steps 25, 50, 75 and 100, with 61.0%, 71.5%, 73.2% and 75.0% saved. We took the best of the four.
- Our preregistered kill rule would have stopped this run at step 50, since steps 25 and 50 were both below −2.4 pt. It did not, only because the evaluations at those checkpoints crashed during training and were run afterwards. Step 100 exists because nobody was watching. We then applied the preregistered replacement rule to the full evaluation (at least 2 more points than E9, at least 5 points of savings per accuracy point lost): +10.1 points for −0.41 pt.

## What did not work

Unless stated, these are dev-slice results: 120 prompts per benchmark × 2 samples. The training seed alone moves the token
saving by up to 9 points, so single-seed differences below about 10 points cannot be told apart from seed variation.

| experiment | result | lesson |
|---|---|---|
| Math-only cuts (pilot 1) | Held-out math 6–12% shorter than the same data uncut, but only 0.3% more savings across the four benchmarks | Cuts must come from every domain; they do not transfer |
| Shortest correct reply, no cuts (B0) | 2.7% saved | The forced early `</think>` is what teaches stopping |
| "Rescue" cuts from failed replies on hard prompts | +4.4% [−1.0, +9.8] over E; no shorter on held-out math | Little gain for the complexity |
| First-answer math cuts alone | Math targets 36% shorter; SVAMP unchanged (48% of each thought still after the answer) | Shorter targets do not teach *where* to stop |
| Up-weighting the stop token in the loss | Weight 20 on all tasks: −17 pt, a "restate, then stop" collapse. Weight 5 or 2 on math: E6 and E7 above | Stopping becomes controllable, but the model stops *before* computing, not after |
| A probe for "the answer is already enough" | A linear probe on the hidden state predicts a sufficient cut at AUC 0.76. The model's own stop preference scores 0.54; length so far plus task, 0.65 | The model knows more than it acts on. But the stop decision is the choice of `.\n` over `.\n\n` (then `</think>` follows with p ≈ 1), and putting a probe on those rows would also change answer formatting, so it was not shipped |
| Two epochs instead of one | No more savings; SVAMP −7 pt | |
| Averaging two seeds' LoRA updates (soups) | Lands near the weaker seed (49–54%) | No gain |
| Twice the prompts (1,024 more) | 52–62% saved, but SVAMP −4 to −7 pt | Accuracy falls with no gain in savings |
| Adding only pilot 3's IF, code and call prompts, no extra math (E13, 2 seeds) | 52.4% / −3.0 and 62.7% / −3.6; SVAMP −5 to −10 pt even with math targets unchanged; IF loops 8–11 | More data did not help, and did not fix the loops. An earlier arm's drop to 4 loops did not replicate |
| Telling the model to be concise, as a test of OPSDC's premise (arXiv 2603.05433; no training) | Base on SVAMP: 47% saved [39.6, 53.4] at −2.5 pt [−6.7, +1.7]. On IFEval: −10 pt | Missed our preregistered bar (at most −2 pt) inside its noise, so OPSDC was not pursued. It did prompt the next row |
| Math targets generated under that instruction, trained on the plain prompt; evaluation unchanged (E15, 2 seeds) | SVAMP 28–31% saved, against 9–12% for E9, at −1.7 to −5.8 pt. Overall 57.3% / −1.8 (mean of seeds), against 57.9% / −0.9 | The first SFT recipe to move SVAMP on both seeds without a collapse, but its two-seed mean is no better on either overall metric |
| Refusing cuts whose thought has under 8 words (E14, same seed as E9) | 58.9% / −1.6, against 61.0% / −0.4; filler thoughts 0, against 47 of 960 | Works, but costs about 2 points, with no accuracy gain beyond noise. RL's reward removed filler better |
| RL with no requirement on the thought (RL v1) | 78.4% / −4.7 at step 50, but the median thought was "Okay, let's see." on BFCL, IFEval and MBPP (filler in 100%, 82%, 91% of replies) | RL finds the degenerate optimum: this model loses only about 8 pt on MBPP and 2 pt on IFEval with no thinking at all. We stopped the run and added the on-topic rule. Not a candidate |

## Where the remaining tokens are, and limitations

- **The thoughts are short by design.** On BFCL, IFEval and MBPP, a typical thought is one sentence restating the task ("Okay, the user is asking if hamburgers are sandwiches. I need to respond in Kannada."). It is about the task, but it is not deep reasoning. Our on-topic test screens out filler, not shallow thinking. A checker of reasoning quality would be a stronger gate.
- **MBPP+ (−6.4 pt) is the main accuracy cost.** Replies shift from capped (8.1% → 0.2%) to code that runs but fails its tests (39.6% → 53.6%), sometimes including the assertion shown in the prompt. It is not simply a matter of thought length: replies with thoughts of 100+ tokens also trail base on the same samples (47.5% against 53.1%; under 100 tokens, 45.5% against 52.0%). E, with much longer code thinking, still loses −4.8 pt.
- **IFEval answer loops.** 126 of the model's 129 capped IFEval replies loop in the answer, repeating a phrase until the cap, and they hold 35% of its IFEval tokens (base: 106 of 152, 15%). RL's reward gives them 0, yet they persist. They are the largest pool of IFEval tokens left.
- **SVAMP re-checking.** 38% of each correct thought still follows the first appearance of the answer. SVAMP also loses 3.2 pt: the savings are not free.
- **One RL seed, unstable path.** See "How the model was chosen". We would not expect another seed to land exactly here. A third of the learning rate (v3) did shrink the swings between checkpoints.

## Notes on the harness

- **The IFEval grader ignores truncation.** The README and `utils/eval/recipe.py` say a capped answer counts
  as wrong, but `load_ifeval` grades it on content. 40 of base's and 56 of the submitted model's capped IFEval replies were
  graded correct. Counting them as wrong gives +0.62 pt on IFEval and −2.51 pt on average.
- **MBPP without bwrap** (e.g. in docker). The rlimit fallback lets the grading workers inherit the
  environment. NumPy then starts one OpenBLAS thread per core, which breaks the 4 GB address cap on
  many-core hosts (MemoryError). `OPENBLAS_NUM_THREADS=1`, as bwrap mode sets, fixes that. A worker can still die there and take its batch with it: one run lost 375 of 3,024 MBPP rows. So the submitted `results.json` comes from `--regrade` under bwrap, of both base and candidate, with every row graded. For merged E9 and its base, the two sandboxes gave identical MBPP accuracy.
- **IFEval needs NLTK's punkt.** Only `utils/eval/benchmarks.py` downloads it, while building the
  questions. A checkout that already ships `questions/` fails IFEval until punkt is fetched.
- **`--regrade` rewrites metadata.** It rewrites `results.json`'s model and adapter fields from the current
  command line.
- **Hub id vs local path.** `compare.py` warns about mixing them. For base the difference was −0.3% tokens [−1.5, +0.8]; for E9, LoRA on Hub base against merged, about 2 points.
- **Local overrides.** `evaluate.py` reads two optional environment variables (`EVAL_GPU_UTIL`, `MAX_SEQS`)
  so dev runs fit a 6 GB GPU. The defaults are unchanged, and the full evaluations ran without them.

## Hardware and cost

This work was done with AI help.

- **Laptop:** RTX 4050 Laptop GPU (6 GB), Ryzen 7 7435HS, 62 GB RAM. Used for SFT, dev-slice evaluation and analysis.
- **Rented RTX 4090s** (vast.ai, the `vllm/vllm-openai:v0.18.0` image): rollouts, cut searches, RL and all full evaluations. About 22 GPU-hours, **about $10.3 in total**.

## What is in the archive

- At the root: the submitted LoRA (`adapter_model.safetensors`, `adapter_config.json`), its `results.json`, this file and the git bundle. To score it: `python evaluate.py --out runs/mine --adapter <this folder>`.
- `other-checkpoints/`: the rest of the curve, each with its `results.json`: `rl3_s100`, `rl3_s75`, `e9`, `e6`, `e`.
- `other-checkpoints/baseline/`: base's `results.json`, loaded by Hub id, and `results_local_copy.json`, from a local copy (the baseline for `e` and `e6`).

## Reproducing

`data/` and `outputs/` are not in the bundle. The training prompts come from Team-ACE/ToolACE, MadeAgents/xlam-irrelevance-7.5k,
KodCode/KodCode-Light-RL-10K (non-commercial license) and allenai/IF_multi_constraints_upto5, downloaded under `data/hf/`, plus GSM8K
through `utils/train/prepare_data.py`. Rollouts and searches took about 2 hours on an RTX 4090, and RL about 70 minutes.

```bash
python utils/eval/benchmarks.py && python utils/train/prepare_data.py
for d in Team-ACE/ToolACE MadeAgents/xlam-irrelevance-7.5k KodCode/KodCode-Light-RL-10K allenai/IF_multi_constraints_upto5; do
    huggingface-cli download $d --repo-type dataset --local-dir data/hf/${d#*/}
done
python -m experiments.data --per-domain 2000                # the pool RL's extra prompts come from
python -m experiments.data --per-domain 256 --name pilot2   # the prompts SFT trains on
python -m experiments.pilot3 data/pilot3_train.jsonl        # 1,024 more for RL
O=outputs/vast/pilot2 L=outputs/local; mkdir -p $O $L/adapters
python -m experiments.rollout data/pilot2_train.jsonl $O/rollouts.jsonl --n 8
python -m experiments.prefix $O/rollouts.jsonl $O/prefix.jsonl --rescue --max-cuts 8   # easy prompts (rescue cuts stay unused)
python -m experiments.prefix $O/rollouts.jsonl $L/prefix_fa.jsonl --first-answer --max-cuts 8
python -m experiments.prefix $O/rollouts.jsonl $L/prefix_hard.jsonl --hard --max-cuts 8
python -m experiments.prefix --build $O/prefix.jsonl $L/E9.jsonl --cut 1 --replace $L/prefix_fa.jsonl $L/prefix_hard.jsonl --answer-slack 2.0
python -m experiments.sft $L/E9.jsonl $L/adapters/E9_s1 --seed 1
python -m experiments.rl --adapter $L/adapters/E9_s1 --out outputs/rl    # checkpoints outputs/rl/s25 ... s100
python -m experiments.rl --adapter outputs/rl/s100 --out outputs/rl3 --lr 1e-5 --seed 1   # the v3 checkpoints
python evaluate.py --out runs/base
python evaluate.py --out runs/RL_s100 --adapter outputs/rl/s100
python compare.py runs/base runs/RL_s100
```

All other arms are in `experiments/pilot2.sh`, `sweep.sh`, `scale.sh`, `finals*.sh`.

`PLAN.md` is the lab notebook. It records every experiment's design, preregistered predictions, kill rules
and raw numbers, in the order they were run.
