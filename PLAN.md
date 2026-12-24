# Plan: shorter thinking for Qwen3-0.6B

Goal: cut generated tokens (thinking included) by **>30%** on the geometric mean of the
four benchmarks. Lose no more than ~0.2 accuracy points per 1% saved. The aim is ~0.

## 1. What the evidence says

**Measured on this model.** 120 base replies on the smoke subset, plus a forced-early-answer
probe (§1.1).
- Thinking is 86–98% of all tokens on every benchmark. No truncations were seen, so savings
  come from padded reasoning, not from fixing loops.
- SVAMP: the right number first appears ~60% of the way into the thinking. The rest is
  "Wait, let me check".
- BFCL: the model works out the physics/maths itself before emitting a call. On irrelevance
  it scores only ~45%.

**From the literature:**

| Finding | Source | Consequence here |
|---|---|---|
| On BFCL, stopping at the best sentence (oracle) cuts 80–94% of tokens and *raises* accuracy 85.8→94.2 | ThinkBrake 2510.00546 | BFCL has the most headroom |
| Long reasoning hurts instruction following | 2505.11423, MathIF 2505.14810 | Shorter IFEval thinking is safe or helps; never shorten the answer |
| Long reasoning adds only 1–3 pts on MBPP | 2512.09679 | Code thinking can shrink a lot |
| >90% of reflections are confirmatory; <2% fix an answer | First Try Matters 2510.08308 | Rechecks are the main waste … |
| … but SFT on traces cut at the 1st answer scored ~4% below cut-at-6th | same | … so the cut point is an ablation, not a constant |
| Small models gain from pruning *verification* steps; pruning reasoning hurts | Prune-on-Logic 2505.14582 | Cut verification only |
| Self-distillation can shorten while losing accuracy via suppressed uncertainty | 2603.24472 | No privileged teacher; keep hard prompts long; track hedging |
| RL on Qwen3-0.6B (easy prompts, truncation reward): −40% length, accuracy up | Art of Efficient Reasoning 2602.20945 | Recipe for the RL stage |
| Penalize length only on prompts already always solved, relative to the median correct length | 2601.06052 | Prevents "fail to be short" |
| Math-only compression transfers to IFEval (−23%) and code (−32%) | 2601.06052, DOT 2601.03969 | Math alone is a cheap first experiment |
| ≤3B models learn better from short chains than from strong teachers | 2502.12143 | Use the model's own samples, not a big teacher |
| Rank-1 LoRA ≈ full fine-tuning for RL | Thinking Machines; TRL docs (Qwen3-0.6B example) | RL fits in small memory |
| One steering vector works across math/code/logic | Three Domains, One Direction (NeurIPS 2026) | Training-free baseline |

### 1.1 Forced-early-answer probe

For each base reply: cut the thinking at each paragraph (BFCL: sentence) boundary, force
`</think>`, and sample 2 answers. Take the first cut where both pass the eval's grader. This is an
upper bound: it needs the grader at inference. It shows where the waste is, and gives the
training targets of Method A.

Paragraph boundaries, K=2, 5 questions × 4 samples per dataset, HF generate. MBPP not graded.

| Benchmark | Base acc | Oracle acc | Tokens kept | Median cut (fraction of paragraphs) |
|---|---|---|---|---|
| SVAMP | 95% | 95% | **54%** | 50% |
| BFCL (3 subsets) | 72% | 73% | **74%** | most thinking is one paragraph → no cut possible |
| IFEval | 55% | 60% | **82%** | correct replies: 1st paragraph suffices, ~300 → ~100 tokens |

Geo-mean over these three: **69% kept (−31%)** at paragraph granularity.
- Two wrong IFEval replies of 3,340 and 3,605 tokens dominate IFEval's total.
- BFCL needs sentence-level cuts (ThinkBrake). That rerun was lost to a reboot and is redone
  in Phase 2.

## 2. Approach

Three methods, each a checkpoint on the length–accuracy curve, then stacked:

- **A. Self-distillation on the model's own shortest sufficient reasoning (main).**
  1. Sample 8 replies per training prompt.
  2. Keep only replies the verifier passes.
  3. On easy prompts (pass rate > 0.5), trim the shortest correct reply to its earliest
     sufficient prefix, cutting verification only.
  4. On hard prompts, keep the median-length correct reply untouched.
  5. LoRA-SFT on the exact sampled token IDs.

  Two rounds of expert iteration.
- **B. Baked steering vector (no training).** Take the mean residual difference between
  verification and computation paragraphs of the model's own replies. Bake it into stock
  weights via `attention_bias: true` plus layer-L `v_proj.bias`.
  - Already verified in transformers 4.57.1: logits match hook steering to 7e-4.
  - vLLM loading still to verify.
- **C. RL polish (optional, rented).** GRPO with LoRA, on easy prompts across all four
  domains. Reward = correct × [length ≤ target]; penalize length only on always-solved
  prompts. Starts from A.

Original contribution for IDEA.md:
- (1) Prefix-sufficiency targets that cover function calling, code and instruction following,
  with format-preserving verifiers, plus answer agreement where no verifier exists.
- (2) Steering shipped as a stock-loadable checkpoint.

Related work to cite: ThinkBrake, APR, SKIP, DEER and Answer Convergence.

## 2.1 Design review: what changed

Conceded and fixed:
- **bf16 conditioning of the steering bake.** The solve's matrix A has a condition number up to
  1.6e5, so rounding the exact solve to bf16 moved the shift by 3–61% depending on the layer.
  - Fix: a ridge solve (1e-2·σ_max) keeps the bf16 error under 0.7%.
  - Every experiment steers with the *realized* shift A·bf16(b), so the baked checkpoint and
    the experiment are identical by construction (self-check 2.6e-5).
- **K=2 selection bias.** Searching many cuts favours lucky prefixes, so the first two passing
  cuts are re-checked with 8 fresh continuations and must pass ≥7/8.
- **Hard prompts.** They now keep the *median* correct reply, not the shortest.
- **Verifiers.** IFEval-style rows are rebuilt through the vendored registry. BFCL irrelevance
  targets must be deliberate abstention. Dedupe task content *before* wrapping it in
  instructions. A generic code runner is needed for TACO/KodCode.
- **Accuracy margin.** It is now predeclared, and an interval crossing it means "inconclusive",
  not "equal".
- **RL reward.** It keeps partial credit for long-correct replies.

Where I held my ground (the reviewer agreed):
- First Try Matters is weak evidence here: its students acquire reasoning from a teacher,
  whereas ours already reasons.
- The oracle allocates effort; it is not a target.
- A0 and A1 are matched on examples and epochs. Target tokens differ by design.

## 2.2 Preregistered pilot: math-only A0 vs A1 (runs first; can kill Method A)
- **Data:** 512 GSM8K training prompts; every other one asks in SVAMP's wording. Rollouts at
  N=8. Held-out math: the next 512 GSM8K rows.
- **Arms** (all from the same initialization; two seeds each, same order):
  - base
  - A0: easy → shortest correct full reply; hard → median correct
  - A1: as A0, but easy → the 1st verified cut, ≥7/8 fresh
  - Training: 1 epoch, r=16, α=32, LR 1e-4, effective batch 16 → 32 updates.
- **Evaluation:** natural generation, 2 samples each.
  - Held-out math, via `experiments.rollout`.
  - `questions_dev`: 120 each of SVAMP / BFCL (40 per subset) / IFEval / MBPP, via
    `evaluate.py --smoke`, compared with `compare.py`.
- **Primary metric:** held-out math mean total-token reduction, A1 vs A0, wrong and truncated
  replies included.
- **Kill rule:** paired-bootstrap 95% CI. Kill this configuration if the *upper* bound on savings
  is < 10%, or the *upper* bound on accuracy change is < −1 pt on any domain. That applies to
  A1 vs A0, and to A1 vs base cross-domain.
- **Also report:**
  - strict vs lenient math accuracy and extraction errors (format damage)
  - stray `Final answer:` lines in BFCL/IFEval
  - BFCL parse failures, with relevance and irrelevance separately
- **Predictions, written before running:**
  - The reviewer: math −15% tokens, −0.5 pt; cross-domain −5% geo-mean, −0.5 pt.
  - Mine: math −25% tokens, −0.5 pt; cross-domain −8%, ±0.

## 2.3 Pilot results (2026-10-27; rented RTX 4090, ~1h45m, ~$1.2)
Run with `experiments/pilot.sh` on vast.ai and read with `python -m experiments.analyze outputs/vast/pilot outputs/vast/dev`.
The dev runs were regraded locally under bwrap: the remote had no bwrap, and MBPP failed to grade there.

- **Data:** 442 of 512 prompts had a correct, properly ended reply, giving 27 updates rather than 32.
  Searched cuts: the first verified cut keeps 55% of tokens; the first passed cut, 43%.
- **Held-out math (512 GSM8K):**

  | arm | tokens | strict acc | truncated |
  |---|---|---|---|
  | base | 1643 | 52.5% | 14.5% |
  | A0 | 1492 | 62.7% | 13.6% |
  | A1 | 1359 | 63.8% | 12.6% |

  - **A1 vs A0: −6.1…−11.8% tokens, accuracy [−1.0, +3.0] pt → not killed, only just.**
  - Self-distillation alone (A0) adds +10 pt strict accuracy. About 3 pt of that is format.
- **Dev slice (120 per benchmark × 2 samples × 2 seeds):**
  - A1 vs base: SVAMP −22% tokens, BFCL −5%, IFEval +7%, MBPP +5%.
    Macro −4.4% tokens, +0.0 pt; no domain's upper bound is below −1 pt.
  - A1 vs A0: macro −0.3% tokens. **The cuts did not transfer beyond math;** MBPP got 11% longer.
  - No stray `Final answer:` lines. BFCL parse errors went 14 → 17 (noise).
- **Predictions vs outcome:** math −9% / +1.1 pt; cross-domain −0.3% / −0.5 pt.
  Both of us were too optimistic, and the reviewer was closer.
- **Where the tokens are:**
  - On held-out math, truncated replies hold 36–38% of tokens in every arm.
    97% of them are still inside `<think>` at the cap, and they are paraphrased re-derivation, not verbatim loops: the median share of repeated 20-grams is 10%.
    Neither arm touched them. A1 shortened only easy prompts: 733 → 616 tokens vs A0.
  - On dev, wrong replies hold 78% of MBPP tokens and 49% of IFEval's.
    Truncated replies alone hold 31% of MBPP tokens (8.8% of replies at the 8192 cap) and 20% of IFEval's.
- **Implications:**
  1. The data must be multi-domain (Phase 1); math-only cuts do not move code or instruction following.
  2. The biggest lever is long replies that fail. Prefix search can be extended to truncated and wrong replies on hard prompts ("rescue cuts": a cut that then answers correctly ≥7/8 times).
     Otherwise, RL must penalise running into the cap.

## 2.4 Preregistered pilot 2: multi-domain, easy cuts vs rescue cuts
This follows the fourth review round; the design is the reviewer's reduced version.
- **Data:** `experiments/data.py --per-domain 256 --name pilot2` gives 1024 prompts: 256 math, 256 code, 256 IF, and 179 ToolACE + 77 irrelevance calls. Rollouts at N=8.
  - Fixes from round 4:
    - held-out GSM8K decontamination
    - cross-domain dedupe
    - code tests must reject a no-op, and must finish (completion nonce)
    - IF rows whose arguments the checker would replace are dropped
    - abstention must be a non-empty reply naming no offered function
- **Arms** (identical cohort, order and updates; two seeds each; 0/8 prompts excluded from all):
  - B0: easy → shortest correct; hard → median correct.
  - E: B0, but easy prompts use their nominated cut when it passes the recheck (≥7/8 fresh).
  - B1: E, plus hard prompts (pass rate ≤ 0.5) use a rescue cut. That cut comes from the first failed reply: ≤4 interior cuts, K=2 screening, one nomination, one fresh recheck. It must have an answer no longer than the median's answer and be shorter than the median overall.
- **Evaluation:** natural generation on held-out math and the dev slice. Base runs are reused from pilot 1. Paired prompt-cluster 95% intervals, wrong and capped replies included.
  Also report capped-token mass on the base-defined hard cohort (base ≤1/2 correct).
- **Kill rules:**
  - Rescue is killed if the upper bound of the dev macro savings for B1 vs E is below 5%.
  - B1 is killed if any domain's accuracy upper bound is below −1 pt against base, B0 or E.
  - Advance only when the lower bounds clear those margins; otherwise the result is inconclusive.
- **Predictions, written before running** (dev slice, B1 vs base):
  - The reviewer: −12% geo-mean tokens, +1.0 pt macro accuracy. Its 80% ranges are −25…+3% and −2…+4 pt.
  - Mine: −15% tokens, −0.5 pt. E vs base −9%. Rescue (B1 vs E) −5% macro, mostly from MBPP and IFEval capped mass.
- **Budget:** ~3–3.5 h on a 4090, ~$1.6–1.8.

## 2.5 Pilot 2 results (2026-10-27; rented RTX 4090, ~4.5 h, $2.12)
Run with `experiments/pilot2.sh` and read with `python -m experiments.analyze outputs/vast/pilot2 outputs/vast/dev --arms B0 E B1`. MBPP was regraded locally under bwrap.
Two grader crashes cost ~1.4 h:
- missing NLTK punkt after the rollouts
- an Ellipsis argument in a call during the prefix search

The self-check also found that code would have been graded wrong without bwrap. All three are fixed in experiments/verify.py, and pilot2.sh now runs the self-check first.

- **Data:**
  - Base pass rates at N=8: math 61%, IF 39%, code 49%, ToolACE 59%, irrelevance 88%. 767 of 1024 prompts were usable.
  - Easy prompts with a verified cut: 463 of 530. Hard prompts with a verified rescue cut: 71 of 237.
  - Mean target tokens, B0 → E → B1:

    | domain | B0 | E | B1 |
    |---|---|---|---|
    | math | 1045 | 961 | 764 |
    | IF | 971 | 912 | 807 |
    | code | 1564 | 1338 | 1328 |
    | calls | 161 | 112 | 105 |
    | irrelevance | 211 | 70 | 57 |
- **Held-out math (512 GSM8K):**

  | arm | tokens | strict | truncated |
  |---|---|---|---|
  | base | 1643 | 52.5% | 14.5% |
  | B0 | 1453 | 62.2% | 12.1% |
  | E | 1418 | 60.6% | 10.9% |
  | B1 | 1457 | 60.1% | 12.0% |

  - B1 vs E: tokens [−5.6%, 0.0%], accuracy [−2.4, +1.3] pt. Rescue cuts made math targets 20% shorter, yet the model got no shorter.
- **Dev slice, vs base (2 seeds × 2 samples):**

  | arm | macro tokens saved | macro accuracy | BFCL | IFEval | MBPP | SVAMP |
  |---|---|---|---|---|---|---|
  | B0 | +2.7% [−2.7, +7.6] | +0.3 [−1.5, +2.1] | +8% | −5% | +4% | +3% |
  | E | **+48.1% [+43.8, +52.5]** | −0.9 [−3.2, +1.5] | +79% | +2% | +58% | +14% |
  | B1 | **+50.4% [+46.0, +54.6]** | −0.9 [−3.2, +1.4] | +80% | +12% | +61% | +12% |

  - Per seed (geo-mean): E saved 45% and 51%, B1 47% and 54%.
  - BFCL parse errors: base 14, B0 10, E 6, B1 3. No stray `Final answer:` lines; truncation 3.4% (base), 3.3% (E), 2.4% (B1).
- **Verdicts (§2.4 rules):**
  - Rescue: B1 vs E macro savings +4.4% [−1.0, +9.8] → **inconclusive**.
  - B1: worst domain lower bound −7.7 pt (MBPP vs B0); worst upper bound −0.0 (held-out math vs B0) → **inconclusive**.
- **Predictions vs outcome** (B1 vs base on dev):
  - the reviewer −12% / +1.0 pt; mine −15% / −0.5 pt; actual **−50% / −0.9 pt**.
  - E vs base: I predicted −9%; it was −48%.
  - Rescue: I predicted −5%; it was −4.4%, mostly IFEval (+10%) and MBPP (+7%), as I expected.
- **Mechanism:** easy-prompt cuts in code and calls teach a short-thinking mode. The thought restates the task in one sentence, then the model answers:
  - BFCL thinking: median 130–170 → ~22 tokens.
  - MBPP thinking: median 1058 → 56 tokens. The mean only falls 2254 → 973, so the long tail of wrong and capped replies is untouched: 40% of hard-cohort tokens are still capped.
  - SVAMP: −11…−18%. IFEval: ~0.
  - Shortest-correct replies (B0) do not teach this mode. Only the forced early `</think>` does.
- **Implications:**
  1. E carries the result. Rescue adds about 4% and may cost math accuracy (B1 vs B0 held-out [−4.3, −0.0] pt). E is the default; B1 stays an option to retest at scale.
  2. Remaining mass: the MBPP long tail, SVAMP/math (only ~12% saved), and IFEval (none). These need either more math/IF cuts or RL that penalises the cap.
  3. The dev slice is 120 prompts per benchmark. The effect must be confirmed on the full evaluation before anything else is built on it.
  4. Harness note: `evaluate.py --regrade` rewrites results.json with `adapter: null` unless `--adapter` is passed again.
- **Artifact checks:**
  - Every arm graded every reply: 0 ungraded, 0 grading errors.
  - The fifth review round (cut short by a usage limit) confirmed two things: the macro is the specified geometric mean, and base reuse is paired per prompt with no double counting.
  - Accuracy erodes in IFEval (E −2.9 pt, mean of seeds) and MBPP (−1.8 pt). On the prompts where E's MBPP thought is short (<200 tokens), E scores 48–49% and base 53–55%. E still thinks long mostly on prompts base solves 28–30% of the time.
- **Merge:**
  - `python -m experiments.merge outputs/vast/pilot2/adapters/E_s1 outputs/merged/E_s1` writes bf16 safetensors.
  - vLLM and transformers generate identical greedy text from it.
  - Against the adapter: same top-1 token at 99.8% of 2,140 positions, mean |logit diff| 0.018 (bf16 rounding).
  - Final numbers should still be measured on the merged checkpoint, since that is what gets submitted.

## 2.6 A stopping "harness" inside the model? (2026-10-28, local)
**Where E's dev tokens are (E_s1):**
- BFCL: 40 tokens per reply against base 204. Near the floor.
- MBPP: 869 against 2301; 75% of them are in wrong replies.
- SVAMP: 587 against 717. **About half of each correct thought comes after the final answer first appears** (base 52%, E 49%), which matches the literature's 41–52%.
- IFEval: 639 against 680, half of it answer.

In the geometric mean, SVAMP and IFEval now cost as much as everything else.

**Where the stop decision is made:**
- At the end of a sentence, Qwen3 either ends the line (`.\n`), after which `</think>` follows with p ≈ 1.00, or ends the paragraph (`.\n\n`) and keeps thinking. At natural stops, P(line end) = 0.99.
- At paragraph breaks it continued past, P(line end) ≈ 0.000 and P(`</think>` directly) ≈ 1e-24.
- So a probe baked into the `</think>` row of the output layer would have to beat a 1e-24 prior. Baked into the newline rows, it would also change newlines inside answers, which IFEval's paragraph checks grade. **Baking a linear probe into the output layer is fragile; dropped.**

**Does the hidden state know?** `python -m experiments.probe outputs/vast/pilot2 outputs/merged/E_s1`:
- Setup: 2,700 interior paragraph breaks from 600 replies. Label: the forced answer from that cut passed (K=2). 5-fold cross-validation, folds grouped by prompt.

  | predictor (AUC) | all | math | IF | code |
  |---|---|---|---|---|
  | the model's own line-end preference | 0.54 | 0.55 | 0.49 | 0.50 |
  | length so far + task (known online) | 0.65 | 0.70 | 0.42 | 0.44 |
  | linear probe on the final hidden state | **0.76** | **0.81** | **0.60** | **0.72** |

- The hidden state carries real sufficiency signal that the model's stopping ignores. This agrees with "Reasoning Models Know When They're Right" (arXiv 2504.05419), where probe-based exit saved 24% of tokens at no loss in accuracy.
- The way to put it inside the weights is fine-tuning on better stop points: E already learns from verified cuts.

**First-answer cuts:** `prefix.py --first-answer`.
- On the training replies, the answer first appears at 62% of the thought, while E's math targets stop at 78%.
- For each math prompt, the search takes the correct reply that reaches the answer earliest. It cuts at the paragraph break after it (and at earlier grid points), with the same 7/8 recheck.
- E2 = E with these cuts where they are shorter.
- This follows "Do NOT Think That Much for 2+3=?" (ICML 2025), which trained on first-correct-solution truncations.
- **E2 result (seed 1, local dev run, 20 min):**
  - Of 224 math prompts, 126 got a verified first-answer cut. Math targets went 961 → 617 tokens (−36%).
  - SVAMP did not move: −2.8% tokens vs E_s1 [−19.8, +11.2]. 48% of correct thoughts still come after the answer first appears, against 49% for E. Macro +6.3% [−6.2, +17.4], accuracy 0.0 pt.
  - MBPP moved +28% [−10, +51] with identical code targets. Single-seed MBPP differences of this size are noise.
  - **Shorter math targets do not teach stopping.** Rescue cuts behaved the same way on held-out math in pilot 2.
- **Why, I think:** the stop is one token per reply, the line end before `</think>`. A 600-token math target spends 1/600 of its loss on it. Across all targets that is 767 stop decisions against ~15k paragraph breaks where the reply goes on. Calls and code stop after one sentence, an easy, consistent pattern; math has to stop at a content-dependent point.
  - `sft.py --stop-weight W` multiplies the loss on that token.
- **Queued (local, seed 1):**
  - E4 = E2 + answer slack 1.5 (IF/code cuts whose answer is up to 1.5× the fallback's) + `--hard` cuts on hard prompts' correct replies. Hard prompts hold 57–76% of target tokens and were never cut.
  - E5 = E4 data with `--stop-weight 20`.
- **Results (seed 1, dev slice, vs base):**

  | arm | macro saved | macro acc | BFCL | IFEval | MBPP | SVAMP |
  |---|---|---|---|---|---|---|
  | E_s1 | 51.2% | −0.7 | +80% / +1.3 | +6% / −1.2 | +62% / −2.9 | +18% / 0.0 |
  | E4_s1 | **59.2% [55.2, 63.3]** | **−1.6 [−4.3, +1.0]** | +80% / +2.1 | +17% / −2.9 | +81% / −4.6 | +13% / −0.8 |
  | E5_s1 | 86.1% | **−17.1** | +83% / −2.9 | +44% / −1.2 | +96% / −8.8 | +89% / −55.4 |

  - E4: the hard-prompt search verified cuts for 59 of 161 prompts. Code targets went 1213 → 868 tokens, IF 845 → 719.
  - E4 vs E_s1: +16.4% [+4.6, +26.3], mostly MBPP and IFEval. SVAMP is still unchanged (47% of thought after the answer).
  - E5: the stop weight is a real lever, but weighting every task collapsed the model into "restate the task, stop". Median thinking was 19–48 tokens in every domain, and SVAMP answers became guesses.
  - The weight amplified calls' and code's one-sentence stops into math. Next: `--stop-tasks math` with weight 5 (E6).
  - **E6** (math-only stop weight 5): macro 66.2% saved, −6.3 pt.
    - SVAMP: 62% saved at −22.1 pt; 20% of each correct thought after the answer (E4: 47%).
    - Against E4: +17% savings for −4.7 pt, i.e. 0.67 pt per 1%. That is worse than the scoring rule's 0.2, so E4 stays best.
    - 77 of 86 wrong SVAMP replies stop before the correct number appears: the model restates the problem and stops.
    - It is not the data: only 13 of 224 E4 math targets stop before the answer.
    - The weight raises the urge to stop, and the "restate, stop" habit learned from calls and code is the cheapest way to satisfy it. The precise condition "the answer is computed" is not learned.
  - **E7** (math-only stop weight 2): macro 61.8% [57.6, 65.9], −1.9 pt.
    - SVAMP: 34% saved [24, 44] at **−5.0 pt [−9.6, −0.4]**; against E4, +24.7% at −4.2 pt [−8.8, 0.0].
    - Charged to SVAMP alone, that is about +2.8% macro savings for −1.0 pt macro accuracy, i.e. ~0.37 pt per 1%: worse than the 0.2 rule.
    - E7's better MBPP and IFEval accuracy against E4 is within single-seed noise.
- **Verdict:**
  - **E4 is the candidate.**
  - The stop weight trades SVAMP accuracy for tokens at a poor rate across weights 2, 5 and 20.
  - Shorter math targets alone do nothing.
  - SVAMP's post-answer re-checking stays unsolved by SFT. A remaining route is RL with a length penalty, which rewards stopping only when the answer is right.

## 2.7 More local tests (2026-10-28)
**IFEval's tokens are answer loops, not thinking.**
- E4's IFEval: 568 tokens per reply, of which 237 thinking (median 90) and 330 answer. 13 replies hit the 4096 cap.
- 11 of those 13 loop *in the answer*, repeating a sentence until the cap. Base has 5 such loops, E_s1 10, E4 11: shorter planning, more degenerate answers.
- The loops hold ~30% of E4's IFEval tokens, and all are wrong.
- They cluster on wrap-in-quotes (5 of 11), capital-word counts, keyword counts and paragraph counts.
- Pilot 2 trained on 256 IF prompts (15 with quotes). The full training set has 2,000 (138 with quotes).
- Without the loops, IFEval would save ~40% instead of 17%, and the macro would reach ~63%.

**Queued, unattended:**
- `experiments/sweep.sh` (all local arms, resumable):
  - E4_s0: seed noise
  - E8: 2 epochs
  - E9: answer slack 2.0
  - E10, round 2: rollouts from E4 itself, cut searches on them, and the shortest verified target per prompt across both rounds
- `experiments/scale.sh` (pilot 3): 1,024 fresh prompts from `multi_train` (320 math, 384 IF, 256 code, 64 calls), the same pipeline, then E11 = pilot 2's E4 targets plus pilot 3's.

**Sweep results (dev slice, vs base):**

| arm | macro saved | macro acc | BFCL | IFEval | MBPP | SVAMP | IF answer loops |
|---|---|---|---|---|---|---|---|
| E4_s1 | 59.2% | −1.6 | +80/+2.1 | +17/−2.9 | +81/−4.6 | +13/−0.8 | 11 |
| E4_s0 | 50.3% [46.1, 54.9] | −0.8 | +78/+0.8 | +5/+2.5 | +67/−5.4 | +12/−1.3 | 13 |
| E8_s1 (2 epochs) | 50.5% | −2.8 | +75/−1.7 | +11/+0.4 | +65/−2.9 | +22/−7.1 | 9 |
| E9_s1 (slack 2.0) | **61.0% [56.4, 65.7]** | **−0.4** | +80/+1.7 | +16/−0.8 | +84/−3.3 | +12/+0.8 | 11 |

- **Training seed alone moves E4 by 9 points** (50% vs 59%), mostly through MBPP and IFEval. Single-seed differences under ~10 points are not evidence.
- The response: a second seed for each candidate, and a uniform "soup" of the two. `merge.py A B out` averages their updates into one stock checkpoint.
- Two epochs: no better on tokens, and worse on SVAMP accuracy. Dropped.
- Slack 2.0 (E9) is at least as good as 1.5.
- Round 2's LoRA rollouts ran out of GPU memory at 0.7 next to the desktop; they rerun at 0.6.
- **Queued after pilot 3:**
  - E9_s0 and E9_soup.
  - E12 = pilot 2 + pilot 3 targets with slack 2.0: two seeds and their soup.
  - E4_soup.
  - Round 2 (E10).

## 3. Phases

### Phase 0 — Environment and baseline (day 1; ~$1)
- Free disk to ≥40 GB.
  - `uv venv && uv pip install -r requirements.txt`: vLLM plus torch is about 10 GB.
- Local dev evals only:
  - The display holds 2.3 GB, so `gpu_memory_utilization=0.85` can't start. Pass a lower
    value through a local, uncommitted override.
  - Use the same setting for the base and candidate runs. Never use it for reported numbers.
- Rent an RTX 4090 (≈$0.34–0.69/h on RunPod/Vast):
  - `python evaluate.py --out runs/base --smoke`, then the full `runs/base` (<2 h).
  - Archive `runs/base`; it is the reference for every comparison.
- Analyse `runs/base/records.jsonl`: tokens per benchmark, thinking share, truncations,
  hedging markers, BFCL irrelevance errors.
- **Gate:** the baseline matches the README's magnitudes. Base accuracy and tokens are recorded.
- In the same session, verify the Method B checkpoint loads in vLLM and gives the same greedy
  output as HF. If not, drop B early.

### Phase 1 — Data and verifiers (days 2–3; local, CPU)
~2,000 train and 100 validation prompts per domain. Split by problem/API family *before*
generating anything.

| Domain | Sources | Prompt format | Verifier |
|---|---|---|---|
| Math | GSM8K train, Skywork-OR1 easy (`prepare_data.py`) | half SVAMP-style instruction, half the prepare_data one | `graders.grade_numeric` (strict, *not* `rewards.py`) |
| Function calls | `Team-ACE/ToolACE`, `Salesforce/xlam-function-calling-60k` (gated), `MadeAgents/xlam-irrelevance-7.5k` (~30% of the mix) | `benchmarks.bfcl_system_prompt(functions)` + user turn | `graders.decode_calls` + exact name and args match; irrelevance = no parseable call, prose or `[]` |
| Code | `likaixin/TACO-verified` (MIT), `KodCode/KodCode-Light-RL-10K` (NC) — function-style with asserts only | `MBPP_INSTRUCTION` + name reminder | the repo sandbox (bwrap), one code block, exact function name |
| Instruction following | `allenai/IF_multi_constraints_upto5`, keeping rows whose IDs exist in IFEval's registry | as given | the repo's vendored IFEval verifiers |

- Decontaminate: drop any prompt with a 13-gram overlap with `questions/questions.jsonl`.
  Never use the MBPP train split, BFCL data, SVAMP/ASDiv or IFEval prompts.
- Write each domain's builder + verifier with one assert-based self-check: known-good and
  known-bad replies.

### Phase 2 — Rollouts and prefix targets (rented 4090, ~2–3 h, ~$2)
- vLLM at the eval sampling (T 0.6, top-p 0.95, top-k 20); caps 4096 / 8192 for code; N=8.
- Store token IDs, grade them, and record each prompt's pass rate. Budget ≈ 8k prompts × 8 ×
  ~600 tokens ≈ 40M tokens.
- Prefix search on the shortest correct reply of each easy prompt:
  - Boundaries are sentences for function calls, paragraphs elsewhere.
  - Force `</think>` and sample K=2; the earliest cut where both pass wins.
  - Where there is no verifier signal, require agreement with the full reply's answer.
  - Keep a cut only if what it removes is verification ("Wait / let me check / double-check"),
    not new computation.

### Phase 3 — Method A: SFT (local 4050 is enough; ~30 min/epoch)
- LoRA r=16, α=32, all linear layers, no embedding/lm_head training (tied).
- bf16, gradient checkpointing, micro-batch 1 × accumulation 16, Liger fused CE.
- Loss on the completion only; LR 1e-4; 1–2 epochs.
- Train on the exact sampled token IDs: no re-templating, `<think>` at token 0, EOS kept.

| Run | Targets | Purpose |
|---|---|---|
| A0 | shortest correct full reply (hard prompts: median) | control |
| A1 | A0 + cut at 1st sufficient prefix | max compression |
| A2 | A0 + cut at 2nd sufficient prefix | First-Try-Matters ablation |
| A3 | A1 with 25% full-reply replay | forgetting / hedging guard |
| A-math | best of the above, math data only | does transfer alone suffice? |
| A-iter | round 2: resample from the best A, rebuild targets | second curve point |

- Dev loop: local vLLM, `--samples 2`, all benchmarks except MBPP, plus MBPP on 100 questions.
  Track hedging-marker rate and format errors per benchmark.
- **Gate:** the best A saves ≥25% on dev with no benchmark below −1 pt. Otherwise go back to
  data/cut rules before trying B or C.

### Phase 4 — Method B: baked steering (local; ~1 day)
- Vector: mean last-token residual of verification paragraphs minus computation paragraphs,
  from Phase 2 replies. Also try the negative of a backtracking direction (Venhoff et al.).
- Sweep layers {8, 12, 16, 20} × strength {0.5, 1, 2, 4}. Include a random-vector control of
  equal norm.
- Bake the best into `v_proj.bias`. Ship full weights; the config changes, so a LoRA can't
  carry it.
- Then stack: merge the best A, add the bias, and re-sweep the strength.

### Phase 5 — Method C: RL polish (optional; rented L40S/A100, 4–6 h, ~$5)
- TRL GRPO, starting from the TRL Qwen3-0.6B rank-1 LoRA config; vLLM colocated in sleep mode.
- N=8–16, easy prompts from all four domains, on-policy.
- Reward = correct × 1[len ≤ L_T]. L_T = 0.8 × A's median correct length, per domain.
  Penalize only when the pass rate is 1.0. Wrong replies stay as negatives.
- Stop at the step before length collapses. Watch entropy and accuracy on dev every 25 steps.

### Phase 6 — Final evaluation and submission (rented, ~2 h per checkpoint)
- Full `evaluate.py` on 3–4 checkpoints spanning the curve, e.g. A0, best A, A+B, A+C.
  Then run `compare.py runs/base runs/X`.
- Choose the best: maximum tokens saved such that Δacc ≥ −0.2 × saved% and no single benchmark's
  accuracy CI lies entirely below −2 pt.
- Package:
  - `results.json` per checkpoint; the best at the root, the rest in `other-checkpoints/`.
  - LoRA adapters are small, so the zip route works. Merged or steered weights (~1.2 GB) exceed
    the 500 MB zip, so use HF + email.
- Write IDEA.md: motivation, method, the curve, ablations (cut point, replay, math-only,
  random-vector control), negative results, and hardware (RTX 4050 6 GB + rented hours).
- Submit `git bundle create <first>-<last>.bundle --all`.

## 4. Risks

| Risk | Early signal | Mitigation |
|---|---|---|
| Accuracy drop from losing hedging / first-try quality | hedging rate falls faster than length; MBPP/IFEval dips | A2/A3 variants, hard prompts stay long, KL or replay |
| Output format drift (SVAMP line, BFCL syntax, one code block) | parse errors in dev records | strict eval graders as verifiers; per-domain format checks |
| Model stops thinking entirely | think tokens < 10 on dev | minimum one sentence in targets; reject empty `<think>` |
| Steering checkpoint differs in vLLM | greedy mismatch in Phase 0 | drop B; keep A/C as adapters |
| Contamination accusation | — | 13-gram dedupe, documented sources, no benchmark-derived sets |
| Disk / VRAM limits | — | rent for rollouts and final evals; adapters only on disk |
| Eval nondeterminism | — | identical engine settings for base and candidate; paired CIs |

## 5. Budget
- Rented GPU: ~10–15 h ≈ **$5–10** (4090 community, RunPod/Vast).
- Calendar: ~8–10 working days part-time.
  - Phase 0–1: 3 days. Phase 2–3: 3 days. Phase 4: 1 day. Phase 5: 1–2 days (optional).
    Phase 6: 1 day.

## 2.8 Full evaluation (2026-10-28, rented RTX 4090, instance 58091257)
`experiments/remote.sh`, then `finals.sh`:
- pilot 3's rollouts, cut searches and E11
- E9_s0
- full evals of base and E9_s1

The E9 soup's parity check stopped the sweep. It failed on a 0.007-logit tie at token 4; `merge.py` now judges the logit gap alone. finals.sh then ran as designed.
MBPP graded fully on the instance (0 ungraded) once `OPENBLAS_NUM_THREADS=1` was set; `remote.sh` explains why.

**E9_s1, merged (`outputs/merged/E9_s1`), against base: 2,759 questions × 8 samples (`outputs/vast/runs/`):**

| benchmark | tokens saved | accuracy |
|---|---|---|
| BFCL irrelevance | +85.7% [84.5, 86.8] | +4.0 [+1.0, +6.8] |
| BFCL multiple | +79.7% [78.3, 81.1] | −5.4 [−9.8, −1.1] |
| BFCL simple_python | +75.2% [74.1, 76.4] | −0.5 [−2.9, +2.1] |
| IFEval | +27.4% [23.6, 31.3] | −0.5 [−2.2, +1.1] |
| MBPP | +81.6% [78.5, 84.3] | −5.9 [−8.7, −3.1] |
| SVAMP | +16.6% [14.6, 18.7] | −1.5 [−2.4, −0.6] |
| **average** | **+61.1% [59.5, 62.8]** | **−2.1 [−3.0, −1.1]** |

- The dev slice predicted 61.0% at −0.4 pt. Tokens held; accuracy came out 1.7 pt worse, mostly MBPP (dev −3.3) and BFCL multiple.
- That is 0.034 pt lost per 1% saved, against the "good" threshold of 0.2.
- **Caveat:** base was loaded by Hub id and E9_s1 from a local path. compare.py measured that alone at ~6% of SVAMP tokens. `finals2.sh` rescores base from a local copy (`runs/base_local`).

**New dev arms:**
- E9_s0: 54.8%, −1.5 pt.
- E11_s1 (pilot 2 + 3, slack 1.5, 1,502 rows): 59.3%, −1.7 pt.
  - IFEval answer loops fell to 4, from 10–13: more IF data fixed them, as expected.
  - SVAMP went +27% at −7.1 pt: more math cuts make SVAMP stop too early.
- Pilot 3 searches:
  - easy: 284 of 480 cuts verified and used
  - first-answer: 157 of 276
  - hard: 66 of 162

**All local arms and soups on the dev slice (vs base; macro tokens saved / accuracy):**

| arm | macro | BFCL | IFEval | MBPP | SVAMP | IF loops |
|---|---|---|---|---|---|---|
| E4_s1 | 59.2% / −1.6 | +80/+2.1 | +17/−2.9 | +81/−4.6 | +13/−0.8 | 11 |
| E4_s0 | 50.3% / −0.8 | +78/+0.8 | +5/+2.5 | +67/−5.4 | +12/−1.3 | 13 |
| E4_soup | 48.6% / −1.0 | +77/+2.1 | +0/−3.7 | +65/−3.3 | +13/+0.8 | 13 |
| **E9_s1** | **61.0% / −0.4** | +80/+1.7 | +16/−0.8 | +84/−3.3 | +12/+0.8 | 11 |
| E9_s0 | 54.8% / −1.5 | +78/+2.9 | +17/−1.2 | +75/−3.7 | +9/−3.8 | 10 |
| E9_soup | 53.7% / −0.6 | +78/+2.1 | +11/−1.2 | +74/−1.7 | +11/−1.7 | 9 |
| E11_s1 | 59.3% / −1.7 | +80/+2.9 | +19/+0.8 | +77/−3.3 | +27/−7.1 | 4 |
| E12_s1 | 61.5% / −2.6 | +80/+2.1 | +10/−1.2 | +82/−4.2 | +31/−7.1 | 13 |
| E12_s0 | 53.0% / −2.9 | +81/−4.6 | +4/+1.3 | +64/−4.2 | +27/−4.2 | 12 |
| E12_soup | 52.4% / −2.2 | +80/+0.0 | +12/−2.9 | +62/−1.3 | +22/−4.6 | 8 |

- **Soups** land near the weaker seed's savings, with slightly better accuracy. Averaging two LoRA updates halves each one's push toward short thinking more than it cancels noise.
- **Doubled data (E11/E12)** pushes SVAMP to 22–31% saved, but at −4 to −7 pt. More first-answer math cuts make SVAMP stop early. IF loops fell only with slack 1.5 (E11: 4); E12 does not show it consistently.
- **E9_s1 stays the candidate.** It is best on dev, and its full evaluation (§2.8) holds at 61.1%.
- The instance was stopped from vast's side right after this sweep. A queued restart came back at 21:00, and the results were rescued: 66 files, checksum-verified.

**Final like-for-like comparison** (`python compare.py outputs/vast/runs/base_local outputs/vast/runs/E9_s1`): both models are loaded from local folders, as compare.py asks.
- **E9_s1: 61.3% tokens saved [59.7, 62.9], accuracy −1.75 pt [−2.77, −0.80].**
- Per benchmark:

  | benchmark | tokens saved | accuracy |
  |---|---|---|
  | BFCL irrelevance | 85.7% | +4.7 |
  | BFCL multiple | 79.9% | −5.2 |
  | BFCL simple | 75.0% | +0.1 |
  | IFEval | 28.1% | −0.5 |
  | MBPP | 81.8% | −5.4 |
  | SVAMP | 16.2% | −1.4 |

- That is 0.029 pt lost per 1% saved; the README's "good" bar is more than 20% saved at no more than 0.2 pt per 1%.
- Base from the Hub id vs from the local copy: −0.3% tokens [−1.5, +0.8], so the loading path did not matter for this pair.

**Length/accuracy curve, full evaluation** (`experiments/finals3.sh`, 2026-10-29; every checkpoint merged, against `runs/base_local`):

| checkpoint | tokens saved | accuracy | BFCL irr/mult/simple | IFEval | MBPP | SVAMP |
|---|---|---|---|---|---|---|
| E_s1 (pilot 2) | 50.8% [49.4, 52.2] | −0.97 [−1.88, −0.14] | +85/+80/+74 · +5.0/−2.8/+0.4 | +22 · 0.0 | +60 · −4.8 | +12 · 0.0 |
| **E9_s1** | **61.3% [59.7, 62.9]** | **−1.75 [−2.77, −0.80]** | +86/+80/+75 · +4.7/−5.2/+0.1 | +28 · −0.5 | +82 · −5.4 | +16 · −1.4 |
| E7_s1 (stop weight 2) | 60.5% [59.1, 62.0] | −2.10 [−3.09, −1.14] | +86/+80/+75 · +4.4/−4.4/+0.5 | +27 · −0.2 | +79 · −5.6 | +22 · −3.1 |
| E6_s1 (stop weight 5) | 64.7% [63.3, 66.1] | −5.59 [−6.61, −4.58] | +86/+80/+75 · +3.9/−3.8/+0.9 | +27 · −0.7 | +80 · −5.7 | +49 · −16.7 |

- E → E9: +10.5 points of savings for −0.8 pt (0.07 pt per 1%).
- E9 → E6: +3.4 points for −3.8 pt (1.1 pt per 1%). The curve bends sharply after E9, and almost all of E6's loss is SVAMP.
- E7 is dominated by E9: slightly fewer tokens saved, and more accuracy lost.
- All four pass the README's bar (more than 20% saved, at most 0.2 pt per 1%). E9 is the best checkpoint; E and E6 bracket it for `other-checkpoints/`.
- E7's and E6's IFEval at first failed to grade: punkt was missing on a fresh instance that only ran evals. They were regraded on the same instance from the saved replies, and `vast.sh push` now always fetches punkt.

## 2.9 Pre-submission audit and the last candidates (2026-11-04)
**Checks already done:**
- Upstream has no new commits. The only tracked-code change is `evaluate.py`'s two optional env overrides (defaults unchanged). `pytest tests`: 90 passed. Verifier self-check passes.
- **Selection on the dev slice did not inflate the score.** The dev slice is 480 of the evaluation's own questions, used to choose arms and seeds, never for training. On the 2,279 questions it never touched, E9_s1 scores **61.2% [59.2, 63.2], −1.61 pt [−2.70, −0.48]**; on the dev slice itself 61.5%, −2.47 pt. E: 51.2%, −0.78. E7: 60.8%, −2.05. E6: 65.2%, −5.39.
- **BFCL multiple's −5.2 pt is over-abstention.** "Wrong number of calls" went from 1.2% to 11.7%: E9 answers `[]` on 9.7% of replies (base 0.4%), and 16.9% after a filler thought vs 7.7% after a real one. The same habit gains +4.7 pt on irrelevance, so pooled BFCL is about +0.2 pt.
- **MBPP's −5.4 pt is not cheap to fix.** "Tests fail" went from 39.7% to 52.4%; truncation went from 8.6% to 1.0%. On replies with thoughts under 100 tokens (85% of them), E9 scores 47.3% and base 53.2% on the same samples. E, with much longer code thinking, loses nearly the same (−4.8 pt), so moderately more thinking would not buy it back.

**Preregistered before any E13/E14 dev result** (dev slice, macro, vs base; E9's two seeds average 57.9%, −0.95 pt):
- Mine: E13 (mean of 2 seeds) 59%, −0.8 pt; IFEval savings +5 points over E9. E14_s1 58%, −0.6 pt: the filler rule gives back 1–3 points of savings on BFCL and recovers 1–3 pt on BFCL multiple.
- Decision rule:
  - Two-seed dev differences under ~4 points of savings or ~1 pt of accuracy are noise. A filler-free model is preferred on those terms, since it removes a rule-1 risk.
  - E13 or E14 replaces E9 for the final full eval if it has no filler thoughts, its macro savings are no more than 3 points below the comparable E9 figure, and its accuracy is no worse.
  - The final full eval runs through `--adapter` against the Hub-id base, so `results.json` matches the submitted file.

**OPSDC kill test** (`experiments/teacher_probe.py`): dropped unless a conciseness instruction cuts SVAMP tokens by >= 30% with accuracy within 2 pt of the same model without it.

**E13/E14 results (dev slice, vs base):**

| arm | macro | BFCL | IFEval | MBPP | SVAMP | IF loops | filler replies | BFCL multiple `[]` |
|---|---|---|---|---|---|---|---|---|
| E9_s1 | 61.0% / −0.4 | +80/+1.7 | +16/−0.8 | +84/−3.3 | +12/+0.8 | 11 | 47 | 10% |
| E9_s0 | 54.8% / −1.5 | +78/+2.9 | +17/−1.2 | +75/−3.7 | +9/−3.8 | 10 | 15 | 2% |
| E13_s1 | 52.4% / −3.0 | +75/+0.8 | +5/+0.8 | +71/−8.3 | +24/−5.4 | 8 | 0 | 8% |
| E13_s0 | 62.7% / −3.6 | +76/+1.3 | +11/+0.8 | +87/−6.2 | +33/−10.4 | 11 | 0 | 4% |
| E14_s1 | 58.9% / −1.6 | +73/+2.9 | +14/−4.6 | +84/−3.7 | +24/−0.8 | 11 | 0 | 6% |

- **Predictions:** E13 59% / −0.8 pt predicted, 57.6% / −3.3 pt actual. E14 58% / −0.6 pt predicted, 58.9% / −1.6 pt actual.
- **Verdict by the rule above:** E13 fails on accuracy. E14 passes on savings (−2.1 points) and strictly fails on accuracy (−1.2 pt), though IFEval and SVAMP moved with their training data unchanged, so much of that is seed noise.
- **What this refutes:** "more IF data fixes the loops" (E13 has 8–11; E11's 4 was noise), and "more math causes the SVAMP damage" (E13 has none, and SVAMP still fell 5–10 pt).
- **What it confirms:** the same recipe on one seed varies by more than the differences between recipes. Further SFT-data variants cannot be told apart on this slice.

**OPSDC kill test** (`experiments/teacher_probe.py`; dev slice, 120 prompts × 2 samples, with the instruction vs without):

| model | SVAMP tokens saved | SVAMP accuracy | IFEval tokens saved | IFEval accuracy |
|---|---|---|---|---|
| base | +47% [39.6, 53.4] | −2.5 [−6.7, +1.7] | +12% [−0.8, +24.3] | −10.0 [−16.7, −3.3] |
| E9 | +73% [66.0, 78.7] | −30.0 [−37.5, −22.5] | +35% [15.9, 48.6] | −1.7 [−7.9, +4.6] |

- **OPSDC itself is killed by the rule** (base misses by 0.5 pt, inside its interval). Not pursued.
- The base result prompts a post-hoc idea. On SVAMP, 47% for −2.5 pt beats every fine-tuning trade so far (E9 16% / −1.4, E7 22% / −3.1, E6 49% / −16.7). The replies still compute (218–282 tokens in the samples).
- **E15, preregistered before its rollouts** (`experiments/concise.py`): E9, but each math target becomes the median correct reply under the instruction (when at least half are correct, and it is shorter), trained on the plain prompt. The instruction only generates targets. Two seeds.
  - Prediction: macro 61% / −1.5 pt; SVAMP 35% / −3 pt.
  - Killed if mean SVAMP savings < 25% or SVAMP accuracy worse than −4 pt.
  - Replaces E9 only if it beats E9's two-seed mean (57.9%, −0.95 pt) by at least 3 points of savings, with accuracy no more than 1 pt worse.

**bwrap regrade** of base_local and E9_s1: MBPP accuracy identical to the rlimit grading (51.65%, 46.30%), and the same average (−1.75 pt).

**E15 results (dev slice, vs base):**

| arm | macro | BFCL | IFEval | MBPP | SVAMP | IF loops | filler |
|---|---|---|---|---|---|---|---|
| E15_s1 | 61.3% / −2.6 | +80/+1.7 | +22/−2.5 | +80/−3.7 | +28/−5.8 | 8 | 46 |
| E15_s0 | 53.4% / −1.0 | +78/+0.8 | +9/+1.3 | +66/−4.6 | +31/−1.7 | 9 | 7 |

- Only 42 of 224 math targets were replaced (mean length 606 → 534): most verified cuts were already shorter than a median reply under the instruction.
- Two-seed means: E15 57.3%, −1.82 pt; E9 57.9%, −0.94 pt. SVAMP 30% / −3.8 pt, against 10% / −1.5 pt.
- Predicted 61% / −1.5 pt macro and SVAMP 35% / −3 pt. **Not killed; does not replace E9** (needed +3 points with accuracy within 1 pt; got −0.6 points, −0.9 pt).
- It is the first SFT recipe to move SVAMP on both seeds without a collapse. Charged to SVAMP alone (+20 points there, −2.3 pt), that is about +2.5 points macro for −0.6 pt: 0.23 pt per 1%, right at the scoring rule's rate. So it extends the curve rather than improving it.

**Conclusion of the audit's experiments:** E9_s1 remains the candidate. E13, E14 and E15 all fail their preregistered rules, and recipe differences are now smaller than seed differences on this slice. No further SFT variant is planned.

**Final review.**
- E15 is compliant: the README allows prompted training-data generation, and `concise.py` does what it says.
- One semantic overlap: `Mbpp/604` with `Apps_7966_I`, `Algorithm_5677_I`, `Filter_87326_I`. It is a generic task, independently worded; base 8/8, E9 8/8; removing it moves the score from −1.751 to −1.755 pt. Disclosed in IDEA.md.
- No ToolACE/BFCL duplicates.
- Fixed in IDEA.md: reproduction steps (all four downloads, base run) and overclaims about noise, causality and the merge check.
- Its recommendation: E9_s1's adapter at the zip root; E_s1, E7_s1, E6_s1 under `other-checkpoints/`; one final `--adapter` evaluation against the Hub-id base so results.json matches the shipped file; then commit, bundle and submit. No further training.

## 2.10 RL on top of E9 (2026-11-05, preregistered before any step ran)
The user added $5 of GPU credit for me to use, which removes the budget reason for skipping RL. There is also a mechanistic case for it: every SFT failure above comes from having no negative signal. SFT shows only good replies, so "stop before computing" goes unpunished.

`experiments/rl.py`: from E9_s1's LoRA, 100 steps; each step takes 16 training prompts (6 math, 5 IF, 3 code, 2 calls; pilot 2 and 3, no benchmark data) × 8 samples with the evaluation's sampling.
- Reward: wrong or capped 0; correct `1 − 0.25 × min(length / the prompt's mean correct length, 2)`, so any correct reply beats any wrong one.
- Advantage is the reward minus the prompt's mean; one policy-gradient step per batch, learning rate 3e-5, gradient clip 1.0.
- Dev-slice score every 25 steps.

**Rules:**
- **Budget cap:** RL stops at 100 steps or $2.5 of spend, whichever comes first, keeping enough credit for a full evaluation.
- **Kill** if two checkpoints in a row have dev macro accuracy below −2.4 pt (E9_s1's −0.4 minus 2), or if by step 50 dev macro savings have not gained at least 1 point on E9_s1's 61.0%.
- **Replaces E9** only if the best checkpoint's full evaluation, by `--adapter` against the Hub-id base, beats E9's by at least 2 points of savings **and** gains at least 5 points of savings per accuracy point lost (the README's 0.2 pt per 1%). Accuracy gains count in its favour. Reported also on the questions outside the dev slice.
- **Prediction:** best checkpoint 65% saved, −2.0 pt on the full evaluation; SVAMP 30% saved. My 80% range for the gain over E9 is −2 to +6 points of savings.

**Final evaluation of the submitted file** (`experiments/finals4.sh`, `python compare.py outputs/vast/runs/base outputs/vast/runs/E9_adapter`): the E9_s1 LoRA on the Hub-id base, official settings.
- **63.2% [61.6, 64.7], −2.01 pt [−3.01, −1.03].** BFCL irrelevance 86.6 / +4.4, multiple 80.1 / −6.2, simple 75.8 / −0.5; IFEval 31.7 / +0.1; MBPP 83.6 / −5.8; SVAMP 17.5 / −1.9.
- Outside the dev slice: 63.1% [61.2, 64.9], −1.81 pt [−2.94, −0.69]. Capped IFEval counted wrong: −2.08 pt.
- The merged form against base from a local copy gave 61.3%, −1.75 pt, so the loading path moves savings by about 2 points here.
- Pooled BFCL is −0.5 pt on this run, not the +0.2 of the merged run.
- **This replaces E9's numbers in the rule above:** RL must beat 63.2%, −2.01 pt.

**RL v1 result, stopped at step 56** (`outputs/rl_v1/`, about $0.35; dev slice regraded under bwrap, because 30 MBPP rows failed in the instance's sandbox):

| checkpoint | macro | BFCL | IFEval | MBPP | SVAMP | filler share (BFCL, IFEval, MBPP) |
|---|---|---|---|---|---|---|
| s25 | 69.2% / −1.9 | +87/+2.1 | +29/−2.9 | +90/−6.7 | +8/0.0 | 98%, 21%, 5% |
| s50 | 78.4% / −4.7 | +85/−5.4 | +45/−1.7 | +96/−7.9 | +38/−3.8 | 100%, 82%, 91% |

- RL found the degenerate optimum: at s50 the median thought is 9 tokens, "Okay, let's see.", on three benchmarks of four. That breaks the rule that the model thinks before it answers, so v1 is not a candidate. Its kill rule had not triggered, because nothing in it looked at thoughts: a gap in my rules.
- It is informative: this model loses only about 8 pt on MBPP and 2 pt on IFEval with no thinking at all, and SVAMP alone keeps real thinking (median 309 tokens, 38% saved, −3.8 pt).

**RL v2, preregistered before it ran:** same start and settings; a reply also counts as correct only if its thought has at least 8 words and uses at least 3 of the prompt's distinctive words (`experiments/rl.py`, `thinks`). On E9's dev replies this passes 98% of real thoughts and nearly no filler.
- **Rule-1 gate on the dev slice:** filler (thought under 10 tokens) in at most 5% of replies; median thought at least 15 tokens on every benchmark; no single thought string in more than 5% of any benchmark's replies.
- **Kill** if two checkpoints in a row fail the gate, or have dev macro accuracy below −2.4 pt after regrading.
- **Replaces E9** only if a checkpoint passes the gate and its full `--adapter` evaluation beats 63.2%, −2.01 pt by at least 2 points of savings, with at least 5 points of savings per accuracy point lost.
- **Prediction:** best checkpoint 66%, −2.5 pt on the full evaluation; SVAMP 30% saved.
- Budget: total RL spend stays under $2.5, including v1.

**RL v2 results (dev slice, regraded under bwrap; `python -m experiments.rl_gate`):**

| checkpoint | macro | BFCL | IFEval | MBPP | SVAMP | filler | median thought (BFCL, IF, MBPP, SVAMP) | gate |
|---|---|---|---|---|---|---|---|---|
| E9_s1 | 61.0% / −0.4 | +80/+1.7 | +16/−0.8 | +84/−3.3 | +12/+0.8 | 4.9% | 22, 84, 50, 357 | fail (one thought is 20% of BFCL) |
| s25 | 61.0% / −3.0 | +78/−1.2 | +28/−0.8 | +79/−5.4 | +31/−4.6 | 0% | 23, 67, 61, 307 | pass |
| s50 | 71.5% / −8.0 | +77/−18.3 | +50/−1.7 | +89/−6.2 | +47/−5.8 | 0% | 23, 48, 57, 258 | pass |
| s75 | 73.2% / −5.4 | +78/−9.2 | +48/−4.2 | +92/−5.4 | +47/−2.9 | 0% | 22, 44, 52, 248 | pass |
| s100 | 75.0% / −1.9 | +78/−2.1 | +55/+1.3 | +91/−3.7 | +56/−2.9 | 0% | 23, 43, 56, 225 | pass |

- **The kill rule would have fired at s50** (s25 and s50 both below −2.4 pt; first written here as s75, corrected after review). It did not, only because the checkpoint evals crashed at start-up during training (and the watcher waited for them), so the run reached step 100 unobserved. Disclosed here and in IDEA.md. The rule guards spending; it does not judge a checkpoint. The replacement rule is unchanged and still decides.
- **Cautions:** accuracy swings widely between checkpoints (BFCL down to −18 pt at s50), so s100's −1.9 may be partly luck, and picking the best of four adds selection on the dev slice.
- **Expectation before its full evaluation:** s100 73–75% saved, about −3 pt. Bar: at least +2 points over E9's 63.2%, with at least 5 points of savings per accuracy point lost against −2.01 pt, reported also outside the dev slice.

**s100 full evaluation (first read, before MBPP's regrade):** 74.0% saved, about −2.7 pt; 74.0%, −2.72 pt outside the dev slice. 375 of 3,024 MBPP rows failed in the instance's rlimit sandbox, so these numbers are provisional until regraded under bwrap.

**RL v3, preregistered before it ran:** from s100, 100 more steps with learning rate 1e-5 (a third of v2's, to calm the accuracy swings) and a new prompt order (`--seed 1`). Same reward and same rule-1 gate.
- **Replaces s100** only if a checkpoint passes the gate and its full `--adapter` evaluation beats s100's by at least 2 points of savings, with at least 5 points of savings per accuracy point lost.
- **Prediction:** best checkpoint 78% saved, −3.0 pt; smaller swings between checkpoints.
- Budget: total spend from $5.75 stays under $3.5.

**s100, final (bwrap regrade of both sides, every row graded; `outputs/vast/runs_bwrap/`; the first read on the instance lost 375 MBPP rows to a dead worker in the rlimit sandbox):**
- **73.3% [72.3, 74.4], −2.42 pt [−3.42, −1.43].** BFCL irrelevance 83.0 / +2.9, multiple 77.9 / −2.2, simple 75.1 / −2.9; IFEval 56.3 / +1.0; MBPP 88.8 / −6.4; SVAMP 52.9 / −3.2.
- Outside the dev slice: 73.3% [72.1, 74.5], −2.14 pt [−3.41, −0.94]. Capped IFEval counted wrong: −2.51 pt.
- Rule-1 gate on the full run: pass; filler 0.0%; median thought BFCL 23, IFEval 43, MBPP 55, SVAMP 221; no thought string above 0.4% of a benchmark.
- **Against the replacement rule:** +10.1 points of savings for −0.41 pt (bar: at least +2 points and at least 5 points per accuracy point). **Passes, so s100 replaces E9** unless v3 beats it.
- Expectation was 73–75%, about −3 pt.

**RL v3 results.** The first start crashed on a CUDA driver error with `PYTORCH_ALLOC_CONF=expandable_segments:True`; without it, it ran. Dev slice (regraded): s25 72.1% / −2.2, s50 74.7% / −3.4, s75 76.7% / −2.7, s100 79.4% / −4.5; gate passes at each; swings smaller than v2's.

**Full evaluations (bwrap regrade, all rows graded, against the same base):**

| checkpoint | saved | accuracy | outside dev | BFCL | IFEval | MBPP | SVAMP |
|---|---|---|---|---|---|---|---|
| RL s100 | 73.3% [72.3, 74.4] | −2.42 [−3.42, −1.43] | 73.3%, −2.14 | +78/−1.1 | +56/+1.0 | +89/−6.4 | +53/−3.2 |
| v3 s75 | 78.6% [77.8, 79.6] | −3.50 [−4.52, −2.42] | 78.7%, −3.17 | +79/−0.9 | +57/+1.4 | +94/−7.9 | +62/−6.6 |
| v3 s100 | 80.4% [79.6, 81.3] | −4.16 [−5.26, −3.02] | 80.2%, −3.79 | +79/−1.1 | +61/+1.6 | +95/−8.1 | +65/−9.1 |

- **Replacement rule against s100:** v3 s75 gains +5.3 points for −1.08 pt = 4.91 points per pt; v3 s100 gains +7.1 for −1.74 = 4.08. Bar: 5. **Neither replaces s100**, s75 by a very narrow margin. All three pass the README's overall guide (0.03–0.05 pt per 1%).
- Prediction was 78%, −3.0 pt.
- `experiments/merge.py outputs/rl/s100`: vLLM matches transformers on the merged checkpoint.
- Instance 59197349 destroyed after checksum-verified pulls; balance $3.54; total spend about $10.3.
