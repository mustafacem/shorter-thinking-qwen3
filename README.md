# Shorter thinking for Qwen3-0.6B

**73% fewer generated tokens, thinking included, for 2.4 points of accuracy**, across function calling, code, math and
instruction following: make Qwen3-0.6B think less, without changing the prompt, the sampling or the token cap, and while it still thinks before it answers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/curve-dark.svg">
  <img src="assets/curve-light.svg" alt="Scatter of tokens saved against accuracy change. Fine-tuning checkpoints sit at 51 to 65 percent saved; RL on top of the best one reaches 73 percent at minus 2.4 points (submitted), then 79 and 80 percent at minus 3.5 and minus 4.2 points.">
</picture>

| benchmark | tokens per reply, base → model | tokens saved | accuracy, base → model |
|---|---|---|---|
| BFCL irrelevance | 216 → 37 | 83.0% | 84.0 → 86.9 |
| BFCL multiple | 217 → 48 | 77.9% | 75.7 → 73.5 |
| BFCL simple_python | 196 → 49 | 75.1% | 83.1 → 80.2 |
| IFEval | 690 → 301 | 56.3% | 58.0 → 59.0 |
| MBPP+ | 2,125 → 239 | 88.8% | 52.2 → 45.8 |
| SVAMP | 692 → 326 | 52.9% | 88.5 → 85.3 |
| **average** (geometric for tokens, BFCL pooled) | | **73.3%** [72.3, 74.4] | **−2.42 pt** [−3.42, −1.43] |

Full evaluation: 2,759 questions × 8 samples, with the evaluation harness and default settings; 95% intervals in brackets.
On the 2,279 questions never used to choose a model, the result is the same: 73.3%, −2.14 pt.

## The idea

Qwen3-0.6B spends 86–98% of its tokens thinking, and on simple math about half of each correct thought comes after it
has already written the answer. The method has two stages, both trained only on the model's own replies to non-benchmark prompts.

1. **Verified early stops (fine-tuning).** Take a correct reply, cut its thinking at a paragraph break, close it with
   `</think>` and let the model answer. Keep the earliest cut where the answer stays right 7 times out of 8, then
   fine-tune a rank-16 LoRA on those shorter replies. This alone saves 63%, mostly on code and function calls.
2. **Correctness-gated RL.** Fine-tuning only ever shows good replies, so it cannot teach that stopping early and
   answering wrong is bad. RL can: a wrong or capped reply earns nothing, and a correct one earns more the shorter it is.
   A reply also counts only if its thought is about the task, because without that rule RL learned to think nothing at all.
   100 steps took 70 minutes on one GPU and moved math and instruction following, where fine-tuning had stalled.

## What I learned

- **The forced early `</think>` is what teaches stopping.** Training on the shortest correct replies alone saved 3%.
- **Math-only training does not transfer.** Cuts made on math alone left code and instruction following unchanged.
- **The model knows more than it does.** A linear probe on the hidden state predicts "the answer is already enough" at
  AUC 0.76, while the model's own decision to stop is at chance (0.54).
- **Shorter targets do not teach *where* to stop.** Up-weighting the stop token made stopping controllable, but the model
  stopped before computing, not after. RL, which penalises wrong answers, shortened math without that collapse.
- **RL finds the degenerate optimum fast.** Within 50 steps, an unconstrained reward produced the thought
  "Okay, let's see." and nothing else on three benchmarks of four.
- **Seeds matter more than recipes at this scale.** The training seed alone moved results by up to 9 points. Every
  decision went through a rule written before the result came in, and the write-up reports where those rules were missed.

## In this repository

| path | what it is |
|---|---|
| [`IDEA.md`](IDEA.md) | Full technical write-up: motivation, method, results, what did not work, limitations |
| [`PLAN.md`](PLAN.md) | The lab notebook: every experiment in order, with predictions and decision rules written before its results |
| [`experiments/`](experiments) | Training data, sampling and verifiers, the cut search, SFT, RL, merging, analysis, this chart |
| [`results/`](results) | The `results.json` of each full evaluation shown above |
| `evaluate.py`, `compare.py`, `utils/eval/`, `tests/` | Evaluation harness and benchmark runners |

## Weights

- **Main checkpoint:** [Cem13/qwen3-0.6b-shorter-thinking](https://huggingface.co/Cem13/qwen3-0.6b-shorter-thinking) on Hugging Face, a LoRA for `Qwen/Qwen3-0.6B`.

To score a checkpoint with the evaluation harness:

```bash
python evaluate.py --out runs/base
python evaluate.py --out runs/mine --adapter path/to/checkpoint
python compare.py runs/base runs/mine
```

Rebuilding everything from scratch is described in [IDEA.md](IDEA.md#reproducing). It took about 2 hours of an RTX 4090 for
sampling and the cut search, 70 minutes for RL, and a 6 GB laptop GPU for fine-tuning: about $10 of rented compute in all.

## Credits and licenses

- **Evaluation harness and benchmark wiring:** [Apache-2.0](LICENSE).
- **Base model:** [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache-2.0.
- **Benchmarks:** MBPP+, BFCL, SVAMP and IFEval (see `utils/eval/benchmarks.py`).
- **Training prompts:**
  - GSM8K (MIT)
  - ToolACE (Apache-2.0)
  - xlam-irrelevance (CC BY 4.0)
  - IF_multi_constraints (ODC-By)
  - KodCode-Light-RL-10K (CC BY-NC 4.0); because of it, the trained weights are for non-commercial use.
- This work was done with AI help.

Author: Mustafa Cem Buyukalpelli
