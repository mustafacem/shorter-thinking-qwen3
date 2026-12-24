"""LoRA SFT on exact token ids (prompt_ids + completion_ids), loss on the completion only.

    python -m experiments.sft outputs/sft/gsm8k_cut1.jsonl outputs/adapters/gsm8k_cut1

Rows come from experiments/prefix.py --build. Training on the sampled ids, never on
re-templated text, keeps <think> at token 0 and the EOS exactly where the model put them.
Embeddings and lm_head are tied in Qwen3-0.6B and stay frozen; vLLM cannot load an
adapter that trains them.
"""

import argparse
import json
import random
import sys

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.rollout import MODEL, REVISION


def completion_loss(model, ids, start, chunk=512, weights=None):  # 512: a 1024-token chunk of fp32 logits is 594 MiB
    """Mean cross-entropy on ids[start:], computing the logits a chunk at a time. `weights`
    scales each completion token's term; the sum is still divided by the token count.

    model(labels=...) materialises float logits over the whole 151k vocab: 1.8 GB for a
    3k-token reply, more than a 6 GB card has spare. Each chunk is recomputed in backward.
    """
    base = model.get_base_model()
    hidden = base.model(input_ids=ids).last_hidden_state[0, start - 1:-1]
    targets = ids[0, start:]
    weights = torch.ones(len(targets), device=ids.device) if weights is None else weights
    piece = lambda h, t, w: (F.cross_entropy(base.lm_head(h).float(), t, reduction="none") * w).sum()
    total = sum(checkpoint(piece, hidden[i:i + chunk], targets[i:i + chunk], weights[i:i + chunk], use_reentrant=False)
                for i in range(0, len(targets), chunk))
    return total / len(targets)


def stop_weights(completion, close_id, weight):
    """Weight on the token that ends the thinking: the line end just before </think>. Each reply
    makes that decision once, against dozens of paragraph breaks where it goes on; under a mean
    loss a long math target barely teaches where to stop."""
    w = torch.ones(len(completion))
    if weight != 1 and close_id in completion[1:]:
        w[completion.index(close_id) - 1] = weight
    return w


def check():
    """completion_loss and its LoRA gradients match transformers' own masked loss (CPU)."""
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(r=4, target_modules=["q_proj", "down_proj"], init_lora_weights=False))
    ids, start = torch.randint(0, 150000, (1, 40)), 9
    labels = ids.clone()
    labels[0, :start] = -100
    grads = []
    for loss_fn in (lambda: model(input_ids=ids, labels=labels).loss, lambda: completion_loss(model, ids, start, chunk=7)):
        model.zero_grad()
        loss = loss_fn()
        loss.backward()
        grads.append((loss.item(), torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])))
    (want, g_want), (got, g_got) = grads
    err = ((g_got - g_want).norm() / g_want.norm()).item()  # gradients reach ~100; summation order moves them
    assert abs(want - got) < 1e-4 and err < 1e-3, (want, got, err)
    print(f"OK: chunked loss {got:.5f} matches {want:.5f}, gradients within {err:.0e} relative")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if sys.argv[1:] == ["--check"]:
        return check()
    parser.add_argument("data"), parser.add_argument("out")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--accum", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stop-weight", type=float, default=1.0, help="loss weight on the token that ends the thinking")
    parser.add_argument("--stop-tasks", nargs="+", help="apply --stop-weight to these tasks only (default: all). "
                        "Weighting every task's stop spreads the one-sentence stop of calls and code into math")
    args = parser.parse_args()
    close_id = AutoTokenizer.from_pretrained(MODEL, revision=REVISION).convert_tokens_to_ids("</think>")

    random.seed(args.seed), torch.manual_seed(args.seed)
    rows = [json.loads(line) for line in open(args.data)]
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = args.epochs * len(rows) // args.accum
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / steps))

    model.train()
    step, running = 0, 0.0
    for epoch in range(args.epochs):
        random.shuffle(rows)
        for i, row in enumerate(rows):
            ids = torch.tensor([row["prompt_ids"] + row["completion_ids"]], device="cuda")
            weight = args.stop_weight if not args.stop_tasks or row["task"] in args.stop_tasks else 1.0
            weights = stop_weights(row["completion_ids"], close_id, weight).cuda()
            loss = completion_loss(model, ids, len(row["prompt_ids"]), weights=weights) / args.accum
            loss.backward()
            running += loss.item()
            if (i + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step(), schedule.step(), optimizer.zero_grad()
                step += 1
                if step % 10 == 0:
                    print(f"epoch {epoch} step {step}/{steps} loss {running / 10:.4f}", flush=True)
                    running = 0.0
    model.save_pretrained(args.out)  # adapter_model.safetensors + adapter_config.json
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
