"""Fold a LoRA adapter into Qwen3-0.6B, as safetensors that stock transformers and vLLM load.

    python -m experiments.merge outputs/vast/pilot2/adapters/E_s1 outputs/merged/E_s1
    python -m experiments.merge A_s0 A_s1 outputs/merged/A_soup    # several: their updates averaged

After saving it checks two things:
- the merged weights keep the adapter's effect (teacher-forced logits, CPU, fp32; one adapter only)
- vLLM generates what transformers generates from the merged checkpoint (greedy, up to a near-tie)
"""

import argparse
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.steer import MODEL, REVISION


def merge(adapters, out):
    """Merged in fp32, saved in bf16. Several adapters make a uniform soup: base plus the mean of their updates."""
    load = lambda: AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    states = [PeftModel.from_pretrained(load(), a).merge_and_unload().state_dict() for a in adapters]
    model = load()
    model.load_state_dict({k: sum(s[k] for s in states) / len(states) for k in states[0]})
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(MODEL, revision=REVISION).save_pretrained(out)


def check(adapters, out, prompt="What is 17 * 23?"):
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"  # see steer.check_vllm
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(out)
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    ids = tok(text, return_tensors="pt").input_ids
    merged = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    with torch.no_grad():
        hf = merged.generate(ids, max_new_tokens=96, do_sample=False)[0, ids.shape[1]:]
    if len(adapters) == 1:  # a soup matches no single adapter
        lora = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32),
                                         adapters[0]).eval()
        with torch.no_grad():
            full = torch.cat([ids[0], hf])[None]
            want = lora(full).logits
            with lora.disable_adapter():
                effect = (lora(full).logits - want).abs().max().item()
            error = (merged(full).logits - want).abs().max().item()
        print(f"max logit change from the adapter {effect:.2f}; merged vs adapter {error:.3f}")
        assert error < 0.1 * effect, "merging lost the adapter's effect"
    llm = LLM(model=out, max_model_len=2048, gpu_memory_utilization=0.5, enforce_eager=True)
    got = llm.generate([{"prompt_token_ids": ids[0].tolist()}],
                       SamplingParams(temperature=0, max_tokens=96))[0].outputs[0].token_ids
    print("hf  :", tok.decode(hf)[:200].replace("\n", " "))
    print("vllm:", tok.decode(got)[:200].replace("\n", " "))
    got, want_ids = list(got), hf.tolist()
    if got != want_ids:
        # fp32 on CPU and bf16 on GPU can flip a near-tie; anything wider is a loading bug
        i = next(i for i, (a, b) in enumerate(zip(got, want_ids)) if a != b)
        with torch.no_grad():
            logits = merged(torch.cat([ids[0], hf[:i]])[None]).logits[0, -1]
        gap = (logits[want_ids[i]] - logits[got[i]]).item()
        print(f"greedy texts part at token {i}; transformers prefers its token by {gap:.3f} logits")
        assert gap < 0.25, "vLLM and transformers disagree on the merged checkpoint"  # a loading bug is no 0.25-logit tie
    print("OK: vLLM matches transformers on the merged checkpoint")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("adapters", nargs="+"), parser.add_argument("out")
    args = parser.parse_args()
    merge(args.adapters, args.out)
    check(args.adapters, args.out)


if __name__ == "__main__":
    main()
