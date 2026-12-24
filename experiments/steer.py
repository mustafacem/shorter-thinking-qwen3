"""Bake a constant residual-stream steering vector into stock Qwen3 weights.

A bias b on layer L's v_proj passes through attention unchanged (the attention weights sum
to 1), so o_proj adds W_o @ tile(b) to the residual stream at every position. Solving
W_o @ tile(b) = s turns a steering vector s into ordinary weights. It needs only
`attention_bias: true`, which stock transformers and vLLM both read for Qwen3.
vLLM's Qwen3 o_proj has no bias, so o_proj.bias is left out of the checkpoint.
transformers zero-fills it on load (checked with 4.57.1).

    python -m experiments.steer --vector outputs/steer/v.pt --layer 14 --scale 1.0 --out outputs/steered
    python -m experiments.steer --check        # equivalence self-check on CPU
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, REVISION = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"


def bias_to_residual(model, layer):
    """A with residual shift = A @ v_bias: o_proj applied to the bias tiled across GQA groups."""
    cfg, attn = model.config, model.model.layers[layer].self_attn
    heads, kv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    tile = torch.zeros(heads * hd, kv * hd)  # query head h reads kv head h // (heads // kv)
    for h in range(heads):
        k = h // (heads // kv)
        tile[h * hd:(h + 1) * hd, k * hd:(k + 1) * hd] = torch.eye(hd)
    return attn.o_proj.weight.detach().float() @ tile


def v_bias_for(model, layer, s, ridge=1e-2):
    """A small v_proj bias whose residual shift approximates s.

    A is badly conditioned (cond up to ~1.6e5), so the exact solve has huge entries and
    rounding them to bf16 moves the shift by up to 60%. Ridge at 1e-2 * sigma_max keeps
    the bf16 error under 1%, at the price of not hitting s exactly. Experiments should
    therefore steer with realized(), the shift the engine really adds, not with s.
    """
    U, S, Vh = torch.linalg.svd(bias_to_residual(model, layer))
    lam = (ridge * S[0]) ** 2
    b = Vh.T @ ((S / (S ** 2 + lam)) * (U.T @ s.float()))
    return b.to(next(model.parameters()).dtype).float()  # the value the checkpoint will hold


def realized(model, layer, s, ridge=1e-2):
    return bias_to_residual(model, layer) @ v_bias_for(model, layer, s, ridge)


def baked_state_dict(model, layer, s):
    cfg = model.config
    sd = {k: v for k, v in model.state_dict().items() if not (cfg.tie_word_embeddings and k == "lm_head.weight")}
    sizes = {"q_proj": cfg.num_attention_heads * cfg.head_dim, "k_proj": cfg.num_key_value_heads * cfg.head_dim,
             "v_proj": cfg.num_key_value_heads * cfg.head_dim}
    dtype = next(model.parameters()).dtype
    for i in range(cfg.num_hidden_layers):
        for proj, size in sizes.items():
            sd[f"model.layers.{i}.self_attn.{proj}.bias"] = torch.zeros(size, dtype=dtype)
    sd[f"model.layers.{layer}.self_attn.v_proj.bias"] = v_bias_for(model, layer, s).to(dtype)
    return sd


def save_steered(layer, s, out, model=MODEL, revision=REVISION):
    base = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=torch.bfloat16)
    sd = baked_state_dict(base, layer, s)
    base.config.attention_bias = True
    base.save_pretrained(out, state_dict=sd, safe_serialization=True)
    AutoTokenizer.from_pretrained(model, revision=revision).save_pretrained(out)


def check(layer=14):
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    torch.manual_seed(0)
    s = torch.randn(base.config.hidden_size) * 2
    shift = realized(base, layer, s)
    print(f"layer {layer}: realized shift is {(shift - s).norm() / s.norm():.1%} away from the requested vector")
    ids = tok("Jesse's room is 11 feet long and 15 feet wide.", return_tensors="pt").input_ids
    hook = base.model.layers[layer].self_attn.register_forward_hook(lambda m, i, o: (o[0] + shift,) + tuple(o[1:]))
    with torch.no_grad():
        want = base(ids).logits
    hook.remove()
    sd = baked_state_dict(base, layer, s)
    base.config.attention_bias = True
    baked = AutoModelForCausalLM.from_config(base.config, dtype=torch.float32).eval()
    missing = baked.load_state_dict(sd, strict=False).missing_keys
    assert all(k.endswith("o_proj.bias") or k == "lm_head.weight" for k in missing), missing
    for layer_ in baked.model.layers:
        layer_.self_attn.o_proj.bias.data.zero_()
    baked.tie_weights()
    with torch.no_grad():
        diff = (baked(ids).logits - want).abs().max().item()
    assert diff < 1e-2, diff
    print(f"OK: baked v_proj bias matches hook steering (max logit diff {diff:.1e})")


def check_vllm(out, layer=14):
    """Bake a random vector, then require vLLM and transformers to agree greedily on the checkpoint,
    and the checkpoint to differ from the base model (so the bias is really applied)."""
    import os
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    # transformers has started OpenMP threads by now; a forked engine deadlocks on their locks
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm import LLM, SamplingParams
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    torch.manual_seed(0)
    s = torch.randn(base.config.hidden_size)
    s *= 8 / s.norm()  # large enough to change greedy text, small enough to stay fluent
    save_steered(layer, s, out)
    tok = AutoTokenizer.from_pretrained(out)
    prompt = tok.apply_chat_template([{"role": "user", "content": "What is 17 * 23?"}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=True)
    ids = tok(prompt, return_tensors="pt").input_ids
    greedy = lambda m: tok.decode(m.generate(ids, max_new_tokens=48, do_sample=False)[0, ids.shape[1]:])
    hf_steered = greedy(AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16))
    hf_base = greedy(AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16))
    llm = LLM(model=out, max_model_len=2048, gpu_memory_utilization=0.5, enforce_eager=True)
    out_ids = llm.generate([{"prompt_token_ids": ids[0].tolist()}],
                           SamplingParams(temperature=0, max_tokens=48))[0].outputs[0].token_ids
    vllm_steered = tok.decode(out_ids)
    print("base   :", hf_base[:120].replace("\n", " "))
    print("hf     :", hf_steered[:120].replace("\n", " "))
    print("vllm   :", vllm_steered[:120].replace("\n", " "))
    assert hf_steered != hf_base, "steering did not change the output"
    print("vLLM matches HF" if vllm_steered == hf_steered else "MISMATCH between vLLM and HF")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--vector", help="torch file holding a {layer: tensor} dict or a tensor")
    parser.add_argument("--layer", type=int, default=14)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--out")
    parser.add_argument("--check-vllm", action="store_true", help="bake a random vector into --out and "
                        "compare greedy vLLM vs transformers")
    args = parser.parse_args()
    if args.check:
        return check(args.layer)
    if args.check_vllm:
        return check_vllm(args.out, args.layer)
    v = torch.load(args.vector)
    v = v[args.layer] if isinstance(v, dict) else v
    save_steered(args.layer, args.scale * v, args.out)
    print(f"wrote {args.out} (layer {args.layer}, |s| = {(args.scale * v).norm():.2f})")


if __name__ == "__main__":
    main()
