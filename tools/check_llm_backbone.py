"""Diagnostic script: inspect a HuggingFace CausalLM backbone.

Usage:
    python tools/check_llm_backbone.py --model_path /path/to/model [--dtype bfloat16]

Prints:
  - tokenizer type, pad/eos tokens
  - model class name and architecture
  - num_attention_heads, num_key_value_heads
  - per-layer attention type (global vs sliding-window) for the first 12 layers
  - resolved backbone adapter paths (embed_tokens, lm_head, layers)
  - embed_tokens shape after vocab resize for Cairn's OBJ tokens
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig


# ── Import Cairn's backbone helpers ──────────────────────────────────────────
from models.cairn import (
    _llm_unwrap,
    _llm_get_inner_model,
    _llm_get_embed_tokens,
    _llm_get_lm_head,
    _llm_get_layers,
    _is_sliding_window_layer,
)


def check(model_path: str, dtype_str: str = "bfloat16", max_obj_num: int = 200):
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_str]

    print("=" * 70)
    print(f"Model path : {model_path}")
    print("=" * 70)

    # ── Config ────────────────────────────────────────────────────────────────
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    # VLM wrappers (Gemma3ForConditionalGeneration) store per-layer dims under text_config.
    _cfg = getattr(cfg, 'text_config', cfg)
    print(f"\n[config]")
    print(f"  class              : {type(cfg).__name__}")
    print(f"  model_type         : {getattr(cfg, 'model_type', 'N/A')}")
    print(f"  architectures      : {getattr(cfg, 'architectures', 'N/A')}")
    print(f"  hidden_size        : {getattr(_cfg, 'hidden_size', 'N/A')}")
    num_q  = getattr(_cfg, 'num_attention_heads', 'N/A')
    num_kv = getattr(_cfg, 'num_key_value_heads', num_q)
    print(f"  num_attention_heads    (Q)  : {num_q}")
    print(f"  num_key_value_heads    (KV) : {num_kv}")
    print(f"  tie_word_embeddings : {getattr(cfg, 'tie_word_embeddings', 'N/A')}")
    layer_types = getattr(_cfg, 'layer_types', None)
    if layer_types:
        import collections
        ct = collections.Counter(layer_types)
        print(f"  layer_types         : {dict(ct)}  (first 12: {layer_types[:12]})")

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    print(f"\n[tokenizer]")
    print(f"  class        : {type(tok).__name__}")
    print(f"  vocab size   : {len(tok)}")
    print(f"  pad_token    : {tok.pad_token!r}  id={tok.pad_token_id}")
    print(f"  eos_token    : {tok.eos_token!r}  id={tok.eos_token_id}")
    print(f"  bos_token    : {tok.bos_token!r}  id={tok.bos_token_id}")
    print(f"  pad==eos?    : {tok.pad_token_id == tok.eos_token_id}")
    if tok.pad_token_id is None:
        print("  !! pad_token_id is None — Cairn will set pad=eos as fallback")

    # ── Model (CPU load) ──────────────────────────────────────────────────────
    print(f"\n[model]  loading on CPU with dtype={dtype_str} ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="cpu",
        trust_remote_code=True,
    )
    print(f"  class : {type(model).__name__}")

    # ── Backbone helpers ──────────────────────────────────────────────────────
    print(f"\n[backbone helpers]")
    try:
        base   = _llm_unwrap(model)
        inner  = _llm_get_inner_model(model)
        embed  = _llm_get_embed_tokens(model)
        lmhead = _llm_get_lm_head(model)
        layers = _llm_get_layers(model)
        print(f"  _llm_unwrap       → {type(base).__name__}")
        print(f"  _llm_get_inner    → {type(inner).__name__}")
        print(f"  embed_tokens      → {type(embed).__name__}  shape={tuple(embed.weight.shape)}")
        print(f"  lm_head           → {type(lmhead).__name__}  shape={tuple(lmhead.weight.shape)}")
        print(f"  layers            → {len(layers)} decoder layers")
    except AttributeError as e:
        print(f"  ERROR: {e}")
        return

    # ── Per-layer attention type ──────────────────────────────────────────────
    print(f"\n[attention type per layer]  (first 12)")
    for idx, layer in enumerate(layers[:12]):
        attn = layer.self_attn
        is_sw = _is_sliding_window_layer(attn)
        sw_val = getattr(attn, "sliding_window", None)
        is_sld = getattr(attn, "is_sliding", "?")
        attn_type = getattr(attn, "attention_type", getattr(attn, "layer_type", "?"))
        tag = "SWA " if is_sw else "FULL"
        print(f"  layer {idx:2d}  [{tag}]  "
              f"type={type(attn).__name__:<40s}  "
              f"is_sliding={is_sld}  sliding_window={sw_val}  attention_type={attn_type!r}")

    # ── Vocab resize simulation ───────────────────────────────────────────────
    print(f"\n[vocab resize simulation]  adding {max_obj_num} OBJ tokens ...")
    obj_tokens = [f"<OBJ{i:03}>" for i in range(max_obj_num)]
    tok.add_tokens(obj_tokens, special_tokens=True)
    model.resize_token_embeddings(len(tok))
    embed_after = _llm_get_embed_tokens(model)
    lmhead_after = _llm_get_lm_head(model)
    print(f"  embed_tokens after resize : {tuple(embed_after.weight.shape)}")
    print(f"  lm_head      after resize : {tuple(lmhead_after.weight.shape)}")
    print(f"  embed==lm_head weight?    : {embed_after.weight.data_ptr() == lmhead_after.weight.data_ptr()}")

    # ── Recommended config ────────────────────────────────────────────────────
    print(f"\n[recommended Cairn config snippet]")
    eos = tok.eos_token or ""
    print(f'  llm_model_path = "{model_path}"')
    print(f'  end_sym        = "{eos}"   # or list for instruct variants')
    print(f'  n_bias_heads   = 1         # safe default; max = {num_q}')
    print(f'  lora_target_modules valid: check q_proj/k_proj/v_proj/o_proj exist below')
    print()
    lora_names = [n for n, m in model.named_modules()
                  if isinstance(m, torch.nn.Linear) and
                  any(x in n for x in ["q_proj", "k_proj", "v_proj", "o_proj",
                                        "gate_proj", "up_proj", "down_proj"])]
    for n in lora_names[:8]:
        print(f"    {n}")
    if len(lora_names) > 8:
        print(f"    ... ({len(lora_names)} total)")

    print("\n" + "=" * 70)
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--max_obj_num", type=int, default=200)
    args = parser.parse_args()
    check(args.model_path, args.dtype, args.max_obj_num)
