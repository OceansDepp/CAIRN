"""Layer 1 smoke test: HuggingFace tokenizer + generate for a single model.

Usage:
    python tools/test_hf_llm.py --model_path google/gemma-3-4b-it
    python tools/test_hf_llm.py --model_path Qwen/Qwen3-4B
    python tools/test_hf_llm.py --model_path meta-llama/Llama-3.1-8B-Instruct
"""
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument("--model_path", required=True)
parser.add_argument("--prompt", default="Answer briefly: what is a chair?")
args = parser.parse_args()

print(f"\n{'='*60}")
print(f"Model: {args.model_path}")
print(f"{'='*60}")

print(f"\n[tokenizer]")
tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token

print(f"  class         : {type(tok).__name__}")
print(f"  bos           : {tok.bos_token!r}  id={tok.bos_token_id}")
print(f"  eos           : {tok.eos_token!r}  id={tok.eos_token_id}")
print(f"  pad           : {tok.pad_token!r}  id={tok.pad_token_id}")
print(f"  add_bos_token : {getattr(tok, 'add_bos_token', None)}")
print(f"  probe no-special  : {tok('hello', add_special_tokens=False).input_ids}")
print(f"  probe with-special: {tok('hello', add_special_tokens=True).input_ids}")

_probe = tok("hello", add_special_tokens=False).input_ids
auto_bos = (
    len(_probe) > 0
    and tok.bos_token_id is not None
    and _probe[0] == tok.bos_token_id
)
print(f"  auto-BOS detected : {auto_bos}  {'<-- WILL NEED DISABLE' if auto_bos else 'OK'}")

print(f"\n[model]  loading ...")
model = AutoModelForCausalLM.from_pretrained(
    args.model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
model.eval()
print(f"  class              : {type(model).__name__}")
print(f"  model_type         : {model.config.model_type}")
print(f"  architectures      : {getattr(model.config, 'architectures', None)}")
print(f"  num_attention_heads: {getattr(model.config, 'num_attention_heads', None)}")
print(f"  num_key_value_heads: {getattr(model.config, 'num_key_value_heads', None)}")
print(f"  hidden_size        : {getattr(model.config, 'hidden_size', None)}")

print(f"\n[generate]  prompt={args.prompt!r}")
inputs = tok(args.prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
    )
print("OUTPUT (with special tokens):")
print(tok.decode(out[0], skip_special_tokens=False))

print(f"\n{'='*60}  DONE\n")
