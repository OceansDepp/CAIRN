"""Layer 3: Cairn one-batch forward test with a synthetic batch.

Instantiates a Cairn model from config, runs forward_train on random tensors,
and checks that loss is finite.  No real dataset or dataloader needed.

Usage:
    python tools/test_cairn_forward.py --llm_path google/gemma-3-4b-it
    python tools/test_cairn_forward.py --llm_path Qwen/Qwen3-4B
    python tools/test_cairn_forward.py --llm_path meta-llama/Llama-3.1-8B-Instruct
    python tools/test_cairn_forward.py --llm_path /path/to/local/model
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--llm_path", required=True)
parser.add_argument("--end_sym", default="<|im_end|>",
                    help="Single end symbol; use the first stop token for the model")
parser.add_argument("--device", default="cuda:0")
args = parser.parse_args()

# ── Build a minimal config ────────────────────────────────────────────────────
from omegaconf import OmegaConf

cfg_dict = {
    "device": args.device,
    "distributed": False,
    "gpu": 0,
    "debug": False,
    "model": {
        "llm_model_path": args.llm_path,
        "low_resource": False,
        "max_txt_len": 64,
        "end_sym": args.end_sym,
        "system_path": "prompts/system.txt",
        "instruction_path": "prompts/instruction.txt",
        "role": ["user", "assistant"],
        "add_img_token": True,
        "train_emb": False,
        "train_img_proj": True,
        "input_dim": 1024,
        "img_input_dim": 1024,
        "attr_dim": 512,
        "scene_dim": 256,
        "pos_dim": 128,
        "max_obj_num": 200,
        "bidirection": True,
        "use_lora": True,
        "gnn_enabled": False,
        "n_bias_layers": 0,
        "n_bias_heads": 1,
        "edge_bias_mode": "geo",
        "use_hierarchy": False,
        "room_partitioned_mask": False,
    },
    "lora": {
        "lora_r": 64,
        "lora_alpha": 16,
        "lora_target_modules": ["q_proj", "v_proj"],
        "lora_dropout": 0.05,
    },
    "optimizer": {
        "lr": 1e-4,
        "opt": "adamW",
        "weight_decay": 0.02,
        "different_lr": {"flag": False},
    },
    "img_projector_path": "",
    "pretrained_path": "",
}
config = OmegaConf.create(cfg_dict)

# ── Load model ────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"Cairn forward test: {args.llm_path}")
print(f"{'='*60}\n")

from models.cairn import Cairn
model = Cairn(config=config).to(args.device)
model.eval()
print("Model created OK.\n")

# ── Synthetic batch ───────────────────────────────────────────────────────────
B = 1
N = 20        # number of objects (small for speed)
dev = args.device

scene_feat     = torch.randn(B, N, 1024, device=dev)
scene_img_feat = torch.randn(B, N, 1024, device=dev)
scene_locs     = torch.randn(B, N, 6,    device=dev)
scene_mask     = torch.ones(B, N, dtype=torch.bool, device=dev)
obj_ids        = torch.zeros(B, dtype=torch.long, device=dev)
assigned_ids   = torch.arange(N, device=dev).unsqueeze(0).expand(B, -1).contiguous()
questions      = ["What is the largest object in the scene?"]
answers        = ["The largest object is the sofa."]

print(f"Batch: B={B}  N={N}  device={dev}")
print("Running forward_train ...")

with torch.no_grad():
    loss = model.forward_train(
        scene_feat, scene_img_feat, scene_locs, scene_mask,
        obj_ids, assigned_ids, questions, answers,
    )

print(f"\nloss output = {loss}")
loss_val = loss["loss"] if isinstance(loss, dict) else loss
assert torch.isfinite(loss_val), f"Loss is not finite: {loss_val}"
print(f"\nPASS — loss={loss_val.item():.4f} is finite.\n")
print(f"{'='*60}  DONE\n")
