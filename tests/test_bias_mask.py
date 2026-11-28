"""Pseudo-test for bidirection mask + edge bias logic.

Reproduces the exact tensor operations from forward_train / _compute_block_bias
with small shapes so we can verify all 4 sanity checks without loading the model.
Run with: python tests/test_bias_mask.py
"""
import torch

# ── representative sizes ──────────────────────────────────────────────────────
B          = 2       # batch
S          = 40      # max_seq_len (short for test)
p0_len     = 5       # prefix tokens
obj_len    = 16      # object list tokens  (st=5, ed=21)
p1_len     = 3       # mid tokens
prompt_len = 6       # question tokens
ans_len    = 10      # answer tokens  → total = 5+16+3+6+10 = 40
N_edge     = 4       # objects with GNN edges
K          = 2       # neighbours per object
H          = 1       # n_bias_heads

dtype      = torch.bfloat16
min_dtype  = torch.finfo(dtype).min

object_list_intervals = [(p0_len, p0_len + obj_len)] * B   # (5, 21) for each sample

# 1D attention mask (1 = real token, 0 = padding)
# sample 0: full length 40, sample 1: 35 real + 5 padding
attn_1d = torch.ones(B, S, dtype=torch.long)
attn_1d[1, 35:] = 0


# ── Check 2 + 3: build the 4D mask exactly as in forward_train ───────────────
def build_4d_mask(attn_1d, object_list_intervals, S, dtype, min_dtype):
    B = attn_1d.shape[0]
    causal_mask = torch.full((S, S), fill_value=min_dtype, dtype=dtype)
    causal_mask = causal_mask.triu(diagonal=1)          # lower+diag → 0, upper → min_dtype
    causal_mask = causal_mask[None, None].expand(B, 1, -1, -1).clone()
    padding_mask = causal_mask.eq(0.0) * attn_1d[:, None, None, :].eq(0.0)
    causal_mask.masked_fill_(padding_mask, min_dtype)
    for i, (st, ed) in enumerate(object_list_intervals):
        causal_mask[i, :, st:ed, st:ed] = 0.0
    return causal_mask

mask4d = build_4d_mask(attn_1d, object_list_intervals, S, dtype, min_dtype)

st0, ed0 = object_list_intervals[0]

print("=" * 60)
print("CHECK 2 — mask causality")
m = mask4d[0, 0]
print(f"  dtype            : {mask4d.dtype}")
print(f"  shape            : {tuple(mask4d.shape)}")
print(f"  min/max          : {float(m.min()):.3e} / {float(m.max()):.3e}")
# For bidirection: object block upper-tri is 0 (intentional).
# Check upper-triangle positions OUTSIDE the object block only.
rows_idx = torch.arange(S).unsqueeze(1).expand(S, S)
cols_idx = torch.arange(S).unsqueeze(0).expand(S, S)
in_obj   = ((rows_idx >= st0) & (rows_idx < ed0) & (cols_idx >= st0) & (cols_idx < ed0))
upper_outside_mask = (cols_idx > rows_idx) & ~in_obj
upper_max_outside  = float(m[upper_outside_mask].max())
lower_max = float(m.tril(0).max())
print(f"  upper.max(outside block): {upper_max_outside:.3e}  (expect ≈ {min_dtype:.3e})")
print(f"  lower.max        : {lower_max:.3e}  (expect 0)")
assert upper_max_outside <= min_dtype * 0.99, f"FAIL: upper triangle (outside block) not blocked! max={upper_max_outside}"
assert lower_max <= 0.0, f"FAIL: lower triangle has positive values! lower_max={lower_max}"
print("  → PASS")

print()
print("CHECK 3 — object block is all-zero (bidirectional)")
blk = m[st0:ed0, st0:ed0]
print(f"  block [{st0}:{ed0}] min/max : {float(blk.min()):.3e} / {float(blk.max()):.3e}  (expect 0)")
assert float(blk.min()) == 0.0 and float(blk.max()) == 0.0, "FAIL: object block not all-zero"
print("  → PASS")

print()
print("CHECK 3b — answer region is still causal (no overlap with object block)")
ans_start = p0_len + obj_len + p1_len + prompt_len   # = 30
ans_end   = ans_start + ans_len                       # = 40
ans_block = m[ans_start:ans_end, ans_start:ans_end]  # (ans_len, ans_len)
# Strictly upper-triangle positions (absolute col > absolute row, same as relative col > relative row)
upper_tri_mask = torch.triu(torch.ones(ans_len, ans_len, dtype=torch.bool), diagonal=1)
ans_upper_vals = ans_block[upper_tri_mask]
print(f"  answer region    : tokens [{ans_start}:{ans_end}]")
print(f"  ans upper-tri max: {float(ans_upper_vals.max()):.3e}  (expect ≈ min_dtype)")
assert float(ans_upper_vals.max()) <= min_dtype * 0.99, "FAIL: answer tokens see future!"
print("  → PASS")

print()
print("CHECK 3c — padding masked in sample 1")
m1 = mask4d[1, 0]  # (S, S)
ri = torch.arange(S).unsqueeze(1).expand(S, S)
ci = torch.arange(S).unsqueeze(0).expand(S, S)
lower_pad_sel = (ri >= ci) & (ci >= 35)   # lower-tri cells in padding columns
pad_vals = m1[lower_pad_sel]
print(f"  sample1 lower-tri padding-col max: {float(pad_vals.max()):.3e}  (expect min_dtype)")
assert float(pad_vals.max()) <= min_dtype * 0.99, "FAIL: padding columns not masked!"
print("  → PASS")


# ── Check 4: edge bias confined to object block ───────────────────────────────
def build_bias(B, H, N_edge, K, S, object_list_intervals, dtype):
    """Mirrors _compute_block_bias scatter logic (geo mode simplified)."""
    # fake edge scalars (small values like a trained model would have)
    neighbor_ids = torch.tensor([[[1, -1], [0, -1], [3, -1], [2, -1]]] * B)  # (B,N,K)
    edge_scalar  = torch.randn(B, H, N_edge, K, dtype=torch.float32) * 0.01

    valid = (neighbor_ids >= 0).unsqueeze(1).float()   # (B,1,N,K)
    edge_scalar = edge_scalar * valid

    nid     = neighbor_ids.clamp(min=0)
    nid_exp = nid.unsqueeze(1).expand(-1, H, -1, -1)
    bias_instance = torch.zeros(B, H, N_edge, N_edge)
    bias_instance.scatter_add_(3, nid_exp, edge_scalar)

    full_bias = torch.zeros(B, H, S, S)
    scene_mask = torch.ones(B, N_edge, dtype=torch.bool)
    T = (object_list_intervals[0][1] - object_list_intervals[0][0]) // N_edge  # tokens per obj

    for i, (st, ed) in enumerate(object_list_intervals):
        valid_ids = torch.arange(N_edge)
        asgn      = valid_ids                          # identity for test
        in_gnn    = asgn < N_edge
        block     = bias_instance[i][:, asgn, :][:, :, asgn]
        gnn_m     = (in_gnn.float().unsqueeze(1) * in_gnn.float().unsqueeze(0)).unsqueeze(0)
        block     = block * gnn_m
        token_b   = block.repeat_interleave(T, dim=1).repeat_interleave(T, dim=2)
        full_bias[i, :, st:ed, st:ed] = token_b

    return full_bias.to(dtype)

bias = build_bias(B, H, N_edge, K, S, object_list_intervals, dtype)

print()
print("CHECK 4 — bias confined to object block")
st0, ed0 = object_list_intervals[0]
b = bias[0]  # (H, S, S)
outside = float(b.abs().sum()) - float(b[:, st0:ed0, st0:ed0].abs().sum())
print(f"  bias shape       : {tuple(bias.shape)}")
print(f"  bias range       : [{float(bias.min()):.5f}, {float(bias.max()):.5f}]")
print(f"  abs-sum outside block : {outside:.8f}  (expect 0)")
assert abs(outside) < 1e-6, f"FAIL: bias leaks outside block! outside={outside}"
print("  → PASS")


# ── Check 1: hook shape guard ─────────────────────────────────────────────────
print()
print("CHECK 1 — hook shape guard")
# Qwen3 SDPA passes (B, 1, S, S) to self_attn
sdpa_mask = mask4d   # (B, 1, S, S)
print(f"  mask shape  : {tuple(sdpa_mask.shape)}")
print(f"  bias shape  : {tuple(bias.shape)}")
match = sdpa_mask.shape == bias.shape
print(f"  shapes match: {match}  (expect True when n_bias_heads=1)")
assert match, f"FAIL: hook would silently skip! mask={tuple(sdpa_mask.shape)} bias={tuple(bias.shape)}"
combined = sdpa_mask + bias
print(f"  mask+bias range: [{float(combined.min()):.3e}, {float(combined.max()):.5f}]")
print("  → PASS")


print()
print("=" * 60)
print("All sanity checks PASSED.")
