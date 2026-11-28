"""Sanity checks for edge-conditioned attention bias logic in _compute_block_bias.

Tests are standalone (no model loading) — only torch required.
Run with: python tests/test_edge_bias.py
"""
import torch


def approx(a, b, atol=1e-5):
    return abs(a - b) < atol


def test_scatter():
    """scatter_add_ correctly builds bias_instance from sparse (N, K) edges."""
    B, H, N_edge, K = 1, 1, 4, 2

    # obj 0 → neighbors [1, 2], obj 1 → neighbor [0, invalid], obj 2 → [3, invalid]
    neighbor_ids = torch.tensor([[[1, 2], [0, -1], [3, -1], [-1, -1]]])  # (1, 4, 2)
    edge_scalar = torch.tensor([[0.5, 0.3], [0.7, 0.0], [0.4, 0.0], [0.0, 0.0]])
    edge_scalar = edge_scalar.unsqueeze(0).unsqueeze(0)  # (B, H, N, K)

    valid = (neighbor_ids >= 0).unsqueeze(1).float()
    edge_scalar = edge_scalar * valid

    nid = neighbor_ids.clamp(min=0)
    nid_exp = nid.unsqueeze(1).expand(-1, H, -1, -1)
    bias_instance = torch.zeros(B, H, N_edge, N_edge)
    bias_instance.scatter_add_(3, nid_exp, edge_scalar)

    assert approx(bias_instance[0,0,0,1].item(), 0.5), f"0→1: {bias_instance[0,0,0,1]}"
    assert approx(bias_instance[0,0,0,2].item(), 0.3), f"0→2: {bias_instance[0,0,0,2]}"
    assert approx(bias_instance[0,0,1,0].item(), 0.7), f"1→0: {bias_instance[0,0,1,0]}"
    assert approx(bias_instance[0,0,2,3].item(), 0.4), f"2→3: {bias_instance[0,0,2,3]}"
    assert bias_instance[0,0,1,1].item() == 0.0,       "no self-loop"
    assert bias_instance[0,0,0,3].item() == 0.0,       "no direct edge 0→3"
    assert bias_instance[0,0,3,0].item() == 0.0,       "invalid entry zeroed"
    print("PASS test_scatter")


def test_assigned_ids_vs_valid_ids():
    """assigned_ids (feature slot space) must be used, not valid_ids (OBJ token space).

    With a non-identity assigned_ids permutation the two give different results.
    """
    B, H, N_edge = 1, 1, 4

    # valid OBJ tokens at slots 0, 1, 3
    scene_mask = torch.tensor([[True, True, False, True, False]])
    # non-identity: OBJ token 0→feat 2, OBJ token 1→feat 0, OBJ token 3→feat 1
    assigned_ids = torch.tensor([[2, 0, 99, 1, 99]])

    bias_instance = torch.zeros(B, H, N_edge, N_edge)
    bias_instance[0, 0, 2, 0] = 1.0  # feat 2 → feat 0  (seq pos 0 → seq pos 1)
    bias_instance[0, 0, 0, 1] = 2.0  # feat 0 → feat 1  (seq pos 1 → seq pos 2)
    bias_instance[0, 0, 1, 2] = 3.0  # feat 1 → feat 2  (seq pos 2 → seq pos 0)

    valid_ids_i = torch.where(scene_mask[0])[0]  # [0, 1, 3]

    # FIXED: use feature slots
    asgn_i = assigned_ids[0][valid_ids_i]         # [2, 0, 1]
    safe_asgn = asgn_i.clamp(max=N_edge - 1)
    block_bias_new = bias_instance[0][:, safe_asgn, :][:, :, safe_asgn]

    assert approx(block_bias_new[0,0,1].item(), 1.0), f"seq(0→1) got {block_bias_new[0,0,1]}"
    assert approx(block_bias_new[0,1,2].item(), 2.0), f"seq(1→2) got {block_bias_new[0,1,2]}"
    assert approx(block_bias_new[0,2,0].item(), 3.0), f"seq(2→0) got {block_bias_new[0,2,0]}"

    # OLD (buggy): use OBJ token indices directly
    safe_valid = valid_ids_i.clamp(max=N_edge - 1)  # [0, 1, 3→3]
    block_bias_old = bias_instance[0][:, safe_valid, :][:, :, safe_valid]

    assert not torch.allclose(block_bias_old, block_bias_new), \
        "Old and new should differ for non-identity assigned_ids"

    print("PASS test_assigned_ids_vs_valid_ids")
    print(f"  valid_ids={valid_ids_i.tolist()}, asgn_i={asgn_i.tolist()}")
    print(f"  block_bias (fixed):\n{block_bias_new[0]}")
    print(f"  block_bias (old/wrong):\n{block_bias_old[0]}")


def test_in_gnn_uses_feature_slots():
    """in_gnn check must use feature slot indices, not OBJ token indices."""
    B, H, N_edge = 1, 1, 3

    # OBJ tokens [0,1,2,3] → feature slots [2, 0, 1, 4]; slot 4 >= N_edge
    scene_mask = torch.tensor([[True, True, True, True, False]])
    assigned_ids = torch.tensor([[2, 0, 1, 4, 99]])

    bias_instance = torch.zeros(B, H, N_edge, N_edge)
    bias_instance[0, 0, 0, 1] = 9.0  # feat 0 → feat 1  (seq 1 → seq 2)

    valid_ids_i = torch.where(scene_mask[0])[0]   # [0, 1, 2, 3]
    asgn_i = assigned_ids[0][valid_ids_i]          # [2, 0, 1, 4]
    in_gnn = asgn_i < N_edge                       # [T, T, T, F]
    safe_asgn = asgn_i.clamp(max=N_edge - 1)

    block_bias = bias_instance[0][:, safe_asgn, :][:, :, safe_asgn]
    gnn_mask_2d = in_gnn.float().unsqueeze(1) * in_gnn.float().unsqueeze(0)
    block_bias = block_bias * gnn_mask_2d.unsqueeze(0)

    assert (block_bias[0, 3, :] == 0).all(), "row for out-of-GNN object must be 0"
    assert (block_bias[0, :, 3] == 0).all(), "col for out-of-GNN object must be 0"
    assert approx(block_bias[0, 1, 2].item(), 9.0), f"in-GNN edge: {block_bias[0,1,2]}"
    print("PASS test_in_gnn_uses_feature_slots")


def test_token_expansion():
    """repeat_interleave correctly tiles block-level bias to token level."""
    H, T, N_v = 1, 3, 2
    block_bias = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])  # (H, N_v, N_v)
    token_bias = block_bias.repeat_interleave(T, dim=1).repeat_interleave(T, dim=2)

    assert token_bias.shape == (H, N_v * T, N_v * T)
    assert token_bias[0, :T,  :T ].eq(1.0).all(), "top-left block"
    assert token_bias[0, :T,  T: ].eq(2.0).all(), "top-right block"
    assert token_bias[0, T:,  :T ].eq(3.0).all(), "bottom-left block"
    assert token_bias[0, T:,  T: ].eq(4.0).all(), "bottom-right block"
    print("PASS test_token_expansion")


def test_full_bias_placement():
    """full_bias is non-zero only inside the object list region [st:ed, st:ed]."""
    B, H, N_edge = 1, 1, 3
    max_seq_len, T, N_v = 20, 3, 2
    st, ed = 5, 5 + N_v * T

    scene_mask = torch.tensor([[True, True, False, False, False]])
    assigned_ids = torch.tensor([[0, 1, 2, 3, 4]])  # identity

    bias_instance = torch.zeros(B, H, N_edge, N_edge)
    bias_instance[0, 0, 0, 1] = 0.9
    bias_instance[0, 0, 1, 0] = 0.8

    full_bias = torch.zeros(B, H, max_seq_len, max_seq_len)
    valid_ids_i = torch.where(scene_mask[0])[0]
    asgn_i = assigned_ids[0][valid_ids_i]
    in_gnn = asgn_i < N_edge
    safe_asgn = asgn_i.clamp(max=N_edge - 1)
    block_bias = bias_instance[0][:, safe_asgn, :][:, :, safe_asgn]
    gnn_mask_2d = in_gnn.float().unsqueeze(1) * in_gnn.float().unsqueeze(0)
    block_bias = block_bias * gnn_mask_2d.unsqueeze(0)
    token_bias = block_bias.repeat_interleave(T, dim=1).repeat_interleave(T, dim=2)
    full_bias[0, :, st:ed, st:ed] = token_bias

    assert full_bias[0, 0, :st, :].sum() == 0,          "before st: must be zero"
    assert full_bias[0, 0, ed:, :].sum() == 0,          "after ed: must be zero"
    assert full_bias[0, 0, :, :st].sum() == 0,          "left of st: must be zero"
    assert full_bias[0, 0, st:ed, st:ed].abs().sum() > 0, "object block: must be non-zero"
    assert full_bias[0, 0, st:st+T, st+T:ed].eq(0.9).all(), "block(0→1)=0.9"
    assert full_bias[0, 0, st+T:ed, st:st+T].eq(0.8).all(), "block(1→0)=0.8"
    print("PASS test_full_bias_placement")


def test_shape_guard():
    """Hook skips the bias when mask shape doesn't match (decode step)."""
    bias = torch.ones(1, 1, 10, 10)
    bias_store = {0: bias}

    def hook_logic(bias_store, layer_idx, mask):
        b = bias_store.get(layer_idx)
        if b is not None and mask is not None and mask.shape == b.shape:
            return mask + b
        return mask

    out = hook_logic(bias_store, 0, torch.zeros(1, 1, 10, 10))
    assert out.eq(1.0).all(), "prefill: bias must be added"

    out = hook_logic(bias_store, 0, torch.zeros(1, 1, 1, 10))
    assert out.eq(0.0).all(), "decode step: bias must NOT be added"

    out = hook_logic(bias_store, 99, torch.zeros(1, 1, 10, 10))
    assert out.eq(0.0).all(), "layer not in store: bias must NOT be added"
    print("PASS test_shape_guard")


def test_invalid_neighbors_zeroed():
    """Edges with neighbor_id == -1 contribute zero bias."""
    B, H, N_edge, K = 1, 1, 3, 3
    neighbor_ids = torch.tensor([[[2, -1, -1], [-1, -1, -1], [-1, -1, -1]]])
    edge_scalar = torch.ones(B, H, N_edge, K) * 5.0

    valid = (neighbor_ids >= 0).unsqueeze(1).float()
    edge_scalar = edge_scalar * valid

    nid = neighbor_ids.clamp(min=0)
    nid_exp = nid.unsqueeze(1).expand(-1, H, -1, -1)
    bias_instance = torch.zeros(B, H, N_edge, N_edge)
    bias_instance.scatter_add_(3, nid_exp, edge_scalar)

    assert approx(bias_instance[0,0,0,2].item(), 5.0), "valid edge kept"
    assert bias_instance[0,0,0,0].item() == 0.0, "clamped -1→0 but masked to 0"
    assert bias_instance[0,0,1,:].sum().item() == 0.0, "all-invalid row is zero"
    assert bias_instance[0,0,0,1].item() == 0.0, "no edge 0→1"
    print("PASS test_invalid_neighbors_zeroed")


if __name__ == "__main__":
    test_scatter()
    test_assigned_ids_vs_valid_ids()
    test_in_gnn_uses_feature_slots()
    test_token_expansion()
    test_full_bias_placement()
    test_shape_guard()
    test_invalid_neighbors_zeroed()
    print("\nAll tests passed.")
