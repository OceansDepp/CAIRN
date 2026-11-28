"""Offline unit tests for hierarchy logic (A–H).

Verifies _apply_room_partitioned_mask, _compute_room_bias, _build_room_tokens
with a fully deterministic synthetic fixture. No model load, no GPU required.

Run with: python tests/test_hierarchy_alignment.py
"""
import sys, math
import torch
import torch.nn as nn

sys.path.insert(0, '.')
from models.cairn import Cairn

# ── Fixture ───────────────────────────────────────────────────────────────────
# Dimensions
N_obj, K, R, T, H = 6, 1, 3, 2, 1
max_obj       = 10
hidden        = 8
llm_dim       = 16

room_ids     = torch.tensor([0, 0, 1, 1, 2, 2, -1,-1,-1,-1])   # phys→room
assigned_ids = torch.tensor([4, 2, 0, 5, 3, 1,  6, 7, 8, 9])   # slot→phys
scene_mask   = torch.tensor([1, 1, 1, 1, 1, 1,  0, 0, 0, 0], dtype=torch.bool)

# Sequence rooms per slot (derived from above):
#   slot 0 → phys4 → r2
#   slot 1 → phys2 → r1
#   slot 2 → phys0 → r0
#   slot 3 → phys5 → r2
#   slot 4 → phys3 → r1
#   slot 5 → phys1 → r0
# So sequence rooms = [r2, r1, r0, r2, r1, r0]

# Sequence layout: block_st=1, obj_st=4, obj_ed=16
block_st, obj_st, obj_ed = 1, 4, 16
# [0]      p0
# [1]      room0 token  (block_st+0*K)
# [2]      room1 token  (block_st+1*K)
# [3]      room2 token  (block_st+2*K)
# [4:6]   slot0 (phys4, r2)
# [6:8]   slot1 (phys2, r1)
# [8:10]  slot2 (phys0, r0)
# [10:12] slot3 (phys5, r2)
# [12:14] slot4 (phys3, r1)
# [14:16] slot5 (phys1, r0)

# Object positions: offset from centroids so feat_5d is never all-zero
# phys0=[1,0,0], phys1=[0,1,0] in room0 (centroid [0,0,0])
# phys2=[11,0,0], phys3=[10,1,0] in room1 (centroid [10,0,0])
# phys4=[21,0,0], phys5=[20,1,0] in room2 (centroid [20,0,0])
scene_locs = torch.zeros(1, max_obj, 6)
for phys, cx, cy in [(0,1,0),(1,0,1),(2,11,0),(3,10,1),(4,21,0),(5,20,1)]:
    scene_locs[0, phys, :3] = torch.tensor([float(cx), float(cy), 0.0])
    scene_locs[0, phys, 3:] = torch.tensor([1.0, 1.0, 1.0])

# Room geometry: centroid, half-extents, extra scalar
room_geo = torch.tensor([
    [ 0., 0., 0., 0.5, 0.5, 0.5, 0.],   # room0
    [10., 0., 0., 0.5, 0.5, 0.5, 0.],   # room1
    [20., 0., 0., 0.5, 0.5, 0.5, 0.],   # room2
])

# Adjacency: r0↔r1, r1↔r2 (not r0↔r2)
room_adj = torch.tensor([
    [False, True,  False],
    [True,  False, True ],
    [False, True,  False],
])

min_dtype = torch.finfo(torch.float32).min


# ── Stub ─────────────────────────────────────────────────────────────────────

class HierarchyStub:
    """Minimal stub that holds only the attributes the three hierarchy methods
    read from `self`."""
    room_n_slots = K
    n_bias_heads = H

    def __init__(self):
        self.room_obj_bias_proj  = nn.Linear(5, H, bias=False)
        self.room_room_bias_proj = nn.Linear(4, H, bias=False)
        self.room_pool_q         = nn.Embedding(K, hidden)
        self.room_pool_k         = nn.Linear(hidden, hidden, bias=False)
        self.room_token_proj     = nn.Linear(hidden + 8, llm_dim, bias=False)
        self.room_type_embed     = nn.Parameter(torch.zeros(K, llm_dim))

        # Extract only the dist component (index 3 of 5d / index 3 of 4d).
        # dist is always positive, so output is always non-zero for any pair.
        nn.init.zeros_(self.room_obj_bias_proj.weight)
        self.room_obj_bias_proj.weight.data[:, 3] = 1.0   # (H=1, 5) → pick dist

        nn.init.zeros_(self.room_room_bias_proj.weight)
        self.room_room_bias_proj.weight.data[:, 3] = 1.0  # (H=1, 4) → pick dist

        # ones_ for pooling / projection (makes pool_k = mean of sum-of-features)
        nn.init.ones_(self.room_pool_q.weight)
        nn.init.ones_(self.room_pool_k.weight)
        nn.init.ones_(self.room_token_proj.weight)

    _apply_room_partitioned_mask = Cairn._apply_room_partitioned_mask
    _compute_room_bias           = Cairn._compute_room_bias
    _build_room_tokens           = Cairn._build_room_tokens


stub = HierarchyStub()

# ── Helpers ───────────────────────────────────────────────────────────────────

def _fresh_causal_mask(S=20):
    """Full (1,1,S,S) additive mask initialised to min_dtype (all blocked)."""
    return torch.full((1, 1, S, S), min_dtype)


def _apply_mask(causal_mask, aids=assigned_ids):
    stub._apply_room_partitioned_mask(
        causal_mask, 0, room_ids, scene_mask,
        obj_st, obj_ed, block_st, min_dtype,
        assigned_ids_i=aids,
    )


def _compute_bias(aids=assigned_ids.unsqueeze(0)):
    S = 20
    return stub._compute_room_bias(
        room_ids.unsqueeze(0),
        [room_geo],
        [room_adj],
        [R * K],
        [(obj_st, obj_ed)],
        scene_locs,
        scene_mask.unsqueeze(0),
        S, torch.device('cpu'), torch.float32,
        assigned_ids_batch=aids,
    )


# ── Test A — Same-room mask matrix ────────────────────────────────────────────

def test_A():
    print("TEST A — same-room mask matrix (exact token-level)")

    S = 20
    causal_mask = _fresh_causal_mask(S)
    _apply_mask(causal_mask)

    m = causal_mask[0, 0]   # (S, S)

    # Expected sequence rooms (slot order): [r2, r1, r0, r2, r1, r0]
    seq_rooms = torch.tensor([2, 1, 0, 2, 1, 0])   # per slot
    same_room_slot = (seq_rooms.unsqueeze(0) == seq_rooms.unsqueeze(1))  # (6,6)
    # Expand to token level T=2
    expected = same_room_slot.repeat_interleave(T, 0).repeat_interleave(T, 1)  # (12,12)

    obj_block = m[obj_st:obj_ed, obj_st:obj_ed]  # (12,12)

    for r_tok in range(obj_ed - obj_st):
        for c_tok in range(obj_ed - obj_st):
            got     = obj_block[r_tok, c_tok].item()
            expect0 = 0.0 if expected[r_tok, c_tok] else min_dtype
            assert got == expect0, (
                f"obj_block[{r_tok},{c_tok}] = {got:.3e}, expected {expect0:.3e}"
            )

    # Room-room block: all 0
    rr = m[block_st:obj_st, block_st:obj_st]
    assert float(rr.max()) == 0.0 and float(rr.min()) == 0.0, \
        f"room-room block not all-zero: min={float(rr.min()):.3e} max={float(rr.max()):.3e}"

    # Room↔obj blocks: all 0 (rule 2)
    ro = m[block_st:obj_st, obj_st:obj_ed]
    assert float(ro.max()) == 0.0 and float(ro.min()) == 0.0, \
        f"room→obj block not all-zero: min={float(ro.min()):.3e} max={float(ro.max()):.3e}"
    or_ = m[obj_st:obj_ed, block_st:obj_st]
    assert float(or_.max()) == 0.0 and float(or_.min()) == 0.0, \
        f"obj→room block not all-zero: min={float(or_.min()):.3e} max={float(or_.max()):.3e}"

    print("  → PASS")


# ── Test B — Room-obj bias sparsity ──────────────────────────────────────────

def test_B():
    print("TEST B — room-obj bias sparsity (correct spans, symmetric)")

    full_bias = _compute_bias()
    b = full_bias[0, 0]   # (S=20, S=20)

    # Membership map (room_tok_index_in_seq, obj_slot_j):
    #   room0 → slots {2,5}  ⟹  tok pairs: (1, 8:10) and (1, 14:16)
    #   room1 → slots {1,4}  ⟹  tok pairs: (2, 6:8)  and (2, 12:14)
    #   room2 → slots {0,3}  ⟹  tok pairs: (3, 4:6)  and (3, 10:12)
    membership = {
        1: [(8,10), (14,16)],   # room0 tok=1
        2: [(6,8),  (12,14)],   # room1 tok=2
        3: [(4,6),  (10,12)],   # room2 tok=3
    }

    for r_tok, spans in membership.items():
        for (cs, ce) in spans:
            # membership pair: must be non-zero
            assert b[r_tok, cs:ce].abs().max() > 1e-6, \
                f"Membership bias zero at room_tok={r_tok} obj_cols=[{cs}:{ce}]"
            # symmetry
            assert (b[r_tok, cs:ce] - b[cs:ce, r_tok]).abs().max() < 1e-6, \
                f"Bias not symmetric at room_tok={r_tok} obj_cols=[{cs}:{ce}]"

        # All OTHER obj-span columns in this room row must be zero
        all_zero = b[r_tok, obj_st:obj_ed].clone()
        for (cs, ce) in spans:
            all_zero[cs - obj_st: ce - obj_st] = 0.0
        assert all_zero.abs().max() < 1e-6, \
            f"Non-member obj col has non-zero bias in room_tok row={r_tok}: {all_zero}"

    print("  → PASS")


# ── Test C — Room-room bias (adjacency-gated) ─────────────────────────────────

def test_C():
    print("TEST C — room-room bias (adjacency-gated)")

    full_bias = _compute_bias()
    b = full_bias[0, 0]

    # r0↔r1 adjacent: tok=1 ↔ tok=2
    assert b[1, 2].abs().item() > 1e-6, "r0↔r1 adjacent but bias=0"
    assert b[2, 1].abs().item() > 1e-6, "r0↔r1 adjacent but bias=0 (symmetric)"
    # r1↔r2 adjacent: tok=2 ↔ tok=3
    assert b[2, 3].abs().item() > 1e-6, "r1↔r2 adjacent but bias=0"
    assert b[3, 2].abs().item() > 1e-6, "r1↔r2 adjacent but bias=0 (symmetric)"
    # r0↔r2 NOT adjacent: tok=1 ↔ tok=3
    assert b[1, 3].abs().item() < 1e-6, f"r0↔r2 not adjacent but bias={b[1,3].item():.3e}"
    assert b[3, 1].abs().item() < 1e-6, f"r0↔r2 not adjacent but bias={b[3,1].item():.3e}"

    print("  → PASS")


# ── Test G — Identity permutation ────────────────────────────────────────────

def test_G():
    print("TEST G — identity permutation (explicit expected tensors)")

    aids_id = torch.arange(max_obj)

    # With identity: slot j → phys j → room_ids[j]
    # valid slots 0..5: room_ids[0..5] = [0,0,1,1,2,2]
    # Sequence rooms: [r0, r0, r1, r1, r2, r2]
    seq_rooms_id = torch.tensor([0, 0, 1, 1, 2, 2])
    same_id = (seq_rooms_id.unsqueeze(0) == seq_rooms_id.unsqueeze(1))
    expected_id = same_id.repeat_interleave(T, 0).repeat_interleave(T, 1)

    # Mask check
    S = 20
    cm = _fresh_causal_mask(S)
    _apply_mask(cm, aids=aids_id)
    obj_block = cm[0, 0, obj_st:obj_ed, obj_st:obj_ed]
    for r in range(N_obj * T):
        for c in range(N_obj * T):
            got     = obj_block[r, c].item()
            expect0 = 0.0 if expected_id[r, c] else min_dtype
            assert got == expect0, \
                f"Identity mask obj_block[{r},{c}]={got:.3e} expected {expect0:.3e}"

    # Bias check: room0 ↔ slots{0,1}, room1 ↔ slots{2,3}, room2 ↔ slots{4,5}
    # room0 tok=1 → slots 0,1 → obj_cols 4:6, 6:8
    # room1 tok=2 → slots 2,3 → obj_cols 8:10, 10:12
    # room2 tok=3 → slots 4,5 → obj_cols 12:14, 14:16
    fb = _compute_bias(aids=aids_id.unsqueeze(0))
    b = fb[0, 0]

    id_membership = {
        1: [(4,6),  (6,8)],
        2: [(8,10), (10,12)],
        3: [(12,14),(14,16)],
    }
    for r_tok, spans in id_membership.items():
        for (cs, ce) in spans:
            assert b[r_tok, cs:ce].abs().max() > 1e-6, \
                f"Identity: membership bias zero at room_tok={r_tok} cols=[{cs}:{ce}]"
        # non-members zero
        check = b[r_tok, obj_st:obj_ed].clone()
        for (cs, ce) in spans:
            check[cs - obj_st: ce - obj_st] = 0.0
        assert check.abs().max() < 1e-6, \
            f"Identity: non-member obj has non-zero bias in room_tok row={r_tok}"

    print("  → PASS")


# ── Test F — Unassigned objects ───────────────────────────────────────────────

def test_F():
    print("TEST F — unassigned objects (sentinel group)")

    # phys4, phys5 now unassigned
    room_ids_unassigned = torch.tensor([0, 0, 1, 1, -1, -1, -1,-1,-1,-1])
    # With original assigned_ids:
    #   slot0 → phys4 → r=-1 (unassigned)
    #   slot1 → phys2 → r=1
    #   slot2 → phys0 → r=0
    #   slot3 → phys5 → r=-1 (unassigned)
    #   slot4 → phys3 → r=1
    #   slot5 → phys1 → r=0
    # Groups: sentinel={0,3}, r1={1,4}, r0={2,5}

    S = 20
    cm = _fresh_causal_mask(S)
    stub._apply_room_partitioned_mask(
        cm, 0, room_ids_unassigned, scene_mask,
        obj_st, obj_ed, block_st, min_dtype,
        assigned_ids_i=assigned_ids,
    )
    obj_block = cm[0, 0, obj_st:obj_ed, obj_st:obj_ed]

    # Build expected same-room: sentinel=R=3, r1=1, r0=0, r1=1, r0=0 in slot order
    seq_rooms_u = torch.tensor([3, 1, 0, 3, 1, 0])
    same_u = (seq_rooms_u.unsqueeze(0) == seq_rooms_u.unsqueeze(1))
    expected_u = same_u.repeat_interleave(T, 0).repeat_interleave(T, 1)

    for r in range(N_obj * T):
        for c in range(N_obj * T):
            got     = obj_block[r, c].item()
            expect0 = 0.0 if expected_u[r, c] else min_dtype
            assert got == expect0, \
                f"Unassigned mask obj_block[{r},{c}]={got:.3e} expected {expect0:.3e}"

    # Rule 2: all obj↔room slots still open
    ro = cm[0, 0, obj_st:obj_ed, block_st:obj_st]
    assert float(ro.max()) == 0.0 and float(ro.min()) == 0.0, \
        "obj→room block not all-zero with unassigned objs"
    or_ = cm[0, 0, block_st:obj_st, obj_st:obj_ed]
    assert float(or_.max()) == 0.0 and float(or_.min()) == 0.0, \
        "room→obj block not all-zero with unassigned objs"

    # Bias: unassigned slots should receive no bias
    # Assign bias with unassigned room_ids
    fb = stub._compute_room_bias(
        room_ids_unassigned.unsqueeze(0),
        [room_geo],
        [room_adj],
        [R * K],
        [(obj_st, obj_ed)],
        scene_locs,
        scene_mask.unsqueeze(0),
        S, torch.device('cpu'), torch.float32,
        assigned_ids_batch=assigned_ids.unsqueeze(0),
    )
    b = fb[0, 0]
    # slot0 (j=0, tok 4:6) and slot3 (j=3, tok 10:12) are unassigned → no room membership bias
    for r_tok in range(block_st, obj_st):
        assert b[r_tok, 4:6].abs().max() < 1e-6, \
            f"Unassigned slot0 has bias at room_tok={r_tok}"
        assert b[r_tok, 10:12].abs().max() < 1e-6, \
            f"Unassigned slot3 has bias at room_tok={r_tok}"

    print("  → PASS")


# ── Test E — N_v × T consistency ─────────────────────────────────────────────

def test_E():
    print("TEST E — N_v × T consistency")

    N_v = int(scene_mask.sum().item())
    T_check = (obj_ed - obj_st) // N_v
    assert (obj_ed - obj_st) % N_v == 0, \
        f"(obj_ed-obj_st)={obj_ed-obj_st} not divisible by N_v={N_v}"
    assert T_check == T, f"T_check={T_check} != T={T}"
    assert N_v == N_obj, f"N_v={N_v} != N_obj={N_obj}"

    print("  → PASS")


# ── Test D — _build_room_tokens pool purity ───────────────────────────────────

def test_D():
    print("TEST D — _build_room_tokens pool purity (orthogonal basis)")

    # Orthogonal room signals: phys{0,1}→e_0, phys{2,3}→e_1, phys{4,5}→e_2
    gnn_feats = torch.zeros(N_obj, hidden)
    gnn_feats[0, 0] = gnn_feats[1, 0] = 1.0   # room0 members (phys0,1)
    gnn_feats[2, 1] = gnn_feats[3, 1] = 1.0   # room1 members (phys2,3)
    gnn_feats[4, 2] = gnn_feats[5, 2] = 1.0   # room2 members (phys4,5)

    # _build_room_tokens takes physical-indexed feats (GNN runs before permutation)
    room_tokens = stub._build_room_tokens(
        gnn_feats,
        room_ids[:N_obj],   # (6,) — physical room assignment
        room_geo,
        scene_mask[:N_obj].bool(),
        torch.device('cpu'),
    )  # expected shape: (R*K=3, llm_dim=16)

    assert room_tokens.shape == (R * K, llm_dim), \
        f"Shape mismatch: {tuple(room_tokens.shape)} != ({R*K}, {llm_dim})"

    # All three room tokens must be mutually distinct
    t0, t1, t2 = room_tokens[0], room_tokens[1], room_tokens[2]
    assert not torch.allclose(t0, t1, atol=1e-4), "room0 and room1 tokens are identical"
    assert not torch.allclose(t0, t2, atol=1e-4), "room0 and room2 tokens are identical"
    assert not torch.allclose(t1, t2, atol=1e-4), "room1 and room2 tokens are identical"

    print("  → PASS")


# ── Test H — Bias-support ⊆ mask-attend ──────────────────────────────────────

def test_H():
    print("TEST H — bias-support ⊆ mask-attend")

    S = 20
    causal_mask = _fresh_causal_mask(S)
    _apply_mask(causal_mask)
    full_bias = _compute_bias()

    room_obj_quad_mask = causal_mask[0, 0, block_st:obj_st, obj_st:obj_ed]  # (R, N_v*T)
    room_obj_quad_bias = full_bias[0, 0, block_st:obj_st, obj_st:obj_ed]

    mask_attend = room_obj_quad_mask == 0.0          # True where attention is allowed
    bias_nz     = room_obj_quad_bias.abs() > 1e-6   # True where bias is non-zero

    # Invariant: no bias where mask blocks
    violation = (~mask_attend & bias_nz).sum().item()
    assert violation == 0, f"Bias placed where mask blocks: {violation} cells"

    # Membership pairs must have non-zero bias
    # room-tok row indices in quad (rows relative to block_st):
    #   room0 at tok=1 → row 0; room1 at tok=2 → row 1; room2 at tok=3 → row 2
    # obj col indices in quad (cols relative to obj_st=4):
    #   slot2 (8:10) → 4:6; slot5 (14:16) → 10:12  [room0]
    #   slot1 (6:8)  → 2:4; slot4 (12:14) → 8:10   [room1]
    #   slot0 (4:6)  → 0:2; slot3 (10:12) → 6:8    [room2]
    assert bias_nz[0, 4:6].all(),   "room0 ↔ slot2 membership bias is zero"
    assert bias_nz[0, 10:12].all(), "room0 ↔ slot5 membership bias is zero"
    assert bias_nz[1, 2:4].all(),   "room1 ↔ slot1 membership bias is zero"
    assert bias_nz[1, 8:10].all(),  "room1 ↔ slot4 membership bias is zero"
    assert bias_nz[2, 0:2].all(),   "room2 ↔ slot0 membership bias is zero"
    assert bias_nz[2, 6:8].all(),   "room2 ↔ slot3 membership bias is zero"

    print("  → PASS")


# ── Run all tests ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 60)
    print("Hierarchy logic unit tests (A–H)")
    print("=" * 60)

    test_E()   # cheapest: pure arithmetic
    test_A()
    test_B()
    test_C()
    test_G()
    test_F()
    test_D()
    test_H()

    print()
    print("=" * 60)
    print("All tests PASSED.")
