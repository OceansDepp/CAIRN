"""Phase 0: Batch-level check — no model instantiation needed.

Confirms:
  1. assigned_ids is non-identity (permutation actually shuffles objects)
  2. room_ids[slot] != room_ids[assigned_ids[slot]] in most scenes
     (i.e. looking up room by slot-index vs. by physical-id gives different answers)

NOTE: ScanNet is always single-room (all room_ids=0) so mismatch is trivially 0.
      Must use HM3D multi-room data to see the bug.

Run:
    cd <repo root>
    python tests/room_phase0.py
"""
import sys
sys.path.insert(0, '.')

import torch
from scripts.config import anno_root, train_file_dict
from dataset.dataset_train import TrainDataset, train_collate_fn

# Minimal config stub — no model load
class _ModelCfg:
    max_obj_num   = 200
    use_hierarchy = True
    input_dim     = 1024
    img_input_dim = 1024
    attr_dim      = 512
    gnn_enabled   = False
    edge_knn      = 4

class _Cfg:
    model     = _ModelCfg()
    anno_root = anno_root
    edge_feat_train_file = None   # skip edge loading for speed

# Use HM3D multi-room data — ScanNet is single-room and always gives mismatch=0
ds = TrainDataset(
    # Any HM3D multi-room tag works here; they share the same stitched
    # feature/attribute files, and the check only needs multi-room room_ids.
    ann_list=train_file_dict['hm3drefer_mr'],
    config=_Cfg(),
)

N_TEST = 20
n_nonidentity   = 0
n_mismatch      = 0
mismatch_ratios = []

for k in range(N_TEST):
    item  = ds[k]
    item2 = ds[(k + 1) % len(ds)]
    batch = train_collate_fn([item, item2])

    if 'room_ids' not in batch:
        print(f"scene {k}: room_ids not in batch (hierarchy not enabled?), skip")
        continue

    a    = batch['assigned_ids'][0]    # (max_obj_num,)  slot → phys
    r    = batch['room_ids'][0]        # (max_obj_num,)  phys → room
    mask = batch['scene_mask'][0].bool()
    v    = torch.where(mask)[0]        # valid slot indices (= sorted phys IDs for ScanNet)
    N_v  = v.shape[0]

    if N_v < 2:
        print(f"scene {k}: N_v={N_v}, skip")
        continue

    # Boundary checks
    assert v.max().item() < r.shape[0],       "slot index out of room_ids range"
    assert a[v].max().item() < r.shape[0],    "phys index out of room_ids range"
    phys = a[v]
    assert phys.unique().numel() == phys.numel(), "assigned_ids not a permutation!"

    is_identity = (a[v] == v).all().item()
    if not is_identity:
        n_nonidentity += 1

    # Bug check:
    #   r_slot = room_ids[slot_idx]          ← what current code uses
    #   r_phys = room_ids[assigned_ids[slot]] ← what it SHOULD use
    r_slot = r[v]
    r_phys = r[a[v]]
    n_mis  = (r_slot != r_phys).sum().item()
    ratio  = n_mis / N_v

    if k < 3:
        print(f"\n--- scene {k}  N_v={N_v}  identity={is_identity}  mismatch={n_mis}/{N_v} ---")
        print(f"{'j':>3} | {'slot':>4} | {'phys':>4} | {'r_slot':>6} | {'r_phys':>6} | {'ok?':>5}")
        for j in range(min(10, N_v)):
            rs, rp = r_slot[j].item(), r_phys[j].item()
            ok = 'OK' if rs == rp else 'WRONG'
            print(f"{j:>3} | {v[j].item():>4} | {a[v[j]].item():>4} | {rs:>6} | {rp:>6} | {ok:>5}")

    if n_mis > 0:
        n_mismatch += 1
    mismatch_ratios.append(ratio)

print(f"\n=== Phase 0 Summary ({N_TEST} scenes) ===")
print(f"non-identity assigned_ids : {n_nonidentity}/{N_TEST}")
print(f"scenes with mismatch > 0  : {n_mismatch}/{N_TEST}")
if mismatch_ratios:
    print(f"avg mismatch ratio        : {sum(mismatch_ratios)/len(mismatch_ratios):.3f}")
    print(f"max mismatch ratio        : {max(mismatch_ratios):.3f}")
    print()
    if n_mismatch > 0:
        print("DATA CHECK: slot-based vs phys-based room lookup differ (expected for shuffled multi-room data).")
        print("FIX in cairn.py: _apply_room_partitioned_mask and _compute_room_bias now use")
        print("  room_ids[assigned_ids[slot]]  (phys-based, correct)")
        print("  instead of room_ids[slot]     (slot-based, was wrong)")
    else:
        print("No mismatch — single-room data or identity permutation (check dataset).")
