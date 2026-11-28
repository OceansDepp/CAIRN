"""Offline unit tests for CurriculumDistributedSampler.
No dataset or model loading required.  Run with:
    pytest tests/test_curriculum_sampler.py -v
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dataset.curriculum_sampler import CurriculumDistributedSampler

SN = list(range(100))       # 100 ScanNet indices
HM = list(range(100, 130))  # 30 HM3D indices
SCHEDULE = [
    {"epochs": 2, "scannet": 1.0, "hm3d": 0.0},
    {"epochs": 2, "scannet": 0.9, "hm3d": 0.1},
    {"epochs": 3, "scannet": 0.5, "hm3d": 0.5},
]


def make_sampler(**kwargs):
    defaults = dict(scannet_indices=SN, hm3d_indices=HM,
                    schedule=SCHEDULE, num_replicas=1, rank=0, seed=42)
    defaults.update(kwargs)
    return CurriculumDistributedSampler(**defaults)


# ---------------------------------------------------------------------------
# T1 — ratio counts per epoch
# ---------------------------------------------------------------------------
def test_t1_ratio_counts():
    sampler = make_sampler()
    sn_set = set(SN)
    for epoch, exp_sn_r in [(0, 1.0), (1, 1.0), (2, 0.9), (3, 0.9), (4, 0.5), (99, 0.5)]:
        sampler.set_epoch(epoch)
        indices = list(sampler)
        n_sn = sum(1 for i in indices if i in sn_set)
        assert len(indices) == len(SN), \
            f"epoch={epoch}: epoch_size={len(indices)} != {len(SN)}"
        expected_sn = round(len(SN) * exp_sn_r)
        assert n_sn == expected_sn, \
            f"epoch={epoch}: n_sn={n_sn} expected {expected_sn} (ratio={exp_sn_r})"


# ---------------------------------------------------------------------------
# T2 — DDP sharding: ranks see disjoint, non-overlapping indices
# ---------------------------------------------------------------------------
def test_t2_ddp_sharding():
    samplers = [
        make_sampler(num_replicas=2, rank=r) for r in range(2)
    ]
    for s in samplers:
        s.set_epoch(2)   # mixed epoch (sn=0.9, hm=0.1)

    idx0 = list(samplers[0])
    idx1 = list(samplers[1])

    # Each rank gets exactly ceil(epoch_size/2) indices
    per_rank = -(-len(SN) // 2)  # ceil division
    assert len(idx0) == per_rank, f"rank0 len={len(idx0)} expected={per_rank}"
    assert len(idx1) == per_rank, f"rank1 len={len(idx1)} expected={per_rank}"

    # No overlap (indices may repeat due to circular oversampling, but
    # DDP pad means ranks don't share positions — check set overlap is ≤1 pad)
    overlap = set(idx0) & set(idx1)
    assert len(overlap) <= 1, f"ranks share indices: {overlap}"


# ---------------------------------------------------------------------------
# T3 — Circular oversampling: n_hm > |hm|
# ---------------------------------------------------------------------------
def test_t3_circular_oversampling():
    # epoch 4: sn=0.5 → n_sn=50, n_hm=50; but |hm|=30 → must oversample
    sampler = make_sampler()
    sampler.set_epoch(4)
    indices = list(sampler)
    hm_set = set(HM)
    hm_drawn = [i for i in indices if i in hm_set]
    assert len(hm_drawn) == 50, f"expected 50 hm samples, got {len(hm_drawn)}"
    assert all(i in hm_set for i in hm_drawn), "non-HM index in HM draw"


# ---------------------------------------------------------------------------
# T4 — Empty schedule guard (bug fix)
# ---------------------------------------------------------------------------
def test_t4_empty_schedule():
    sampler = CurriculumDistributedSampler(
        scannet_indices=SN, hm3d_indices=HM,
        schedule=[], num_replicas=1, rank=0, seed=42,
    )
    sampler.set_epoch(0)
    indices = list(sampler)   # must not crash
    sn_set = set(SN)
    assert all(i in sn_set for i in indices), \
        "empty schedule should return all-ScanNet"
    assert len(indices) == len(SN)


# ---------------------------------------------------------------------------
# T5 — Reproducibility: same epoch → same indices
# ---------------------------------------------------------------------------
def test_t5_reproducibility():
    sampler = make_sampler()
    sampler.set_epoch(3)
    a = list(sampler)
    b = list(sampler)
    assert a == b, "same epoch should produce identical index sequence"


# ---------------------------------------------------------------------------
# T6 — epoch_size equals |ScanNet| regardless of HM3D pool size
# ---------------------------------------------------------------------------
def test_t6_epoch_size():
    sampler = make_sampler()
    assert sampler.epoch_size == len(SN)
    assert len(sampler) == len(SN)   # __len__


if __name__ == "__main__":
    for name, fn in [
        ("T1 ratio counts", test_t1_ratio_counts),
        ("T2 DDP sharding", test_t2_ddp_sharding),
        ("T3 circular oversampling", test_t3_circular_oversampling),
        ("T4 empty schedule guard", test_t4_empty_schedule),
        ("T5 reproducibility", test_t5_reproducibility),
        ("T6 epoch size", test_t6_epoch_size),
    ]:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")
