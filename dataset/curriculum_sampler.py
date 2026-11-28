"""
CurriculumDistributedSampler
============================
Drop-in replacement for DistributedSampler that mixes ScanNet and HM3D
samples at a ratio that evolves according to a per-epoch schedule.

Epoch size is fixed to len(scannet_indices) so the number of optimizer
steps per epoch — and therefore the LR cosine schedule — is unaffected
by the curriculum stage.

Config example (in run.sh, passed as CLI overrides):
    curriculum.hm3d_train_tag  "hm3drefer_mr#hm3dcap_mr#hm3d_typeI#hm3d_obj_align"
    curriculum.schedule        '[{"epochs":3,"scannet":1.0,"hm3d":0.0},{"epochs":2,"scannet":0.9,"hm3d":0.1},{"epochs":5,"scannet":0.5,"hm3d":0.5}]'
"""

import math
import logging

import torch
from torch.utils.data import Sampler

logger = logging.getLogger(__name__)


class CurriculumDistributedSampler(Sampler):
    """
    Mixes ScanNet and HM3D indices at a ratio that follows a curriculum
    schedule.  Each stage specifies how many epochs it runs and the
    scannet / hm3d fractions (must sum to 1.0).  The last stage repeats
    indefinitely if training continues beyond the schedule.

    Args:
        scannet_indices: indices into the combined dataset for ScanNet samples.
        hm3d_indices:    indices into the combined dataset for HM3D samples.
        schedule:        list of dicts with keys:
                           epochs  – how many epochs this stage lasts
                           scannet – fraction of epoch drawn from ScanNet
                           hm3d    – fraction of epoch drawn from HM3D
        num_replicas:    DDP world size (1 for single-GPU).
        rank:            DDP rank (0 for single-GPU).
        seed:            base random seed; actual seed = seed + epoch * 31337.
    """

    def __init__(self, scannet_indices, hm3d_indices, schedule,
                 num_replicas=1, rank=0, seed=42):
        self.sn           = list(scannet_indices)
        self.hm           = list(hm3d_indices)
        self.schedule     = schedule
        self.num_replicas = num_replicas
        self.rank         = rank
        self.seed         = seed
        self.epoch        = 0
        # Fixed epoch size = full ScanNet pass; keeps LR schedule stable.
        self.epoch_size   = len(self.sn)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _ratios(self):
        """Return (scannet_ratio, hm3d_ratio) for the current epoch."""
        if not self.schedule:
            return 1.0, 0.0
        elapsed = 0
        for stage in self.schedule:
            elapsed += int(stage['epochs'])
            if self.epoch < elapsed:
                return float(stage['scannet']), float(stage['hm3d'])
        last = self.schedule[-1]
        return float(last['scannet']), float(last['hm3d'])

    def __iter__(self):
        sn_r, hm_r = self._ratios()
        n_sn = round(self.epoch_size * sn_r)
        n_hm = self.epoch_size - n_sn   # complement ensures exact epoch_size

        if self.rank == 0:
            logger.info(
                f"[CurriculumSampler] epoch={self.epoch}  "
                f"scannet={sn_r:.2f} ({n_sn}/{len(self.sn)})  "
                f"hm3d={hm_r:.2f} ({n_hm}/{len(self.hm)})"
            )

        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch * 31337)

        def _sample(pool, n):
            """Draw n indices from pool; oversample circularly if n > len(pool)."""
            if n == 0 or not pool:
                return []
            perm = torch.randperm(len(pool), generator=g).tolist()
            if n <= len(pool):
                return [pool[i] for i in perm[:n]]
            out = []
            while len(out) < n:
                out.extend([pool[i] for i in perm])
                perm = torch.randperm(len(pool), generator=g).tolist()
            return out[:n]

        indices = _sample(self.sn, n_sn) + _sample(self.hm, n_hm)

        # Global shuffle so batches interleave both domains.
        perm = torch.randperm(len(indices), generator=g).tolist()
        indices = [indices[i] for i in perm]

        # Pad to be evenly divisible by num_replicas.
        per_rank = math.ceil(len(indices) / self.num_replicas)
        total    = per_rank * self.num_replicas
        indices  = indices + indices[:total - len(indices)]

        start = self.rank * per_rank
        return iter(indices[start: start + per_rank])

    def __len__(self):
        return math.ceil(self.epoch_size / self.num_replicas)
