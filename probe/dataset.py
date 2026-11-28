"""SameRoomProbeDataset

Loads HM3D multiroom scene data and pre-samples balanced same/diff-room
object pairs at init time.  No text annotations required — labels come
purely from room_ids.

Key design choices:
- Identity assigned_ids (no shuffle) so phys_idx == sequence-slot-idx.
  This makes position arithmetic in run.py trivial: slot_k = phys_k.
- n_pairs controls total dataset size; balanced 50/50 by construction.
- seed gives reproducible train/val splits.
"""
import random

import torch
from torch.utils.data import Dataset


class SameRoomProbeDataset(Dataset):

    def __init__(
        self,
        feat_file,
        img_feat_file,
        attr_file,
        edge_feat_file,
        room_info_file,
        n_pairs,            # total pairs (split 50/50 same/diff)
        seed=42,
        max_obj_num=100,
        edge_knn=4,
        verbose=True,
    ):
        self.max_obj_num = max_obj_num
        self.edge_knn    = edge_knn

        if verbose:
            print("Loading features …")
        raw_feats       = torch.load(feat_file,       map_location='cpu')
        raw_img         = torch.load(img_feat_file,   map_location='cpu')
        self.attributes = torch.load(attr_file,       map_location='cpu')
        self.edge_data  = torch.load(edge_feat_file,  map_location='cpu')
        self.room_info  = torch.load(room_info_file,  map_location='cpu')
        if verbose:
            print(f"  {len(self.room_info)} scenes loaded.")

        self.scene_feats, self.scene_img_feats, self.scene_masks = \
            self._prepare_scene_features(raw_feats, raw_img)

        rng = random.Random(seed)
        self.pairs = self._sample_pairs(n_pairs, rng)
        if verbose:
            n_same = sum(1 for *_, lbl in self.pairs if lbl == 1)
            print(f"  Sampled {len(self.pairs)} pairs "
                  f"({n_same} same-room, {len(self.pairs)-n_same} diff-room).")

    # ------------------------------------------------------------------
    def _prepare_scene_features(self, raw_feats, raw_img):
        """Assemble per-scene padded tensors from per-object feat dicts.

        Key format: '{scene_id}_{obj_id:02d}'
        Scene-id extraction: '_'.join(key.split('_')[:2])
        (Works for both ScanNet 'scene0000_00_01' and HM3D
         '00006-HkseAnWCgqk_sub002-sub003-sub004_01'.)
        """
        feat_dim     = next(iter(raw_feats.values())).shape[-1]
        img_feat_dim = next(iter(raw_img.values())).shape[-1]

        scan_ids = set('_'.join(k.split('_')[:2]) for k in raw_feats)

        scene_feats, scene_img_feats, scene_masks = {}, {}, {}
        for sid in scan_ids:
            if sid not in self.attributes:
                continue
            sa      = self.attributes[sid]
            obj_ids = list(sa.get('obj_ids', range(sa['locs'].shape[0])))
            obj_ids = obj_ids[:self.max_obj_num]

            feats_row, img_row, mask_row = [], [], []
            for oid in obj_ids:
                key = f"{sid}_{oid:02d}"
                feats_row.append(raw_feats.get(key, torch.zeros(feat_dim)))
                img_row.append(
                    raw_img.get(key, torch.zeros(img_feat_dim)).float()
                )
                mask_row.append(1)

            while len(feats_row) < self.max_obj_num:
                feats_row.append(torch.zeros(feat_dim))
                img_row.append(torch.zeros(img_feat_dim))
                mask_row.append(0)

            scene_feats[sid]     = torch.stack(feats_row)           # (N, D)
            scene_img_feats[sid] = torch.stack(img_row)             # (N, D)
            scene_masks[sid]     = torch.tensor(mask_row, dtype=torch.int)  # (N,)

        return scene_feats, scene_img_feats, scene_masks

    # ------------------------------------------------------------------
    def _sample_pairs(self, n_pairs, rng):
        all_same, all_diff = [], []

        for sid in self.room_info:
            if sid not in self.scene_masks:
                continue
            ri       = self.room_info[sid]
            raw_rids = ri['room_ids']           # (N_actual,) physical order
            mask     = self.scene_masks[sid]    # (max_obj,) int
            N_actual = min(len(raw_rids), int(mask.sum()), self.max_obj_num)

            for i in range(N_actual):
                if mask[i] == 0:
                    continue
                ri_r = raw_rids[i].item()
                if ri_r < 0:
                    continue
                for j in range(i + 1, N_actual):
                    if mask[j] == 0:
                        continue
                    rj_r = raw_rids[j].item()
                    if rj_r < 0:
                        continue
                    entry = (sid, i, j)
                    if ri_r == rj_r:
                        all_same.append(entry)
                    else:
                        all_diff.append(entry)

        n_each = min(n_pairs // 2, len(all_same), len(all_diff))
        if n_each == 0:
            raise RuntimeError(
                f"Not enough pairs: same={len(all_same)}, diff={len(all_diff)}"
            )
        rng.shuffle(all_same)
        rng.shuffle(all_diff)
        pairs = (
            [(s, i, j, 1) for s, i, j in all_same[:n_each]]
            + [(s, i, j, 0) for s, i, j in all_diff[:n_each]]
        )
        rng.shuffle(pairs)
        return pairs

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        scene_id, phys_i, phys_j, label = self.pairs[idx]

        scene_feat     = self.scene_feats[scene_id]         # (max_obj, D)
        scene_img_feat = self.scene_img_feats[scene_id]     # (max_obj, D)
        scene_mask     = self.scene_masks[scene_id]         # (max_obj,) int

        # Location attributes
        sa         = self.attributes[scene_id]
        scene_locs = sa['locs']
        if scene_locs.shape[0] > self.max_obj_num:
            scene_locs = scene_locs[:self.max_obj_num]
        elif scene_locs.shape[0] < self.max_obj_num:
            pad = torch.zeros(
                self.max_obj_num - scene_locs.shape[0], scene_locs.shape[1]
            )
            scene_locs = torch.cat([scene_locs, pad], dim=0)

        # Identity assigned_ids — slot j == phys j for all valid objects
        assigned_ids = torch.arange(self.max_obj_num)

        # Edge features
        if scene_id in self.edge_data:
            ed           = self.edge_data[scene_id]
            edge_feats   = ed['edge_feats']    # (N_edge, K, 512)
            neighbor_ids = ed['neighbor_ids']  # (N_edge, K)
            K      = edge_feats.shape[1]
            n_edge = edge_feats.shape[0]
            if n_edge < self.max_obj_num:
                edge_feats   = torch.cat(
                    [edge_feats,
                     torch.zeros(self.max_obj_num - n_edge, K, 512)], dim=0
                )
                neighbor_ids = torch.cat(
                    [neighbor_ids,
                     torch.full((self.max_obj_num - n_edge, K), -1, dtype=torch.long)], dim=0
                )
            elif n_edge > self.max_obj_num:
                edge_feats   = edge_feats[:self.max_obj_num]
                neighbor_ids = neighbor_ids[:self.max_obj_num].clone()
                neighbor_ids[neighbor_ids >= self.max_obj_num] = -1
        else:
            edge_feats   = torch.zeros(self.max_obj_num, self.edge_knn, 512)
            neighbor_ids = torch.full(
                (self.max_obj_num, self.edge_knn), -1, dtype=torch.long
            )

        # Room info
        ri       = self.room_info[scene_id]
        raw_rids = ri['room_ids']                           # (N_actual,)
        N_actual = min(len(raw_rids), self.max_obj_num)
        room_ids = torch.full((self.max_obj_num,), -1, dtype=torch.long)
        room_ids[:N_actual] = raw_rids[:N_actual]
        room_geo = ri['room_geo']                           # (R, 7)
        room_adj = ri['room_adj']                           # (R, R) bool

        return {
            'scene_id':       scene_id,
            'scene_feat':     scene_feat,
            'scene_img_feat': scene_img_feat,
            'scene_locs':     scene_locs,
            'scene_mask':     scene_mask,
            'assigned_ids':   assigned_ids,
            'edge_feats':     edge_feats,
            'neighbor_ids':   neighbor_ids,
            'room_ids':       room_ids,
            'room_geo':       room_geo,   # (R, 7)  — variable per scene
            'room_adj':       room_adj,   # (R, R)  — variable per scene
            'phys_i':         torch.tensor(phys_i, dtype=torch.long),
            'phys_j':         torch.tensor(phys_j, dtype=torch.long),
            'label':          torch.tensor(label,  dtype=torch.float32),
        }
