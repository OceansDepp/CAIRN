import logging
import os
import random
from torch.utils.data import Dataset
import torch
import glob
from torch.nn.utils.rnn import pad_sequence
import re

logger = logging.getLogger(__name__)


class BaseDataset(Dataset):

    def __init__(self):
        self.media_type = "point_cloud"
        self.anno = None
        self.attributes = None
        self.feats = None
        self.img_feats = None
        self.scene_feats = None
        self.scene_img_feats = None
        self.scene_masks = None
        self.feat_dim = 1024
        self.img_feat_dim = 1024
        self.max_obj_num = 100
        # >>> edge features (VL-SAT) >>>
        self.edge_data = None   # dict[scene_id -> {edge_feats, neighbor_ids, ...}]
        self.edge_knn = 0
        # <<< edge features <<<
        # >>> hierarchy (room-level) >>>
        self.room_info = None   # dict[scene_id -> {room_ids, room_geo, room_adj}]
        self.use_hierarchy = False
        # <<< hierarchy <<<

    def __getitem__(self, index):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError
    
    def prepare_scene_features(self):
        if self.feats is not None:
            scan_ids = set('_'.join(x.split('_')[:2]) for x in self.feats.keys())
        else:
            scan_ids = set('_'.join(x.split('_')[:2]) for x in self.img_feats.keys())
        scene_feats = {}
        scene_img_feats = {}
        scene_masks = {}
        unwanted_words = ["wall", "ceiling", "floor", "object", "item"]
        for scan_id in scan_ids:
            if scan_id not in self.attributes:
                continue
            scene_attr = self.attributes[scan_id]
            if 'obj_ids' in scene_attr:
                obj_ids = scene_attr['obj_ids']
            else:
                # Use locs row count as actual object count (objects list may be longer)
                actual_count = scene_attr['locs'].shape[0] if 'locs' in scene_attr else self.max_obj_num
                obj_ids = list(range(actual_count))
            # Truncate to max_obj_num (largest objects come first from pcd_all sorting)
            obj_ids = obj_ids[:self.max_obj_num]
            scene_feat = []
            scene_img_feat = []
            scene_mask = []
            for _i, _id in enumerate(obj_ids):
                item_id = '_'.join([scan_id, f'{_id:02}'])
                if self.feats is None or item_id not in self.feats:
                    scene_feat.append(torch.zeros(self.feat_dim))
                else:
                    scene_feat.append(self.feats[item_id])
                if self.img_feats is None or item_id not in self.img_feats:
                    scene_img_feat.append(torch.zeros(self.img_feat_dim))
                else:
                    scene_img_feat.append(self.img_feats[item_id].float())
                scene_mask.append(1)
            # Pad to max_obj_num
            while len(scene_feat) < self.max_obj_num:
                scene_feat.append(torch.zeros(self.feat_dim))
                scene_img_feat.append(torch.zeros(self.img_feat_dim))
                scene_mask.append(0)
            scene_feat = torch.stack(scene_feat, dim=0)
            scene_img_feat = torch.stack(scene_img_feat, dim=0)
            scene_mask = torch.tensor(scene_mask, dtype=torch.int)
            scene_feats[scan_id] = scene_feat
            scene_img_feats[scan_id] = scene_img_feat
            scene_masks[scan_id] = scene_mask
        return scene_feats, scene_img_feats, scene_masks

    def get_anno(self, index):
        scene_id = self.anno[index]["scene_id"]
        if self.attributes is not None:
            scene_attr = self.attributes[scene_id]
            scene_locs = scene_attr["locs"]
            # Truncate/pad locs to max_obj_num
            if scene_locs.shape[0] > self.max_obj_num:
                scene_locs = scene_locs[:self.max_obj_num]
            elif scene_locs.shape[0] < self.max_obj_num:
                pad = torch.zeros(self.max_obj_num - scene_locs.shape[0], scene_locs.shape[1], dtype=scene_locs.dtype)
                scene_locs = torch.cat([scene_locs, pad], dim=0)
        else:
            scene_locs = torch.randn((1, 6))
        scene_feat = self.scene_feats[scene_id]
        if scene_feat.ndim == 1:
            scene_feat = scene_feat.unsqueeze(0)
        scene_img_feat = self.scene_img_feats[scene_id] if self.scene_img_feats is not None else torch.zeros((scene_feat.shape[0], self.img_feat_dim))
        scene_mask = self.scene_masks[scene_id] if self.scene_masks is not None else torch.ones(scene_feat.shape[0], dtype=torch.int)
        # Only permute within the valid range so padding slots are never shuffled
        # into positions referenced by captions (fixes HM3D where N_actual < max_obj_num)
        N_actual = int(scene_mask.sum()) if scene_mask is not None else self.max_obj_num
        N_actual = min(N_actual, self.max_obj_num)
        assigned_ids = torch.arange(self.max_obj_num)
        assigned_ids[:N_actual] = torch.randperm(N_actual)
        # >>> edge features >>>
        if self.edge_data is not None and scene_id in self.edge_data:
            sd = self.edge_data[scene_id]
            edge_feats = sd["edge_feats"]        # (N, K, 512)
            neighbor_ids = sd["neighbor_ids"]     # (N, K)
            # Align edge data to max_obj_num (pad if fewer, truncate if more)
            n_edge = edge_feats.shape[0]
            if n_edge < self.max_obj_num:
                K = edge_feats.shape[1]
                edge_feats = torch.cat([edge_feats, torch.zeros(self.max_obj_num - n_edge, K, 512)], dim=0)
                neighbor_ids = torch.cat([neighbor_ids, torch.full((self.max_obj_num - n_edge, K), -1, dtype=torch.long)], dim=0)
            elif n_edge > self.max_obj_num:
                edge_feats   = edge_feats[:self.max_obj_num]
                neighbor_ids = neighbor_ids[:self.max_obj_num].clone()
                neighbor_ids[neighbor_ids >= self.max_obj_num] = -1  # truncated objects → invalid
        else:
            n = scene_feat.shape[0]
            edge_feats = torch.zeros(n, self.edge_knn, 512)
            neighbor_ids = torch.full((n, self.edge_knn), -1, dtype=torch.long)
        # <<< edge features <<<
        # >>> hierarchy (room-level) >>>
        if self.use_hierarchy:
            if self.room_info is not None and scene_id in self.room_info:
                ri = self.room_info[scene_id]
                raw_ids = ri['room_ids']                       # (N_actual,)
                N_actual = min(len(raw_ids), self.max_obj_num)
                room_ids = torch.full((self.max_obj_num,), -1, dtype=torch.long)
                room_ids[:N_actual] = raw_ids[:N_actual]
                room_geo = ri['room_geo']                      # (R, 7)
                room_adj = ri['room_adj']                      # (R, R) bool
            else:
                # Fallback: single room, all objects assigned to room 0
                room_ids = torch.zeros(self.max_obj_num, dtype=torch.long)
                # Compute AABB from scene_locs (center ± size/2)
                locs_valid = scene_locs[scene_mask.bool()] if scene_mask.sum() > 0 else scene_locs[:1]
                centers = locs_valid[:, :3]
                sizes   = locs_valid[:, 3:6]
                mn = (centers - sizes / 2).min(0).values
                mx = (centers + sizes / 2).max(0).values
                centroid    = (mn + mx) / 2
                half_extent = (mx - mn) / 2
                log_vol     = (mx - mn).prod().clamp(min=1e-6).log().unsqueeze(0)
                room_geo    = torch.cat([centroid, half_extent, log_vol]).unsqueeze(0)  # (1, 7)
                room_adj    = torch.zeros(1, 1, dtype=torch.bool)
        else:
            room_ids = room_geo = room_adj = None
        # <<< hierarchy <<<
        return scene_id, scene_feat, scene_img_feat, scene_mask, scene_locs, assigned_ids, edge_feats, neighbor_ids, room_ids, room_geo, room_adj
    

def update_caption(caption, assigned_ids):
    new_ids = {int(assigned_id): i for i, assigned_id in enumerate(assigned_ids)}
    id_format = "<OBJ\\d{3}>"
    for match in re.finditer(id_format, caption):
        idx = match.start()
        old_id = int(caption[idx+4:idx+7])
        new_id = int(new_ids[old_id])
        caption = caption[:idx+4] + f"{new_id:03}" + caption[idx+7:]
    return caption


def recover_caption(caption, assigned_ids):
    id_format = "<OBJ\\d{3}>"
    for match in re.finditer(id_format, caption):
        idx = match.start()
        new_id = int(caption[idx+4:idx+7])
        try:
            old_id = int(assigned_ids[new_id])
        except:
            old_id = random.randint(0, len(assigned_ids)-1)
        caption = caption[:idx+4] + f"{old_id:03}" + caption[idx+7:]
    return caption


if __name__ == "__main__":
    caption = "<OBJ001> <OBJ002>"
    assigned_ids = torch.randperm(5)
    print(assigned_ids)
    caption = update_caption(caption, assigned_ids)
    print(caption)
    caption = recover_caption(caption, assigned_ids)
    print(caption)