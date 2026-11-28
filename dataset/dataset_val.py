import logging
import os
import json

import numpy as np
import torch

from dataset.base_dataset import BaseDataset, update_caption
import glob
import random
from prompts.prompts import obj_caption_wid_prompt
from torch.nn.utils.rnn import pad_sequence

logger = logging.getLogger(__name__)


class ValDataset(BaseDataset):

    cached_feats = {}

    def __init__(self, ann_list, dataset_name, config, **kwargs):
        super().__init__()
        self.dataset_name = dataset_name
        self.feat_dim = config.model.input_dim
        self.img_feat_dim = config.model.img_input_dim
        self.max_obj_num = config.model.max_obj_num

        feat_file, img_feat_file, attribute_file, anno_file = ann_list[:4]
        self.attributes = torch.load(attribute_file, map_location='cpu') if attribute_file is not None else None
        self.anno = json.load(open(anno_file, 'r'))
        before = len(self.anno)
        self.anno = [a for a in self.anno if int(a.get('obj_id', 0)) < self.max_obj_num]
        if len(self.anno) < before:
            logger.warning(f"[{dataset_name}] filtered {before - len(self.anno)}/{before} val samples with obj_id >= {self.max_obj_num}")

        # >>> edge features (VL-SAT) >>>
        edge_feat_file = getattr(config, 'edge_feat_val_file', None)
        if edge_feat_file and os.path.exists(edge_feat_file):
            if edge_feat_file in ValDataset.cached_feats:
                self.edge_data = ValDataset.cached_feats[edge_feat_file]
            else:
                logger.info("Loading edge features from %s", edge_feat_file)
                self.edge_data = torch.load(edge_feat_file, map_location='cpu')
                ValDataset.cached_feats[edge_feat_file] = self.edge_data
            sample_scene = next(iter(self.edge_data.values()))
            self.edge_knn = sample_scene["neighbor_ids"].shape[1]
        # Merge HM3D edge features so XR tasks (HM3D scene IDs) also get edge data
        for extra_key in ('hm3d_edge_feat_file', 'hm3d_mr_edge_feat_file'):
            extra_file = getattr(config, extra_key, None)
            if extra_file and os.path.exists(extra_file):
                if extra_file in ValDataset.cached_feats:
                    extra_edge = ValDataset.cached_feats[extra_file]
                else:
                    logger.info("Loading HM3D edge features from %s", extra_file)
                    extra_edge = torch.load(extra_file, map_location='cpu')
                    ValDataset.cached_feats[extra_file] = extra_edge
                if self.edge_data is None:
                    self.edge_data = extra_edge
                    sample_scene = next(iter(self.edge_data.values()))
                    self.edge_knn = sample_scene["neighbor_ids"].shape[1]
                else:
                    self.edge_data = {**self.edge_data, **extra_edge}
        # <<< edge features <<<
        # >>> hierarchy (room-level) >>>
        self.use_hierarchy = getattr(config.model, 'use_hierarchy', False)
        if self.use_hierarchy and attribute_file is not None:
            room_info_file = attribute_file.replace('_attributes.pt', '_room_info.pt')
            if room_info_file in ValDataset.cached_feats:
                self.room_info = ValDataset.cached_feats[room_info_file]
            elif os.path.exists(room_info_file):
                logger.info("Loading room info from %s", room_info_file)
                self.room_info = torch.load(room_info_file, map_location='cpu')
                ValDataset.cached_feats[room_info_file] = self.room_info
            else:
                # Without this file every scene collapses to a single room, which
                # silently disables the hierarchy the config just asked for. Fail
                # loudly instead of reporting numbers from a different model.
                raise FileNotFoundError(
                    f"use_hierarchy=True but room info is missing: {room_info_file}\n"
                    f"Its path is derived from the attribute file by replacing "
                    f"'_attributes.pt' with '_room_info.pt', so it is easy to miss when "
                    f"staging data. It ships with the released annotations -- check that "
                    f"ANNO_ROOT is complete, or set model.use_hierarchy=False."
                )
        # <<< hierarchy <<<

        if feat_file in ValDataset.cached_feats and img_feat_file in ValDataset.cached_feats:
            self.scene_feats, self.scene_masks = ValDataset.cached_feats[feat_file]
            self.scene_img_feats = ValDataset.cached_feats[img_feat_file]
        else:
            if feat_file is not None and os.path.exists(feat_file):
                self.feats = torch.load(feat_file, map_location='cpu')
            else:
                self.feats = None
            if img_feat_file is not None and os.path.exists(img_feat_file):
                self.img_feats = torch.load(img_feat_file, map_location='cpu')
            else:
                self.img_feats = None
            if self.attributes is None:
                self.scene_feats = self.feats
                self.scene_img_feats = self.scene_masks = None
            else:
                self.scene_feats, self.scene_img_feats, self.scene_masks = self.prepare_scene_features()
            ValDataset.cached_feats[feat_file] = (self.scene_feats, self.scene_masks)
            ValDataset.cached_feats[img_feat_file] = self.scene_img_feats

    def __len__(self):
        return len(self.anno)

    def __getitem__(self, index):
        scene_id, scene_feat, scene_img_feat, scene_mask, scene_locs, assigned_ids, edge_feats, neighbor_ids, room_ids, room_geo, room_adj = self.get_anno(index)
        obj_id = int(self.anno[index].get('obj_id', 0))
        pred_id = int(self.anno[index].get('pred_id', 0))
        type_info = int(self.anno[index].get('sqa_type', 0))
        if 'sqa_type' in self.anno[index]:
            type_info = self.anno[index]['sqa_type']
        elif 'eval_type' in self.anno[index]:
            type_info = self.anno[index]['eval_type'] 
        elif 'type_info' in self.anno[index]:
            type_info = self.anno[index]['type_info']
        if 'prompt' not in self.anno[index]:
            prompt = random.choice(obj_caption_wid_prompt).replace('<id>', f"<OBJ{obj_id:03}>")
        else:
            prompt = self.anno[index]["prompt"]
        ref_captions = self.anno[index]["ref_captions"].copy() if "ref_captions" in self.anno[index] else []
        qid = self.anno[index]["qid"] if "qid" in self.anno[index] else 0
        return scene_feat, scene_img_feat, scene_mask, scene_locs, obj_id, assigned_ids, prompt, ref_captions, scene_id, qid, pred_id, type_info, edge_feats, neighbor_ids, room_ids, room_geo, room_adj


def val_collate_fn(batch):
    scene_feats, scene_img_feats, scene_masks, scene_locs, obj_ids, assigned_ids, prompts, ref_captions, scene_ids, qids, pred_ids, type_infos, edge_feats, neighbor_ids, room_ids, room_geos, room_adjs = zip(*batch)
    batch_scene_feat = pad_sequence(scene_feats, batch_first=True)
    batch_scene_img_feat = pad_sequence(scene_img_feats, batch_first=True)
    batch_scene_mask = pad_sequence(scene_masks, batch_first=True).to(torch.bool)
    batch_scene_locs = pad_sequence(scene_locs, batch_first=True)
    batch_assigned_ids = pad_sequence(assigned_ids, batch_first=True)
    obj_ids = torch.tensor(obj_ids)
    pred_ids = torch.tensor(pred_ids)
    # >>> edge features (N may vary across feature files — pad to max) >>>
    K = edge_feats[0].shape[1]
    if K == 0:
        batch_edge_feats = torch.stack(edge_feats, dim=0)
        batch_neighbor_ids = torch.stack(neighbor_ids, dim=0)
    else:
        batch_edge_feats = pad_sequence([e.view(e.shape[0], -1) for e in edge_feats], batch_first=True)
        batch_edge_feats = batch_edge_feats.view(batch_edge_feats.shape[0], -1, K, edge_feats[0].shape[2])
        batch_neighbor_ids = pad_sequence(neighbor_ids, batch_first=True, padding_value=-1)
    # <<< edge features <<<
    # >>> hierarchy (room-level) >>>
    result = {
        "scene_feat": batch_scene_feat,
        "scene_img_feat": batch_scene_img_feat,
        "scene_locs": batch_scene_locs,
        "scene_mask": batch_scene_mask,
        "assigned_ids": batch_assigned_ids,
        "obj_ids": obj_ids,
        "custom_prompt": prompts,
        "ref_captions": ref_captions,
        "scene_id": scene_ids,
        "qid": qids,
        "pred_ids": pred_ids,
        "type_infos": type_infos,
        # >>> edge features >>>
        "edge_feats": batch_edge_feats,
        "neighbor_ids": batch_neighbor_ids,
        # <<< edge features <<<
    }
    if room_ids[0] is not None:
        result["room_ids"]  = torch.stack(room_ids, dim=0)   # (B, max_obj_num)
        result["room_geo"]  = list(room_geos)                 # list of (R_i, 7)
        result["room_adj"]  = list(room_adjs)                 # list of (R_i, R_i) bool
    # <<< hierarchy <<<
    return result

