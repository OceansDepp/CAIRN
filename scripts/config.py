# ========================= data ==========================
anno_root = __import__('os').environ.get("ANNO_ROOT", "annotations")

pc_encoder = "uni3d"
segmentor = "mask3d"
version = ""

gt_feat_file = f"{anno_root}/scannet_gt_{pc_encoder}_feats.pt"
seg_feat_file = f"{anno_root}/scannet_{segmentor}_{pc_encoder}_feats.pt"
seg_all_feat_file = f"{anno_root}/scannet_{segmentor}_{pc_encoder}_feats_all.pt"
gt_img_feat_file = f"{anno_root}/scannet_gt_videofeats.pt"
seg_img_feat_file = f"{anno_root}/scannet_{segmentor}_videofeats.pt"
seg_all_img_feat_file = f"{anno_root}/scannet_{segmentor}_videofeats_all.pt"
edge_knn = 4
edge_feat_train_file = f"{anno_root}/scannet_{segmentor}_train_edge_features_k{edge_knn}.pt"
edge_feat_val_file = f"{anno_root}/scannet_{segmentor}_val_edge_features_k{edge_knn}.pt"

# >>> HM3D feature files >>>
hm3d_feat_file = f"{anno_root}/hm3d_uni3d_feats.pt"
hm3d_img_feat_file = f"{anno_root}/hm3d_img_feats.pt"
hm3d_attr_file = f"{anno_root}/hm3d_attributes.pt"
hm3d_mr_feat_file = f"{anno_root}/hm3d_multiroom_uni3d_feats.pt"
hm3d_mr_img_feat_file = f"{anno_root}/hm3d_multiroom_img_feats.pt"
hm3d_mr_attr_file = f"{anno_root}/hm3d_multiroom_attributes.pt"
hm3d_edge_feat_file = f"{anno_root}/hm3d_edge_features_k{edge_knn}.pt"
hm3d_mr_edge_feat_file = f"{anno_root}/hm3d_multiroom_edge_features_k{edge_knn}.pt"
# <<< HM3D feature files <<<

gt_train_attr_file = f"{anno_root}/scannet_train_attributes.pt"
gt_val_attr_file = f"{anno_root}/scannet_val_attributes.pt"
seg_train_attr_file = f"{anno_root}/scannet_{segmentor}_train_attributes.pt"
seg_val_attr_file = f"{anno_root}/scannet_{segmentor}_val_attributes.pt"
seg_all_attr_file = f"{anno_root}/scannet_{segmentor}_all_attributes.pt"

# ---- auxiliary eval files (derived from anno_root) ----
scan2cap_val_corpus_file = f"{anno_root}/scan2cap_val_corpus.json"
scanrefer_lookup_file    = f"{anno_root}/scanrefer_unique_multiple_lookup.json"
scannet_labels_file      = f"{anno_root}/scannet/scannetv2-labels.combined.tsv"
scanrefer_filtered_file  = f"{anno_root}/scanrefer/ScanRefer_filtered.json"

# ========================= train mode ==========================
# "baseline" : Cairn baseline, no GNN
# "gnn"      : Cairn + GNN + graph_relation QAs
train_mode = "gnn"

_base_tasks = "scanrefer#scan2cap#scanqa#sqa3d#multi3dref#nr3d_caption#obj_align"
_base_val   = "scanrefer#scan2cap#scanqa#sqa3d#multi3dref"

_mode_config = {
    "baseline": {
        "train_tag": _base_tasks + "#graph_relation",
        "val_tag":   _base_val + "#graph_relation",
        "gnn":       False,
    },
    "gnn": {
        "train_tag": _base_tasks + "#graph_relation",
        "val_tag":   _base_val + "#graph_relation",
        "gnn":       True,
    },
}

assert train_mode in _mode_config, f"Unknown train_mode: {train_mode}. Choose from {list(_mode_config.keys())}"
train_tag   = _mode_config[train_mode]["train_tag"]
val_tag     = _mode_config[train_mode]["val_tag"]
_gnn_on     = _mode_config[train_mode]["gnn"]

train_file_dict = {
    'scanrefer': [
        seg_feat_file,
        seg_img_feat_file,
        seg_train_attr_file,
        f"{anno_root}/scanrefer_{segmentor}_train{version}.json"
    ],
    'scanrefer_location': [
        seg_feat_file,
        seg_img_feat_file,
        seg_train_attr_file,
        f"{anno_root}/scanrefer_{segmentor}_train_location{version}.json"
    ],
    'nr3d_seg': [
        seg_feat_file,
        seg_img_feat_file,
        seg_train_attr_file,
        f"{anno_root}/nr3d_{segmentor}_train{version}.json"
    ],
    'sr3d_seg': [
        seg_feat_file,
        seg_img_feat_file,
        seg_train_attr_file,
        f"{anno_root}/sr3d_{segmentor}_train{version}.json"
    ],
    'nr3d': [
        gt_feat_file,
        gt_img_feat_file,
        gt_train_attr_file,
        f"{anno_root}/nr3d_train{version}.json"
    ],
    'sr3d': [
        gt_feat_file,
        gt_img_feat_file,
        gt_train_attr_file,
        f"{anno_root}/sr3d_train{version}.json"
    ],
    'scan2cap': [
        seg_feat_file,
        seg_img_feat_file,
        seg_train_attr_file,
        f"{anno_root}/scan2cap_{segmentor}_train{version}.json"
    ],
    'scan2cap_location': [
        seg_feat_file,
        seg_img_feat_file,
        seg_train_attr_file,
        f"{anno_root}/scan2cap_{segmentor}_train_location{version}.json"
    ],
    'nr3d_caption': [
        seg_feat_file,
        seg_img_feat_file,
        seg_train_attr_file,
        f"{anno_root}/nr3d_caption_{segmentor}_train{version}.json"
    ],
    'obj_align': [
        seg_feat_file,
        seg_img_feat_file,
        seg_train_attr_file,
        f"{anno_root}/obj_align_{segmentor}_train{version}.json"
    ],
    'scanqa': [
        seg_feat_file,
        seg_img_feat_file,
        seg_train_attr_file,
        f"{anno_root}/scanqa_train.json"
    ],
    'sqa3d': [
        seg_feat_file,
        seg_img_feat_file,
        seg_train_attr_file,
        f"{anno_root}/sqa3d_train.json"
    ],
    'multi3dref': [
        seg_feat_file,
        seg_img_feat_file,
        seg_train_attr_file,
        f"{anno_root}/multi3dref_{segmentor}_train{version}.json"
    ],
    'multi3dref_location': [
        seg_feat_file,
        seg_img_feat_file,
        seg_train_attr_file,
        f"{anno_root}/multi3dref_{segmentor}_train_location{version}.json"
    ],
    'scannet_caption': [
        seg_feat_file,
        seg_img_feat_file,
        seg_train_attr_file,
        f"{anno_root}/scannet_caption_{segmentor}_train{version}.json"
    ],
    'scannet_region_caption': [
        seg_feat_file,
        seg_img_feat_file,
        seg_train_attr_file,
        f"{anno_root}/scannet_region_caption_{segmentor}_train{version}.json",
    ],
    # >>> GNN: graph relation QAs >>>
    'graph_relation': [
        seg_feat_file,
        seg_img_feat_file,
        seg_train_attr_file,
        f"{anno_root}/graph_relation_train.json",
    ],
    # <<< GNN <<<
    # >>> 10% subset for quick iteration >>>
    'scanrefer_sub10': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/scanrefer_{segmentor}_train_sub10.json"],
    'scan2cap_sub10': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/scan2cap_{segmentor}_train_sub10.json"],
    'scanqa_sub10': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/scanqa_train_sub10.json"],
    'sqa3d_sub10': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/sqa3d_train_sub10.json"],
    'multi3dref_sub10': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/multi3dref_{segmentor}_train_sub10.json"],
    'nr3d_caption_sub10': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/nr3d_caption_{segmentor}_train_sub10.json"],
    'obj_align_sub10': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/obj_align_{segmentor}_train_sub10.json"],
    'graph_relation_sub10': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/graph_relation_train_sub10.json"],
    # <<< 10% subset <<<
    # >>> 5% subset for quick iteration >>>
    'scanrefer_sub5': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/scanrefer_{segmentor}_train_sub5.json"],
    'scan2cap_sub5': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/scan2cap_{segmentor}_train_sub5.json"],
    'scanqa_sub5': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/scanqa_train_sub5.json"],
    'sqa3d_sub5': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/sqa3d_train_sub5.json"],
    'multi3dref_sub5': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/multi3dref_{segmentor}_train_sub5.json"],
    'nr3d_caption_sub5': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/nr3d_caption_{segmentor}_train_sub5.json"],
    'obj_align_sub5': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/obj_align_{segmentor}_train_sub5.json"],
    'graph_relation_sub5': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/graph_relation_train_sub5.json"],
    # <<< 5% subset <<<
    # >>> 30% subset for quick iteration >>>
    'scanrefer_sub30': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/scanrefer_{segmentor}_train_sub30.json"],
    'scan2cap_sub30': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/scan2cap_{segmentor}_train_sub30.json"],
    'scanqa_sub30': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/scanqa_train_sub30.json"],
    'sqa3d_sub30': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/sqa3d_train_sub30.json"],
    'multi3dref_sub30': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/multi3dref_{segmentor}_train_sub30.json"],
    'nr3d_caption_sub30': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/nr3d_caption_{segmentor}_train_sub30.json"],
    'obj_align_sub30': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/obj_align_{segmentor}_train_sub30.json"],
    'graph_relation_sub30': [seg_feat_file, seg_img_feat_file, seg_train_attr_file, f"{anno_root}/graph_relation_train_sub30.json"],
    # <<< 30% subset <<<
    # >>> HM3D single-room tasks >>>
    'xr_qa_sr': [hm3d_feat_file, hm3d_img_feat_file, hm3d_attr_file, f"{anno_root}/xr_qa_sr_train.json"],
    'xr_scene_caption_sr': [hm3d_feat_file, hm3d_img_feat_file, hm3d_attr_file, f"{anno_root}/xr_scene_caption_sr_train.json"],
    'xr_embodied_planning_sr': [hm3d_feat_file, hm3d_img_feat_file, hm3d_attr_file, f"{anno_root}/xr_embodied_planning_sr_train.json"],
    # <<< HM3D single-room tasks <<<
    # >>> HM3D multi-room tasks >>>
    'xr_qa_mr': [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/xr_qa_mr_train.json"],
    'xr_scene_caption_mr': [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/xr_scene_caption_mr_train.json"],
    'xr_embodied_planning_mr': [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/xr_embodied_planning_mr_train.json"],
    # <<< HM3D multi-room tasks <<<
    # >>> HM3D annotation pipeline tasks >>>
    'hm3drefer_mr':  [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/hm3drefer_mr_train.json"],
    'hm3dcap_mr':    [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/hm3dcap_mr_train.json"],
    'hm3d_typeI':    [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/hm3d_typeI_train.json"],
    'hm3d_typeII':   [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/hm3d_typeII_train.json"],
    'hm3d_typeIII':  [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/hm3d_typeIII_train.json"],
    'hm3d_typeIV':   [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/hm3d_typeIV_train.json"],
    'hm3d_obj_align':       [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file,
                              f"{anno_root}/hm3d_obj_align_train.json"],
    'hm3d_obj_align_sub30': [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file,
                              f"{anno_root}/hm3d_obj_align_train_sub30.json"],
    # <<< HM3D annotation pipeline tasks <<<
}

val_file_dict = {
    'scanqa': [
        seg_feat_file,
        seg_img_feat_file,
        seg_val_attr_file,
        f"{anno_root}/scanqa_val.json"
    ],
    'scanqa_test': [
        seg_all_feat_file,
        seg_all_img_feat_file,
        seg_all_attr_file,
        f"{anno_root}/scanqa_test.json"
    ],
    'scanrefer': [
        seg_feat_file,
        seg_img_feat_file,
        seg_val_attr_file,
        f"{anno_root}/scanrefer_{segmentor}_val{version}.json"
    ],
    'scanrefer_test': [
        seg_all_feat_file,
        seg_all_img_feat_file,
        seg_all_attr_file,
        f"{anno_root}/scanrefer_{segmentor}_test{version}.json"
    ],
    'scanrefer_location': [
        seg_feat_file,
        seg_img_feat_file,
        seg_val_attr_file,
        f"{anno_root}/scanrefer_{segmentor}_val_location{version}.json"
    ],
    'nr3d': [
        gt_feat_file,
        gt_img_feat_file,
        gt_val_attr_file,
        f"{anno_root}/nr3d_val{version}.json"
    ],
    'nr3d_seg': [
        seg_feat_file,
        seg_img_feat_file,
        seg_val_attr_file,
        f"{anno_root}/nr3d_{segmentor}_val{version}.json"
    ],
    'sr3d': [
        gt_feat_file,
        gt_img_feat_file,
        gt_val_attr_file,
        f"{anno_root}/sr3d_val{version}.json"
    ],
    'sr3d_seg': [
        seg_feat_file,
        seg_img_feat_file,
        seg_val_attr_file,
        f"{anno_root}/sr3d_{segmentor}_val{version}.json"
    ],
    'scan2cap': [
        seg_feat_file,
        seg_img_feat_file,
        seg_val_attr_file,
        f"{anno_root}/scan2cap_{segmentor}_val{version}.json"
    ],
    'scan2cap_test': [
        seg_all_feat_file,
        seg_all_img_feat_file,
        seg_all_attr_file,
        f"{anno_root}/scan2cap_{segmentor}_test{version}.json"
    ],
    'scan2cap_location': [
        seg_feat_file,
        seg_img_feat_file,
        seg_val_attr_file,
        f"{anno_root}/scan2cap_{segmentor}_val_location{version}.json"
    ],
    'sqa3d': [
        seg_feat_file,
        seg_img_feat_file,
        seg_val_attr_file,
        f"{anno_root}/sqa3d_val.json"
    ],
    'sqa3d_test': [
        seg_all_feat_file,
        seg_all_img_feat_file,
        seg_all_attr_file,
        f"{anno_root}/sqa3d_test.json"
    ],
    'multi3dref': [
        seg_feat_file,
        seg_img_feat_file,
        seg_val_attr_file,
        f"{anno_root}/multi3dref_{segmentor}_val{version}.json"
    ],
    'multi3dref_location': [
        seg_feat_file,
        seg_img_feat_file,
        seg_val_attr_file,
        f"{anno_root}/multi3dref_{segmentor}_val_location{version}.json"
    ],
    # >>> GNN: graph relation QAs >>>
    'graph_relation': [
        seg_feat_file,
        seg_img_feat_file,
        seg_val_attr_file,
        f"{anno_root}/graph_relation_val.json",
    ],
    # <<< GNN <<<
    # >>> 10% subset for quick iteration >>>
    'scanrefer_sub10': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/scanrefer_{segmentor}_val_sub10.json"],
    'scan2cap_sub10': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/scan2cap_{segmentor}_val_sub10.json"],
    'scanqa_sub10': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/scanqa_val_sub10.json"],
    'sqa3d_sub10': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/sqa3d_val_sub10.json"],
    'multi3dref_sub10': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/multi3dref_{segmentor}_val_sub10.json"],
    'graph_relation_sub10': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/graph_relation_val_sub10.json"],
    # <<< 10% subset <<<
    # >>> 5% subset for quick iteration >>>
    'scanrefer_sub5': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/scanrefer_{segmentor}_val_sub5.json"],
    'scan2cap_sub5': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/scan2cap_{segmentor}_val_sub5.json"],
    'scanqa_sub5': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/scanqa_val_sub5.json"],
    'sqa3d_sub5': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/sqa3d_val_sub5.json"],
    'multi3dref_sub5': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/multi3dref_{segmentor}_val_sub5.json"],
    'graph_relation_sub5': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/graph_relation_val_sub5.json"],
    # <<< 5% subset <<<
    # >>> 30% subset for quick iteration >>>
    'scanrefer_sub30': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/scanrefer_{segmentor}_val_sub30.json"],
    'scan2cap_sub30': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/scan2cap_{segmentor}_val_sub30.json"],
    'scanqa_sub30': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/scanqa_val_sub30.json"],
    'sqa3d_sub30': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/sqa3d_val_sub30.json"],
    'multi3dref_sub30': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/multi3dref_{segmentor}_val_sub30.json"],
    'graph_relation_sub30': [seg_feat_file, seg_img_feat_file, seg_val_attr_file, f"{anno_root}/graph_relation_val_sub30.json"],
    # <<< 30% subset <<<
    # >>> HM3D single-room tasks >>>
    'xr_qa_sr': [hm3d_feat_file, hm3d_img_feat_file, hm3d_attr_file, f"{anno_root}/xr_qa_sr_val.json"],
    'xr_scene_caption_sr': [hm3d_feat_file, hm3d_img_feat_file, hm3d_attr_file, f"{anno_root}/xr_scene_caption_sr_val.json"],
    'xr_embodied_planning_sr': [hm3d_feat_file, hm3d_img_feat_file, hm3d_attr_file, f"{anno_root}/xr_embodied_planning_sr_val.json"],
    # <<< HM3D single-room tasks <<<
    # >>> HM3D multi-room tasks >>>
    'xr_qa_mr': [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/xr_qa_mr_val.json"],
    'xr_scene_caption_mr': [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/xr_scene_caption_mr_val.json"],
    'xr_embodied_planning_mr': [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/xr_embodied_planning_mr_val.json"],
    # <<< HM3D multi-room tasks <<<
    # >>> HM3D annotation pipeline tasks >>>
    'hm3drefer_mr':  [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/hm3drefer_mr_val.json"],
    'hm3dcap_mr':    [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/hm3dcap_mr_val.json"],
    'hm3d_typeI':    [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/hm3d_typeI_val.json"],
    'hm3d_typeII':   [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/hm3d_typeII_val.json"],
    'hm3d_typeIII':  [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/hm3d_typeIII_val.json"],
    'hm3d_typeIV':   [hm3d_mr_feat_file, hm3d_mr_img_feat_file, hm3d_mr_attr_file, f"{anno_root}/hm3d_typeIV_val.json"],
    # <<< HM3D annotation pipeline tasks <<<
}


num_workers = 32
batch_size = 32


# ========================= model ==========================
# All backbones load through AutoModelForCausalLM + AutoTokenizer.
# bidirection=True is implemented with a prefill-hook in generate().
#
# end_sym may be a str (single stop) or a list of str (try each in order at decode time).
# The first element is appended to training answers.
#
# Per-backbone settings
# ──────────────────────────────────────────────────────────────────────────────
#  Qwen3-8B:
#    llm_model_path="Qwen/Qwen3-8B"
#    end_sym="<|im_end|>",  role=("user", "assistant")
#
#  LLaMA-3.1-8B (base):
#    llm_model_path="/path/to/Meta-Llama-3.1-8B"
#    end_sym="<|end_of_text|>",  role=("user", "assistant")
#    n_bias_heads=1 or 32   (num_attention_heads=32, num_key_value_heads=8)
#
#  LLaMA-3.1-8B-Instruct:
#    llm_model_path="/path/to/Meta-Llama-3.1-8B-Instruct"
#    end_sym=["<|eot_id|>", "<|end_of_text|>"],  role=("user", "assistant")
#    (generate() may stop at either token; list ensures correct decode truncation)
#
#  Gemma-3-4B (base / pt):
#    llm_model_path="/path/to/gemma-3-4b-pt"
#    end_sym="<eos>",   role=("user", "model")
#    n_bias_heads: check config.num_attention_heads at runtime via check_llm_backbone.py
#    NOTE: Gemma-3 uses 5:1 local:global attention pattern; edge-bias hooks
#          automatically skip sliding-window layers (see _register_bias_hooks).
#
#  Gemma-3-4B-IT (instruct):
#    llm_model_path="/path/to/gemma-3-4b-it"
#    end_sym=["<end_of_turn>", "<eos>"],  role=("user", "model")
# ──────────────────────────────────────────────────────────────────────────────
model = dict(
    llm_model_path="Qwen/Qwen3-8B",     # HuggingFace model name or local path
    input_dim=1024,
    img_input_dim=1024,
    attr_dim=512,
    scene_dim=256,
    pos_dim=128,
    encoder_num_layers=3,
    low_resource=False,
    system_path="prompts/system.txt",
    instruction_path="prompts/instruction.txt",
    max_txt_len=64,
    end_sym="<|im_end|>",               # see the per-backbone notes above
    role=("user", "assistant"),
    add_img_token=True,
    use_lora=True,
    train_emb=True,
    train_img_proj=False,
    max_obj_num=200,
    bidirection=False,
    use_objid=True,
    # >>> GNN >>>
    gnn_enabled=_gnn_on,
    gnn_hidden_dim=512,
    gnn_num_layers=2,
    gnn_aggregation='mean',   # 'mean' | 'cross_attn'
    # <<< GNN <<<
    # >>> Attn bias >>>
    # Edge-conditioned attention bias injected into the first n_bias_layers LLM layers.
    # n_bias_heads: 1 = scalar bias broadcast to all heads;
    #               set to num_attention_heads (e.g. 32 for Qwen3-8B) for per-head bias.
    #               Any other value will raise an assertion error at init.
    # edge_bias_mode: 'geo'       — delta_xyz + distance (4d), spatial routing prior
    #                 'vlsat'     — raw VL-SAT features (512d), semantic routing
    #                 'geo+vlsat' — concat of both (516d)
    n_bias_layers=4,
    n_bias_heads=1,
    edge_bias_mode='geo+vlsat',
    # <<< Attn bias <<<
    # >>> Semantic object reordering (inference-only) >>>
    obj_reorder=True,   # reorder objects by cosine similarity to question at eval time
    obj_topk=None,      # None = keep all; set e.g. 60 to drop low-scoring objects
    # <<< Semantic object reordering <<<
    # max_seq_len cap applied in forward_train
    max_seq_len=1024,
    # >>> Hierarchy (room-level) >>>
    # use_hierarchy=False: zero change to current code path.
    # use_hierarchy=True:  adds R*K room tokens per scene (prepended to obj block),
    #                      room-obj membership bias, and room-room connectivity bias.
    # Requires gnn_enabled=True (GNN features are pooled for room token construction).
    # Room info files are auto-derived from attribute file names.
    use_hierarchy=True,
    # room_partitioned_mask=True: objects attend only to same-room objects (bidirectional).
    # Cross-room communication flows via room tokens (obj→room_A→room_B→obj).
    # Falls back to full bidirectional when use_hierarchy=False (no room_ids available).
    room_partitioned_mask=False,
    room_n_slots=4,   # K attention-pooled slots per room token
    # <<< Hierarchy <<<
)

lora = dict(
    lora_target_modules=[
      "q_proj",
      "v_proj",
      "k_proj",
      "o_proj",
      "gate_proj",
      "up_proj",
      "down_proj"
    ],
    lora_r=64,
    lora_alpha=16,
    lora_dropout=0.05
)

optimizer = dict(
    opt="adamW",
    lr=5e-3,
    opt_betas=[0.9, 0.999],  # default
    weight_decay=0.02,
    scaler_enable=False,
    max_grad_norm=5,  # requires a positive float, use -1 to disable
    # use a different lr for some modules, e.g., larger lr for new modules
    different_lr=dict(
        enable=False,
        module_names=["gnn", "graph_proj", "edge_bias_proj", "room_token_proj", "room_obj_bias_proj", "room_room_bias_proj", "room_type_embed", "room_pool_q", "room_pool_k"],
        lr=[2e-5, 2e-5, 2e-5, 2e-5, 2e-5, 2e-5, 2e-5, 2e-5, 2e-5],
        wd=[0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02]
    ),
)

scheduler = dict(sched="cosine", epochs=3, min_lr_multi=0.01, warmup_epochs=0.1)

evaluate = False

# ========================= wandb ==========================
wandb = dict(
    enable=False,
    entity="oceansdepp-project",  # username or team name to store the runs, see https://docs.wandb.ai/ref/python/init
    project="Cairn",
)
dist_url = "env://"
device = "cuda"

# ========================= others ==========================
output_dir = "outputs/tmp"  # output dir
resume = False  # if True, load optimizer and scheduler states as well
debug = False
log_freq = 20
# eval_freq = 500
seed = 42

save_latest = False
do_save = True
auto_resume = True
pretrained_path = ""
img_projector_path = ""

debug=False
gpu_num=1

# ========================= curriculum ==========================
# Set curriculum.enable=True in run.sh to activate CurriculumDistributedSampler.
# ScanNet pool = curriculum.scannet_train_tag; HM3D pool = curriculum.hm3d_train_tag.
# Epoch size is fixed to ScanNet size so the LR schedule is unaffected.
# schedule is a JSON list of {epochs, scannet, hm3d} dicts (scannet+hm3d must =1.0).
curriculum = dict(
    enable=False,
    scannet_train_tag="scanrefer#scan2cap#scanqa#sqa3d#multi3dref#nr3d_caption#obj_align",
    hm3d_train_tag="hm3drefer_mr#hm3dcap_mr#hm3d_typeI#hm3d_typeII#hm3d_typeIII#hm3d_typeIV#hm3d_obj_align",
    schedule=[{"epochs": 3, "scannet": 1.0, "hm3d": 0.0},
              {"epochs": 2, "scannet": 0.9, "hm3d": 0.1},
              {"epochs": 5, "scannet": 0.5, "hm3d": 0.5}],
)
