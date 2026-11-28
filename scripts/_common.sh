#!/usr/bin/env bash
# =============================================================================
#  Cairn — shared configuration for training and evaluation
#
#  Sourced by scripts/train.sh and scripts/eval.sh so that an evaluation can never
#  drift from the settings the model was trained with. Not meant to be run directly.
#
#  Stage 1 (3 epochs): ScanNet only, trained from scratch
#  Stage 2 (3 epochs): HM3D-MR + 30% ScanNet replay, warm-started from Stage 1
#  Each stage evaluates once, at the end.
#
#  Environment overrides:
#    GPU_NUM      number of GPUs        (default 2; the released model used 8)
#    ANNO_ROOT    annotation directory  (default "annotations")
#    LLM_PATH     LLM weights           (default Qwen/Qwen3-8B)
#    OUTPUT_BASE  output directory      (default "outputs")
# =============================================================================

exp="full"

which_python=$(which python)
export PYTHONPATH=${PYTHONPATH}:${which_python}:.
export MASTER_ADDR=localhost

# ── Infrastructure ─────────────────────────────────────────────────────────
gpu_num=${GPU_NUM:-2}
seed=42

# ── Training ───────────────────────────────────────────────────────────────
epoch=3
batch_size=8
max_grad_norm=0.01

# ── Optimizer ──────────────────────────────────────────────────────────────
lr=5e-6
weight_decay=0.02
warmup_epochs=0.1
different_lr=False

# ── LoRA ───────────────────────────────────────────────────────────────────
lora_r=16
lora_alpha=16
lora_dropout=0.05

# ── LLM ────────────────────────────────────────────────────────────────────
llm_model_path="${LLM_PATH:-Qwen/Qwen3-8B}"
llm_name="$(basename "$llm_model_path" | tr '[:upper:]' '[:lower:]')"   # used only in run-dir names
end_sym="<|im_end|>"
role="('user', 'assistant')"

# ── Model architecture ──────────────────────────────────────────────────────
segmentor="mask3d"
pc_encoder="uni3d"
input_dim=1024
max_obj_num=200
bidirection=True
max_seq_len=1566
add_img_token=True
use_objid=True
train_emb=True
train_img_proj=True

# ── GNN defaults ────────────────────────────────────────────────────────────
gnn_hidden_dim=512
gnn_num_layers=2
gnn_aggregation="mean"

# ── Attention bias defaults ─────────────────────────────────────────────────
n_bias_heads=1
edge_bias_mode="geo+vlsat"

# ── Hierarchy defaults ──────────────────────────────────────────────────────
room_partitioned_mask=True
room_n_slots=4

# ── Eval ────────────────────────────────────────────────────────────────────
obj_reorder=False
obj_topk="None"

# ── Logging ─────────────────────────────────────────────────────────────────
debug=False
if [ "$debug" = "True" ]; then
    enable_wandb=False; do_save=False
else
    enable_wandb=True;  do_save=True
fi

# =============================================================================
#  Architecture of the released model
#    GNN over the instance graph, a 4-layer edge attention bias, and
#    room-level hierarchy tokens with a room-partitioned attention mask.
# =============================================================================
gnn_enabled=True
n_bias_layers=4
use_hierarchy=True
room_partitioned_mask=True

# =============================================================================
#  Shared torchrun argument builder
#  Usage: _torchrun <output_dir> <train_tag> <val_tag> <pretrained_path> <evaluate>
# =============================================================================
_torchrun() {
    local out_dir="$1"
    local t_tag="$2"
    local v_tag="$3"
    local ckpt="$4"
    local do_eval="$5"
    local port=$((54000 + $RANDOM % 10000))

    torchrun --nnodes=1 --nproc_per_node=${gpu_num} --master_port=${port} \
        tasks/train.py "$(dirname $0)/config.py" \
        output_dir              "$out_dir"              \
        gpu_num                 "$gpu_num"              \
        seed                    "$seed"                 \
        evaluate                "$do_eval"              \
        do_save                 "$do_save"              \
        pretrained_path         "$ckpt"                 \
        \
        train_tag               "$t_tag"                \
        val_tag                 "$v_tag"                \
        segmentor               "$segmentor"            \
        pc_encoder              "$pc_encoder"           \
        batch_size              "$batch_size"           \
        \
        scheduler.epochs        "$epoch"                \
        scheduler.warmup_epochs "$warmup_epochs"        \
        optimizer.lr            "$lr"                   \
        optimizer.weight_decay  "$weight_decay"         \
        optimizer.max_grad_norm "$max_grad_norm"        \
        optimizer.different_lr.enable "$different_lr"  \
        \
        lora.lora_r             "$lora_r"               \
        lora.lora_alpha         "$lora_alpha"           \
        lora.lora_dropout       "$lora_dropout"         \
        \
        model.llm_model_path    "$llm_model_path"       \
        model.end_sym           "$end_sym"              \
        model.role              "$role"                 \
        \
        model.input_dim         "$input_dim"            \
        model.max_obj_num       "$max_obj_num"          \
        model.bidirection       "$bidirection"          \
        model.max_seq_len       "$max_seq_len"          \
        model.add_img_token     "$add_img_token"        \
        model.use_objid         "$use_objid"            \
        model.train_emb         "$train_emb"            \
        model.train_img_proj    "$train_img_proj"       \
        \
        model.gnn_enabled       "$gnn_enabled"          \
        model.gnn_hidden_dim    "$gnn_hidden_dim"       \
        model.gnn_num_layers    "$gnn_num_layers"       \
        model.gnn_aggregation   "$gnn_aggregation"      \
        \
        \
        model.n_bias_layers     "$n_bias_layers"        \
        model.n_bias_heads      "$n_bias_heads"         \
        model.edge_bias_mode    "$edge_bias_mode"       \
        \
        model.use_hierarchy     "$use_hierarchy"        \
        model.room_partitioned_mask "$room_partitioned_mask" \
        model.room_n_slots      "$room_n_slots"         \
        \
        model.obj_reorder       "$obj_reorder"          \
        model.obj_topk          "$obj_topk"             \
        \
        wandb.enable            "$enable_wandb"         \
        \
        curriculum.enable       False
}

# =============================================================================
#  Data tags
# =============================================================================
S1_TRAIN="scanrefer#scan2cap#scanqa#sqa3d#multi3dref#nr3d_caption#obj_align"
S1_VAL="scanrefer#scan2cap#scanqa#sqa3d#multi3dref"

S2_TRAIN="hm3drefer_mr#hm3dcap_mr#hm3d_typeI#hm3d_typeII#hm3d_typeIII#hm3d_typeIV#hm3d_obj_align#scanrefer_sub30#scan2cap_sub30#scanqa_sub30#sqa3d_sub30#multi3dref_sub30#nr3d_caption_sub30#obj_align_sub30"
S2_VAL="hm3drefer_mr#hm3dcap_mr#hm3d_typeI#hm3d_typeII#hm3d_typeIII#hm3d_typeIV"
