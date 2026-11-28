#!/usr/bin/env bash
# =============================================================================
#  Cairn — evaluate a checkpoint
#
#  Usage: CKPT=/path/to/ckpt.pth bash scripts/eval.sh
#
#  Architecture and data settings come from _common.sh, the same file train.sh
#  uses, so an evaluation cannot drift from how the model was trained.
#
#  Environment overrides:
#    CKPT         checkpoint to evaluate  (required)
#    VAL_TAG      tasks to evaluate       (default: the six CAIRN-MR tasks)
#    GPU_NUM      number of GPUs          (default 2)
#    ANNO_ROOT    annotation directory    (default "annotations")
#    LLM_PATH     LLM weights             (default Qwen/Qwen3-8B)
#    EVAL_DIR     output directory
# =============================================================================
set -e
source "$(dirname "$0")/_common.sh"

: "${CKPT:?set CKPT to the checkpoint to evaluate}"
[ -f "$CKPT" ] || { echo "ERROR: no such checkpoint: $CKPT" >&2; exit 1; }

enable_wandb="${ENABLE_WANDB:-False}"   # an evaluation has nothing to log

VAL_TAG="${VAL_TAG:-$S2_VAL}"
EVAL_DIR="${EVAL_DIR:-${OUTPUT_BASE:-outputs}/$(date +"%Y%m%d_%H%M%S")_eval}"
mkdir -p "$EVAL_DIR"

echo "============================================================"
echo "  Evaluating : $CKPT"
echo "  Tasks      : $VAL_TAG"
echo "  LLM        : $llm_model_path"
echo "  Annotations: ${ANNO_ROOT:-<config default>}"
echo "  GPUs       : $gpu_num"
echo "  Output     : $EVAL_DIR"
echo "============================================================"

_torchrun "$EVAL_DIR" "$S2_TRAIN" "$VAL_TAG" "$CKPT" True
echo "Done. Predictions and scores are in $EVAL_DIR"
