#!/usr/bin/env bash
# =============================================================================
#  Cairn — two-stage training, from scratch to the released model
#
#  Usage: bash scripts/train.sh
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
set -e
source "$(dirname "$0")/_common.sh"


# =============================================================================
OUTPUT_BASE="${OUTPUT_BASE:-outputs}"
S1_DIR="${OUTPUT_BASE}/$(date +"%Y%m%d_%H%M%S")_${llm_name}_${exp}_stage1"
S2_DIR="${OUTPUT_BASE}/$(date +"%Y%m%d_%H%M%S")_${llm_name}_${exp}_stage2"
mkdir -p "$S1_DIR" "$S2_DIR"

# =============================================================================
#  Stage 1 — ScanNet only, from scratch
# =============================================================================
echo "============================================================"
echo "  Stage 1: ScanNet only (${epoch} epochs, from scratch)"
echo "  Output: $S1_DIR"
echo "============================================================"
_torchrun "$S1_DIR" "$S1_TRAIN" "$S1_VAL" "" False

# Stage 1 eval
S1_CKPT=$(ls "$S1_DIR"/ckpt_[0-9]*.pth 2>/dev/null | sort | tail -1)
if [ -z "$S1_CKPT" ]; then
    echo "ERROR: No checkpoint found in $S1_DIR"; exit 1
fi
echo "============================================================"
echo "  Stage 1 Eval: $S1_CKPT"
echo "============================================================"
_torchrun "$S1_DIR" "$S1_TRAIN" "$S1_VAL" "$S1_CKPT" True

# =============================================================================
#  Stage 2 — HM3D-MR + 30% ScanNet, from Stage 1 ckpt
# =============================================================================
echo "============================================================"
echo "  Stage 2: HM3D-MR + ScanNet-30% (${epoch} epochs)"
echo "  Pretrained: $S1_CKPT"
echo "  Output: $S2_DIR"
echo "============================================================"
_torchrun "$S2_DIR" "$S2_TRAIN" "$S2_VAL" "$S1_CKPT" False

# Stage 2 eval
S2_CKPT=$(ls "$S2_DIR"/ckpt_[0-9]*.pth 2>/dev/null | sort | tail -1)
if [ -z "$S2_CKPT" ]; then
    echo "ERROR: No checkpoint found in $S2_DIR"; exit 1
fi
echo "============================================================"
echo "  Stage 2 Eval: $S2_CKPT"
echo "============================================================"
_torchrun "$S2_DIR" "$S2_TRAIN" "$S2_VAL" "$S2_CKPT" True

echo "============================================================"
echo "  Curriculum training complete."
echo "  Stage 1: $S1_DIR"
echo "  Stage 2: $S2_DIR"
echo "============================================================"
