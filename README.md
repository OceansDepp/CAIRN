<h2 align="center">
  CAIRN: Cross-Room 3D Scene Understanding with Topology-Aware Large Multimodal Models
</h2>

<p align="center">
  He Liang, Chenyang Ma, Yiming Zhang, Sangyun Shin, Andrew Markham, Niki Trigoni, Yuhang He
  <br>
  <b>NeurIPS 2026</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.06534"><img src="https://img.shields.io/badge/arXiv-2607.06534-b31b1b.svg" alt="arXiv"></a>
  <a href="https://oceansdepp.github.io/cairn_web/"><img src="https://img.shields.io/badge/Project-Page-4A86C8.svg" alt="Project Page"></a>
  <a href="https://huggingface.co/datasets/OceansDepp/CAIRN-MR"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-CAIRN--MR-yellow.svg" alt="Dataset"></a>
</p>

![CAIRN teaser](assets/teaser.png)

## 🔍 Abstract

Existing 3D scene-grounded large language models (3D-LLMs) focus on answering questions grounded in simplified single-room 3D scenes, lacking the ability to reason over real-world household environments containing multiple interconnected rooms and diverse object categories. We introduce **CAIRN**, a topology-aware 3D-LLM for multi-room 3D scene understanding. CAIRN aligns transformer attention with scene hierarchy, giving the model explicit awareness of object-level relations and room-level connectivity. It enriches object tokens with room-local relational context via a graph neural network, introduces learned room tokens for room-level abstraction, and applies a hierarchical attention mask with geometric bias to route information according to scene topology. CAIRN is developed on **CAIRN-MR**, a benchmark we introduce on HM3D for multi-room 3D scene understanding, covering grounding, captioning, and four question-answering tasks that progressively evaluate from intra-room perception to cross-room reasoning. Experiments show that CAIRN outperforms prior 3D-LLMs by a large margin across all CAIRN-MR tasks while remaining competitive on five single-room benchmarks.

## 📊 Main Results

CAIRN-MR multi-room performance comparison. Results on grounding, captioning, and question answering tasks. Best results are in bold.

| Method | LLM | Grounding<br>A@0.25 | Grounding<br>A@0.5 | Captioning<br>C | Captioning<br>B-4 | Ident.<br>EM | Count.<br>MRA | Exist.<br>EM | Comp.<br>EM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Chat-Scene | Qwen3-8B | 19.6 | 19.4 | 78.3 | 21.2 | 61.3 | 58.9 | 69.5 | 63.6 |
| 3DGraphLLM | Qwen3-8B | 18.9 | 18.7 | 79.6 | 21.1 | 61.9 | 58.3 | 72.7 | 62.3 |
| Inst3D-LMM | Qwen3-8B | 20.4 | 20.0 | 79.5 | 21.3 | 61.8 | 58.5 | 71.6 | 63.7 |
| CAIRN (ours) | Llama-3.2-3B | 24.2 | 23.8 | 91.0 | 22.2 | 60.9 | 59.8 | 75.5 | 70.0 |
| CAIRN (ours) | Llama-3.1-8B | 24.6 | 24.1 | 89.5 | 21.9 | **62.5** | 59.4 | 75.9 | 69.8 |
| CAIRN (ours) | Qwen3-4B | 24.3 | 23.9 | 89.7 | 22.0 | 61.9 | 60.8 | 75.7 | 68.2 |
| CAIRN (ours) | Qwen3-8B | **25.8** | **25.4** | **94.5** | **22.8** | 62.1 | **61.1** | **76.1** | **70.4** |

All baselines are trained under the same two-stage protocol with Qwen3-8B. Results on the five single-room benchmarks are in the paper.

## 🛠️ Preparation

**Environment**

```shell
conda create -n cairn python=3.10 -y
conda activate cairn
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**LLM backbone.** CAIRN uses [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B):

```shell
hf download Qwen/Qwen3-8B --local-dir models/Qwen3-8B
```

**Data.** Download the prepared CAIRN-MR and ScanNet annotations and extracted features (51 files, 5.8 GB) from [Hugging Face](https://huggingface.co/datasets/OceansDepp/CAIRN-MR), and point `ANNO_ROOT` at them:

```shell
hf download OceansDepp/CAIRN-MR --repo-type dataset --local-dir annotations
export ANNO_ROOT=annotations
```

The directory contains:

```
annotations/
├── hm3d_multiroom_*.pt, hm3d_edge_features_k4.pt     # CAIRN-MR object features, attributes, room info, edge features
├── hm3d_obj_align_train.json                         # CAIRN-MR object alignment
├── hm3drefer_mr_*.json, hm3dcap_mr_*.json            # CAIRN-MR grounding and captioning
├── hm3d_type{I,II,III,IV}_*.json                     # CAIRN-MR QA: identification, counting, existence, comparison
├── scannet_mask3d_*.pt, scannet_val_attributes.pt    # ScanNet object features, attributes, room info, edge features
├── scanrefer_*, multi3dref_*, scan2cap_*, scanqa_*, sqa3d_*, nr3d_caption_*, obj_align_*   # ScanNet tasks (*_sub30: stage-2 replay)
├── scannet/
└── scanrefer/
```

How CAIRN-MR is constructed is described in Appendix B of the paper.

## 🚀 Training

```shell
GPU_NUM=8 LLM_PATH=models/Qwen3-8B bash scripts/train.sh
```

`scripts/train.sh` runs both stages and evaluates at the end of each:

- **Stage 1:** 3 epochs on ScanNet (ScanRefer, Scan2Cap, ScanQA, SQA3D, Multi3DRefer, Nr3D captioning, object alignment), from scratch.
- **Stage 2:** 3 epochs on CAIRN-MR plus 30% ScanNet replay, warm-started from Stage 1.

Outputs go to `outputs/` (set `OUTPUT_BASE` to change it). Hyper-parameters are in `scripts/_common.sh` and `scripts/config.py`. If the data loader fails with `received 0 items of ancdata`, raise the file-descriptor limit with `ulimit -n 1048576`.

## 🤖 Inference

The pretrained CAIRN checkpoint will be released on Hugging Face.

```shell
CKPT=path/to/ckpt.pth GPU_NUM=8 LLM_PATH=models/Qwen3-8B bash scripts/eval.sh
```

This evaluates the six CAIRN-MR tasks. The checkpoint holds the LoRA adapters, CAIRN's own modules and the resized token embeddings, not the base LLM, so `LLM_PATH` must point to the Qwen3-8B weights. To evaluate a subset, or the single-room benchmarks, set `VAL_TAG` (`#`-separated):

```shell
CKPT=path/to/ckpt.pth VAL_TAG=hm3d_typeI bash scripts/eval.sh
CKPT=path/to/ckpt.pth VAL_TAG="scanrefer#scan2cap#scanqa#sqa3d#multi3dref" bash scripts/eval.sh
```

Predictions (`preds_epoch-1_step0_<task>.json`) and scores are written to `outputs/<timestamp>_eval/` (set `EVAL_DIR` to change it).

## 😊 Acknowledgement

We thank the authors of the following open-source projects:

- 3D-LLMs: [Chat-Scene](https://github.com/ZzZZCHS/Chat-Scene)
- LLMs: [Qwen](https://github.com/QwenLM/Qwen3), [LLaMA](https://github.com/meta-llama/llama3), [Gemma](https://github.com/google-deepmind/gemma), [Mistral](https://github.com/mistralai/mistral-src)
- 3D datasets: [ScanNet](https://github.com/ScanNet/ScanNet), [HM3D](https://github.com/matterport/habitat-matterport-3dresearch), [SceneVerse](https://github.com/scene-verse/sceneverse), [ScanRefer](https://github.com/daveredrum/ScanRefer), [ReferIt3D](https://github.com/referit3d/referit3d), [Scan2Cap](https://github.com/daveredrum/Scan2Cap), [ScanQA](https://github.com/ATR-DBI/ScanQA), [SQA3D](https://github.com/SilongYong/SQA3D), [Multi3dRefer](https://github.com/3dlg-hcvc/M3DRef-CLIP)
- Detectors and representations: [Mask3D](https://github.com/JonasSchult/Mask3D), [Uni3D](https://github.com/baaivision/Uni3D), [DINOv2](https://github.com/facebookresearch/dinov2), [VL-SAT](https://github.com/wz7in/CVPR2023-VLSAT)

## 🖊️ Citation

```bibtex
@article{liang2026cairn,
  title={CAIRN: Cross-Room 3D Scene Understanding with Topology-Aware Large Multimodal Models},
  author={Liang, He and Ma, Chenyang and Zhang, Yiming and Shin, Sangyun and Markham, Andrew and Trigoni, Niki and He, Yuhang},
  journal={arXiv preprint arXiv:2607.06534},
  year={2026}
}
```
