import random
import logging
from abc import ABC

import torch
from torch.cuda.amp import autocast as autocast
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModelForCausalLM
from models.position_embedding import PositionEmbeddingCoordsSine
# >>> GNN >>>
from models.graph_message_passing import GraphMessagePassing, gather_neighbours
from utils.pc_util import shift_scale_points
# <<< GNN <<<
from peft import LoraConfig, get_peft_model
from torch.nn.utils.rnn import pad_sequence

import contextlib
from dataset.base_dataset import update_caption, recover_caption

logger = logging.getLogger(__name__)


def nclamp(input, min, max):
    return input.clamp(min=min, max=max).detach() + input - input.detach()


def print_grad_status(model):
    """Call this function after losses.backward()
    and it will find out all variables without grad, which
    means that the varaible is not in the graph.
    """
    for name, p in model.named_parameters():
        print('{:80s}{:20s}{:20s}{}'.format(name,
            '(Trainable)' if p.requires_grad else '(Fixed)',
            '(Has grad):' if p.grad is not None else '(No grad backward):',
            list(p.shape)))


# ─────────────────────────────────────────────────────────────────────────────
# LLM backbone adapter helpers
#
# Anatomy shared by all supported HF decoder-only CausalLMs
# (LLaMA-2/3, Qwen2/3, Gemma-3, Mistral, …):
#
#   ForCausalLM
#     .model        → inner transformer  (LlamaModel / Gemma3Model / Qwen3Model …)
#       .embed_tokens → nn.Embedding
#       .layers       → nn.ModuleList of decoder blocks
#     .lm_head      → nn.Linear
#
# With PEFT LoRA the bare ForCausalLM is at:
#   PeftModel.base_model          → LoraModel
#   PeftModel.base_model.model    → ForCausalLM
#
# Using these helpers everywhere means we never hard-code
# .model.model.embed_tokens / .model.lm_head / .model.model.layers again
# and the code works transparently for LLaMA-3.1 and Gemma-3.
# ─────────────────────────────────────────────────────────────────────────────

def _llm_unwrap(llm):
    """Strip PEFT/LoRA wrapper and return the bare ForCausalLM.

    Key subtlety: HuggingFace PreTrainedModel has a `base_model` *property*
    that returns `self`, so `hasattr(model, "base_model")` is True for any HF
    model.  We must check `bm is not llm` to tell a real PEFT LoraModel apart
    from that self-referential property.
    """
    bm = getattr(llm, "base_model", None)
    if bm is not None and bm is not llm and hasattr(bm, "model"):
        return bm.model   # PeftModel.base_model = LoraModel → .model = ForCausalLM
    return llm            # already the bare ForCausalLM

def _llm_get_inner_model(llm):
    """Return the inner transformer model (LlamaModel, Gemma3TextModel, Qwen3Model, …).

    For standard ForCausalLM: ForCausalLM.model → inner transformer.
    For VLM wrappers (Gemma3ForConditionalGeneration): the inner model is at
    .model (Gemma3Model/VLM backbone) → .language_model (Gemma3TextModel),
    which is where embed_tokens and layers actually live.
    """
    base = _llm_unwrap(llm)
    if hasattr(base, "model"):
        inner = base.model
        # VLM wrapper: Gemma3ForConditionalGeneration.model = Gemma3Model, which
        # nests the text transformer at .language_model (Gemma3TextModel).
        if hasattr(inner, "language_model"):
            return inner.language_model
        return inner
    raise AttributeError(
        f"_llm_get_inner_model: no .model on {type(base).__name__}. "
        "Expected a standard HF ForCausalLM."
    )

def _llm_get_embed_tokens(llm):
    """Return the token embedding nn.Embedding."""
    inner = _llm_get_inner_model(llm)
    if hasattr(inner, "embed_tokens"):
        return inner.embed_tokens
    raise AttributeError(
        f"_llm_get_embed_tokens: no .embed_tokens on {type(inner).__name__}."
    )

def _llm_get_lm_head(llm):
    """Return the language-model head nn.Linear."""
    base = _llm_unwrap(llm)
    if hasattr(base, "lm_head"):
        return base.lm_head
    raise AttributeError(
        f"_llm_get_lm_head: no .lm_head on {type(base).__name__}."
    )

def _llm_get_layers(llm):
    """Return the nn.ModuleList of transformer decoder layers."""
    inner = _llm_get_inner_model(llm)
    if hasattr(inner, "layers"):
        return inner.layers
    raise AttributeError(
        f"_llm_get_layers: no .layers on {type(inner).__name__}."
    )

def _is_sliding_window_layer(attn_module, max_seq_len=2048):
    """Return True if this attention module uses sliding-window (local) attention.

    Checked attributes (order matters — most specific first):
      .is_sliding      — Gemma-3 sets this in __init__ from config.layer_types
      .sliding_window  — set to window size for SWA, None/0 for global
      .attention_type  — string containing "sliding" for some models
      .layer_type      — alternative string attribute

    max_seq_len: windows >= this are treated as full attention (e.g. Mistral sw=4096).
    """
    if getattr(attn_module, "is_sliding", False):
        return True
    sw = getattr(attn_module, "sliding_window", None)
    if sw is not None and 0 < sw < max_seq_len:
        return True
    for attr in ("attention_type", "layer_type"):
        val = getattr(attn_module, attr, None)
        if isinstance(val, str) and "sliding" in val.lower():
            return True
    return False


class Cairn(nn.Module):
    """
    VideoChat model.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        # Support both old key (llama_model_path) and new key (llm_model_path)
        llama_model_path = getattr(config.model, 'llm_model_path', None) or getattr(config.model, 'llama_model_path', '')
        self.low_resource = config.model.low_resource
        self.max_txt_len = config.model.max_txt_len
        self.end_sym = config.model.end_sym
        self.system_path = config.model.system_path
        self.instruction_path = config.model.instruction_path
        self.role = config.model.role
        self.add_img_token = config.model.add_img_token
        self.train_emb = config.model.train_emb
        self.train_img_proj = config.model.train_img_proj
        self.input_dim = config.model.input_dim
        self.img_input_dim = config.model.img_input_dim
        self.attr_dim = config.model.attr_dim
        self.scene_dim = config.model.scene_dim
        self.pos_dim = config.model.pos_dim
        self.max_obj_num = config.model.max_obj_num
        self.bidirection = config.model.bidirection

        self.debug = config.debug
        if not self.debug:
            logger.info(f'Loading LLM: {llama_model_path}')
            # Qwen3, LLaMA-3.1/3.2, Gemma-3, Mistral, ... all load via AutoModel.
            self.llm_tokenizer = AutoTokenizer.from_pretrained(llama_model_path, trust_remote_code=True)
            if self.low_resource:
                self.llm = AutoModelForCausalLM.from_pretrained(
                    llama_model_path,
                    torch_dtype=torch.bfloat16,
                    load_in_8bit=True,
                    device_map={"": torch.cuda.current_device()},
                    trust_remote_code=True,
                    attn_implementation="sdpa"
                )
            else:
                self.llm = AutoModelForCausalLM.from_pretrained(
                    llama_model_path,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                    attn_implementation="sdpa"
                )
            # Ensure every tokenizer has a pad_token for batch padding in forward_train.
            # LLaMA-3.1 has pad_token_id=None by default; set pad=eos as fallback.
            # answer_target masking in forward_train guards against pad==eos correctly.
            if self.llm_tokenizer.pad_token_id is None:
                self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token

            # ── BOS auto-insert probe ─────────────────────────────────────────
            # Some tokenizers (e.g. Gemma-3 SentencePiece) have add_bos_token=True
            # by default and insert BOS even when add_special_tokens=False.
            # Cairn manually splices embeddings:
            #   p_0_embed + question_embed + scene_embed + answer_embed
            # An unexpected BOS inside any chunk creates double-BOS or mid-sequence
            # BOS, breaking the prompt structure entirely.
            #
            # Strategy:
            #   1. Probe here once (before any tokenization).
            #   2. If auto-BOS detected: disable tokenizer.add_bos_token.
            #   3. prepare_fixed_embed will manually prepend the single correct BOS
            #      for p_0 — all other tokenizations are already add_special_tokens=False.
            #
            # self._disabled_auto_bos = True means: we detected auto-BOS and disabled it.
            _probe = self.llm_tokenizer("hello", add_special_tokens=False).input_ids
            print(f"[LLM Tokenizer] bos_token={self.llm_tokenizer.bos_token!r}  "
                  f"bos_token_id={self.llm_tokenizer.bos_token_id}  "
                  f"add_bos_token={getattr(self.llm_tokenizer, 'add_bos_token', None)}")
            print(f"[LLM Tokenizer] probe add_special_tokens=False : {_probe}")
            print(f"[LLM Tokenizer] probe add_special_tokens=True  : "
                  f"{self.llm_tokenizer('hello', add_special_tokens=True).input_ids}")
            _auto_bos = (
                len(_probe) > 0
                and self.llm_tokenizer.bos_token_id is not None
                and _probe[0] == self.llm_tokenizer.bos_token_id
            )
            if _auto_bos:
                if hasattr(self.llm_tokenizer, 'add_bos_token'):
                    self.llm_tokenizer.add_bos_token = False
                _probe2 = self.llm_tokenizer("hello", add_special_tokens=False).input_ids
                assert not (
                    len(_probe2) > 0
                    and self.llm_tokenizer.bos_token_id is not None
                    and _probe2[0] == self.llm_tokenizer.bos_token_id
                ), "Tokenizer still inserts BOS after disabling add_bos_token"
                self._disabled_auto_bos = True
                logger.info(
                    "Tokenizer auto-prepends BOS even with add_special_tokens=False "
                    "(Gemma-3/SentencePiece default) — disabled add_bos_token. "
                    "prepare_fixed_embed will manually prepend BOS for p_0 only."
                )
            else:
                self._disabled_auto_bos = False
                logger.info(
                    "Tokenizer BOS probe OK — add_special_tokens=False does not "
                    "insert BOS (Qwen3/LLaMA-3 behaviour, no change needed)."
                )
            # print(torch.cuda.memory_allocated(device="cuda:0")/1e9)
            # print(torch.cuda.memory_allocated(device="cuda:0")/1e9)
            # breakpoint()
            logger.info("freeze LLAMA")
            for name, param in self.llm.named_parameters():
                param.requires_grad = False

            if config.model.use_lora:
                def find_linear_layers(model, lora_target_modules):
                    cls = torch.nn.Linear
                    lora_module_names = set()
                    for name, module in model.named_modules():
                        if (
                            isinstance(module, cls)
                            and all(
                                [
                                    x not in name
                                    for x in [
                                        "instance2embed",
                                        "hidden_state2query",
                                        "vision_tower",   # Gemma3 VLM: skip vision encoder
                                    ]
                                ]
                            )
                            and any([x in name for x in lora_target_modules])
                        ):
                            lora_module_names.add(name)
                    return sorted(list(lora_module_names))
            
                lora_target_modules = find_linear_layers(self.llm, config.lora.lora_target_modules)

                lora_config = LoraConfig(
                    r=config.lora.lora_r,
                    lora_alpha=config.lora.lora_alpha,
                    target_modules=lora_target_modules,
                    lora_dropout=config.lora.lora_dropout,
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                self.llm = get_peft_model(self.llm, lora_config)
                self.llm.print_trainable_parameters()
            # Use backbone-agnostic helpers — works for LLaMA-2/3, Gemma-3, Qwen3, etc.
            _lm_head = _llm_get_lm_head(self.llm)
            _lm_head.weight.requires_grad = True
            _lm_head.weight.data = _lm_head.weight.data.float()
            _embed = _llm_get_embed_tokens(self.llm)
            _embed.weight.requires_grad = True
            _embed.weight.data = _embed.weight.data.float()
            if config.model.use_lora:
                self.llm.print_trainable_parameters()
            
            self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
            objid_tokens = []
            for i in range(self.max_obj_num):
                objid_tokens.append(f"<OBJ{i:03}>")
            self.objid_start_idx = self.ori_vocab_size = len(self.llm_tokenizer)
            self.llm_tokenizer.add_tokens(objid_tokens, special_tokens=True)
            self.objid_end_idx = len(self.llm_tokenizer)
            self.llm.resize_token_embeddings(len(self.llm_tokenizer))
            
            # VLM wrappers (Gemma3ForConditionalGeneration) store per-layer dims under
            # config.text_config rather than directly on config.
            _llm_cfg = getattr(self.llm.config, 'text_config', self.llm.config)
            self.llm_dim = _llm_cfg.hidden_size
            self.llm_num_heads = _llm_cfg.num_attention_heads
            # Cache embed_tokens handle — used by llm_embed_tokens() and get_objid_embeds()
            self._embed_tokens_module = _llm_get_embed_tokens(self.llm)
            _kv_heads = getattr(_llm_cfg, 'num_key_value_heads', self.llm_num_heads)
            # True when the loaded model is a VLM wrapper (Gemma3ForConditionalGeneration).
            # In forward_train, 4D causal masks must be injected via hook instead of passed
            # directly as attention_mask — Gemma3's forward uses attention_mask for loss
            # computation and crashes on a 4D tensor.
            _base = _llm_unwrap(self.llm)
            self._llm_is_vlm_wrapper = (
                hasattr(_base, 'model') and hasattr(_base.model, 'language_model')
            )
            logger.info(
                f"LLM backbone: {type(_llm_unwrap(self.llm)).__name__}  "
                f"hidden={self.llm_dim}  "
                f"Q-heads={self.llm_num_heads}  KV-heads={_kv_heads}  "
                f"vlm_wrapper={self._llm_is_vlm_wrapper}"
            )
            logger.info('Loading LLM Done')
        else:
            self.llm = None
            self.llm_dim = 4096
            self.llm_num_heads = 32  # debug fallback
            self._llm_is_vlm_wrapper = False

        
        self.object_proj = nn.Sequential(
            nn.Linear(self.input_dim, self.llm_dim),
            nn.GELU(),
            nn.Linear(self.llm_dim, self.llm_dim)
        )
        self.object_img_proj = nn.Sequential(
            nn.Linear(self.img_input_dim, self.llm_dim),
            nn.GELU(),
            nn.Linear(self.llm_dim, self.llm_dim)
        )
        if not self.train_img_proj:
            for p in self.object_img_proj.parameters():
                p.requires_grad = False
        # NOTE: pos_embedding/pos_proj have no caller since add_pos_emb was removed.
        # They are kept because the released checkpoint carries their weights
        # (pos_embedding.gauss_B, pos_proj.0.{weight,bias}); dropping them would make
        # those three tensors unexpected keys on load. Remove them when the model is
        # next retrained from scratch.
        self.pos_embedding = PositionEmbeddingCoordsSine(d_pos=self.pos_dim)
        self.pos_proj = nn.Sequential(
            nn.Linear(self.pos_dim, self.llm_dim)
        )
        # >>> GNN >>>
        self.gnn_enabled = getattr(config.model, 'gnn_enabled', False)
        if self.gnn_enabled:
            gnn_hidden = getattr(config.model, 'gnn_hidden_dim', 256)
            gnn_layers = getattr(config.model, 'gnn_num_layers', 2)
            gnn_aggregation = getattr(config.model, 'gnn_aggregation', 'mean')
            self.gnn = GraphMessagePassing(
                uni3d_dim=self.input_dim,
                vlsat_dim=512,
                hidden_dim=gnn_hidden,
                num_layers=gnn_layers,
                aggregation=gnn_aggregation,
            )
            self.graph_proj = nn.Sequential(
                nn.Linear(gnn_hidden, self.llm_dim),
                nn.GELU(),
                nn.Linear(self.llm_dim, self.llm_dim),
            )
            # Zero-init last layer so GNN starts as no-op
            # nn.init.zeros_(self.graph_proj[-1].weight)
            # nn.init.zeros_(self.graph_proj[-1].bias)
        # <<< GNN <<<
        # >>> Attn bias >>>
        self.n_bias_layers = getattr(config.model, 'n_bias_layers', 0)
        self.n_bias_heads = getattr(config.model, 'n_bias_heads', 1)
        self.bias_store = {}  # {layer_idx: (B, H, S, S) tensor}, populated per forward
        self.edge_bias_mode = getattr(config.model, 'edge_bias_mode', 'geo')
        if self.gnn_enabled and self.n_bias_layers > 0:
            assert self.llm_num_heads % self.n_bias_heads == 0, (
                f"n_bias_heads ({self.n_bias_heads}) must be a divisor of "
                f"num_attention_heads ({self.llm_num_heads}), "
                f"valid values: {[h for h in [1,2,4,8,16,32] if self.llm_num_heads % h == 0]}"
            )
            assert self.edge_bias_mode in ('geo', 'vlsat', 'geo+vlsat'), (
                f"edge_bias_mode must be 'geo', 'vlsat', or 'geo+vlsat', got {self.edge_bias_mode}"
            )
            _bias_input_dim = {'geo': 4, 'vlsat': 512, 'geo+vlsat': 516}[self.edge_bias_mode]
            self.edge_bias_proj = nn.Linear(_bias_input_dim, self.n_bias_heads, bias=False)
            if self.edge_bias_mode == 'geo+vlsat':
                # dual-path stabilization: LN per branch normalises 512d and 4d
                # inputs to comparable scales so edge_bias_proj gradients are balanced.
                # s_rel/s_geo scalars removed — redundant with H>1 projection heads.
                self.vlsat_ln = nn.LayerNorm(512)
                self.geo_ln   = nn.LayerNorm(4)
            if not self.debug:
                self._register_bias_hooks()
        # <<< Attn bias <<<
        # >>> Hierarchy (room-level) >>>
        self.use_hierarchy = getattr(config.model, 'use_hierarchy', False)
        self.room_partitioned_mask = getattr(config.model, 'room_partitioned_mask', False)
        if self.use_hierarchy:
            gnn_hidden = getattr(config.model, 'gnn_hidden_dim', 512)
            # When hierarchy but no GNN: project Uni3D feats to gnn_hidden for room pooling
            if not self.gnn_enabled:
                self.room_feat_proj = nn.Linear(self.input_dim, gnn_hidden)
            self.room_n_slots = getattr(config.model, 'room_n_slots', 4)   # K
            # K learned query vectors for multi-slot attention pooling.
            # nn.Embedding (not nn.Parameter) so named_modules() finds it for different_lr.
            self.room_pool_q = nn.Embedding(self.room_n_slots, gnn_hidden)
            nn.init.normal_(self.room_pool_q.weight, std=gnn_hidden ** -0.5)
            self.room_pool_k = nn.Linear(gnn_hidden, gnn_hidden, bias=False)
            # Room token proj: (hidden + 8) → llm_dim  [8 = 7 geo + 1 log_count]
            self.room_token_proj = nn.Sequential(
                nn.Linear(gnn_hidden + 8, self.llm_dim),
                nn.LayerNorm(self.llm_dim),
            )
            # Per-slot type embed: (K, llm_dim) — encodes both "I am a room token" + "I am slot k"
            self.room_type_embed = nn.Parameter(torch.zeros(self.room_n_slots, self.llm_dim))
            # Room-obj membership bias: 5d geo (delta_xyz+dist+log_contain_ratio) → H
            self.room_obj_bias_proj = nn.Linear(5, self.n_bias_heads, bias=False)
            # Room-room connectivity bias: 4d geo (delta_xyz+dist) → H
            self.room_room_bias_proj = nn.Linear(4, self.n_bias_heads, bias=False)
        # <<< Hierarchy <<<
        # >>> Semantic object reordering (inference-only) >>>
        self.obj_reorder = getattr(config.model, 'obj_reorder', False)
        self.obj_topk    = getattr(config.model, 'obj_topk', None)   # None = keep all
        # <<< Semantic object reordering <<<
        with open(self.system_path, "r") as f:
            self.system = "\n".join([x.strip() for x in f.readlines()])
        with open(self.instruction_path, "r") as f:
            self.instruction = "\n".join([x.strip() for x in f.readlines()])

        if not self.debug:
            self.p_0_embed, self.p_1_embed = self.prepare_fixed_embed()
        self.last_embed = None
        
        # print_grad_status(self)

    def get_objid_embeds(self):
        return self._embed_tokens_module.weight[self.objid_start_idx:self.objid_end_idx]

    def llm_embed_tokens(self, token_ids):
        return self._embed_tokens_module(token_ids)

    def prepare_fixed_embed(self):
        prompt = self.system + " " + self.instruction + " " + self.role[0] + ": "
        p_0, p_1 = prompt.split("<REPLACE>")
        # BOS handling: if we detected and disabled auto-BOS insertion (Gemma-3 etc.),
        # tokenize p_0 without special tokens and manually prepend the single BOS.
        # Otherwise fall through to the normal add_special_tokens=True path.
        if self._disabled_auto_bos and self.llm_tokenizer.bos_token_id is not None:
            p_0_tok = self.llm_tokenizer(p_0, return_tensors="pt", add_special_tokens=False)
            bos_t = torch.tensor(
                [[self.llm_tokenizer.bos_token_id]],
                dtype=p_0_tok.input_ids.dtype,
                device=p_0_tok.input_ids.device,
            )
            p_0_ids = torch.cat([bos_t, p_0_tok.input_ids], dim=1)
        else:
            p_0_tok = self.llm_tokenizer(p_0, return_tensors="pt", add_special_tokens=True)
            p_0_ids = p_0_tok.input_ids
        p_1_token = self.llm_tokenizer(p_1, return_tensors="pt", add_special_tokens=False)
        p_0_embed = self.llm_embed_tokens(p_0_ids).squeeze(0).detach()
        p_1_embed = self.llm_embed_tokens(p_1_token.input_ids).squeeze(0).detach()
        return p_0_embed, p_1_embed

    def get_text_emb(self, text, device="cpu"):
        text_tokens = self.llm_tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
        embeds = self.llm_embed_tokens(text_tokens.input_ids)
        if self.train_emb:
            indices = text_tokens.input_ids >= self.ori_vocab_size
            indices = (indices * 1).unsqueeze(-1)
            embeds = (1 - indices) * embeds.detach() + indices * embeds
        else:
            embeds = embeds.detach()
        return embeds

    def encode_object_feat(self, feat, img_feat, locs):
        feat = torch.nn.functional.normalize(feat, dim=-1)
        img_feat = torch.nn.functional.normalize(img_feat, dim=-1)
        return feat, img_feat
    
    @staticmethod
    def get_dist_attention(pos, dist_exp=1):
        # pos (bs, obj_num, 3)
        dist = pos.unsqueeze(1) - pos.unsqueeze(2)
        dist = torch.sum(dist.abs()**dist_exp, dim=-1)
        dist_attn = torch.nn.functional.softmax(-dist, dim=-1)
        return dist_attn

    def get_object_list_embed(self, embed_obj, embed_img, scene_mask, obj_id, assigned_ids, embed_graph=None):  # >>> GNN: added embed_graph <<<
        valid_ids = torch.where(scene_mask)[0].tolist()
        objid_embeds = self._embed_tokens_module.weight[self.objid_start_idx:self.objid_end_idx]

        assigned_ids = assigned_ids[valid_ids]
        if not self.train_emb:
            objid_embeds = objid_embeds.detach()
        selected_objid_embeds = objid_embeds[valid_ids]
        if embed_img is None:
            object_list_embed = torch.zeros((selected_objid_embeds.shape[0] * 2, selected_objid_embeds.shape[1]), dtype=selected_objid_embeds.dtype, device=selected_objid_embeds.device)
            object_list_embed[0::2, :] = selected_objid_embeds
            object_list_embed[1::2, :] = embed_obj[assigned_ids]
            return object_list_embed
        if embed_img is not None:
            # >>> GNN >>>
            if embed_graph is not None:
                object_list_embed = torch.zeros((selected_objid_embeds.shape[0] * 4, selected_objid_embeds.shape[1]), dtype=selected_objid_embeds.dtype, device=selected_objid_embeds.device)
                object_list_embed[0::4, :] = selected_objid_embeds
                object_list_embed[1::4, :] = embed_obj[assigned_ids]
                object_list_embed[2::4, :] = embed_img[assigned_ids]
                object_list_embed[3::4, :] = embed_graph[assigned_ids]
                return object_list_embed
            # <<< GNN <<<
            object_list_embed = torch.zeros((selected_objid_embeds.shape[0] * 3, selected_objid_embeds.shape[1]), dtype=selected_objid_embeds.dtype, device=selected_objid_embeds.device)
            object_list_embed[0::3, :] = selected_objid_embeds
            object_list_embed[1::3, :] = embed_obj[assigned_ids]
            object_list_embed[2::3, :] = embed_img[assigned_ids]
            return object_list_embed

    def get_min_max_coord(self, xyz, scene_mask):
        scene_mask = scene_mask.unsqueeze(-1).expand_as(xyz)
        masked_xyz_min = torch.where(scene_mask, xyz, torch.full_like(xyz, float('inf')))
        masked_xyz_max = torch.where(scene_mask, xyz, torch.full_like(xyz, float('-inf')))
        mins = masked_xyz_min.min(dim=1)[0]
        maxs = masked_xyz_max.max(dim=1)[0]
        return mins, maxs

    # >>> Attn bias >>>
    def _register_bias_hooks(self):
        layers = _llm_get_layers(self.llm)
        n_hooked = 0
        n_swa_skipped = 0
        for idx, layer in enumerate(layers):
            if idx >= self.n_bias_layers:
                break
            if _is_sliding_window_layer(layer.self_attn, max_seq_len=getattr(self.config.model, 'max_seq_len', 2048)):
                # Gemma-3 has a 5:1 local:global repeating pattern.
                # Injecting a full-sequence edge bias into a sliding-window layer
                # is semantically wrong — skip these layers silently.
                n_swa_skipped += 1
                continue
            layer.self_attn.register_forward_pre_hook(
                self._make_bias_hook(idx), with_kwargs=True
            )
            n_hooked += 1
        if n_swa_skipped:
            logger.warning(
                f"Edge-bias hooks: {n_hooked} global-attention layers hooked, "
                f"{n_swa_skipped} sliding-window layers skipped (within n_bias_layers={self.n_bias_layers}). "
                "Increase n_bias_layers to reach more global layers."
            )

    def _make_bias_hook(self, layer_idx):
        num_heads = self.llm_num_heads
        def hook(module, args, kwargs):
            bias = self.bias_store.get(layer_idx)
            mask = kwargs.get('attention_mask')
            if bias is None or mask is None:
                return args, kwargs
            # Skip decode steps: spatial dims change when KV cache is active.
            # Only apply when mask covers the full (S, S) prefill grid.
            if mask.dim() != 4 or bias.dim() != 4:
                return args, kwargs
            if mask.shape[0] != bias.shape[0] or mask.shape[-2:] != bias.shape[-2:]:
                return args, kwargs
            # Expand bias from (B, H_b, S, S) → (B, num_heads, S, S) for H_b > 1.
            # H_b=1 stays as-is: (B,1,S,S) + (B,1,S,S) = (B,1,S,S), SDPA broadcasts.
            # H_b>1: repeat groups so every head gets its assigned bias scalar,
            # then PyTorch broadcasting expands the (B,1,S,S) mask automatically.
            H_b = bias.shape[1]
            if H_b > 1 and H_b < num_heads:
                bias = bias.repeat_interleave(num_heads // H_b, dim=1)
            kwargs['attention_mask'] = mask + bias
            return args, kwargs
        return hook

    def _compute_block_bias(self, edge_feats, neighbor_ids, scene_locs, assigned_ids, object_list_intervals, scene_mask, max_seq_len, device, dtype):
        """Build (B, H, max_seq_len, max_seq_len) additive attention bias from edge features.

        Non-zero only at object block positions for each sample.
        H=1 broadcasts to all attention heads; H=num_heads gives per-head bias.

        edge_bias_mode controls the input:
            'geo'      : delta_xyz + distance (4d) — spatial routing prior
            'vlsat'    : raw VL-SAT features (512d) — semantic routing
            'geo+vlsat': concat of both (516d)
        """
        B, N_edge, K = neighbor_ids.shape
        H = self.n_bias_heads

        # build edge input according to mode
        if self.edge_bias_mode in ('geo', 'geo+vlsat'):
            centers = scene_locs[:, :N_edge, :3]                         # (B, N_edge, 3)
            gnn_mask = scene_mask[:, :N_edge]
            mins, maxs = self.get_min_max_coord(centers, gnn_mask)
            norm_centers = shift_scale_points(centers, src_range=[mins, maxs])
            neighbor_centers, _ = gather_neighbours(norm_centers, neighbor_ids)  # (B, N, K, 3)
            delta_xyz = neighbor_centers - norm_centers.unsqueeze(2)     # (B, N, K, 3)
            distance = delta_xyz.norm(dim=-1, keepdim=True)              # (B, N, K, 1)
            edge_geo = torch.cat([delta_xyz, distance], dim=-1)          # (B, N, K, 4)

        if self.edge_bias_mode == 'geo':
            edge_input = edge_geo
        elif self.edge_bias_mode == 'vlsat':
            edge_input = edge_feats
        else:  # geo+vlsat — dual-path: LayerNorm + learnable pre-scale per branch
            v = self.vlsat_ln(edge_feats.float())                         # (B, N, K, 512)
            g = self.geo_ln(edge_geo.float())                            # (B, N, K, 4)
            edge_input = torch.cat([v, g], dim=-1)                       # (B, N, K, 516)

        # project to per-head scalar: (B, N, K, H) → (B, H, N, K)
        edge_scalar = self.edge_bias_proj(edge_input.float())            # float32 for stable grad
        edge_scalar = edge_scalar.to(dtype).permute(0, 3, 1, 2).contiguous()  # (B, H, N, K)
        valid = (neighbor_ids >= 0).unsqueeze(1).to(dtype)               # (B, 1, N, K)
        edge_scalar = edge_scalar * valid

        # scatter sparse (B, H, N, K) → dense (B, H, N, N) instance-space bias
        nid = neighbor_ids.clamp(min=0)                              # (B, N, K)
        nid_exp = nid.unsqueeze(1).expand(-1, H, -1, -1)            # (B, H, N, K)
        bias_instance = torch.zeros(B, H, N_edge, N_edge, device=device, dtype=dtype)
        bias_instance.scatter_add_(3, nid_exp, edge_scalar)

        full_bias = torch.zeros(B, H, max_seq_len, max_seq_len, device=device, dtype=dtype)

        for i in range(B):
            st_i, ed_i = object_list_intervals[i]
            valid_ids_i = torch.where(scene_mask[i])[0]             # (N_v,) sorted
            N_v = valid_ids_i.shape[0]
            if N_v == 0 or st_i >= ed_i:
                continue
            T = (ed_i - st_i) // N_v                                # tokens per block

            # assigned_ids[i][valid_ids_i[j]] = feature slot for j-th sequence object
            # neighbor_ids/bias_instance are in feature slot space, not OBJ token space
            asgn_i = assigned_ids[i][valid_ids_i]                   # (N_v,) feature slots
            in_gnn = asgn_i < N_edge                                # (N_v,) bool
            safe_asgn = asgn_i.clamp(max=N_edge - 1)               # (N_v,) safe feature slots

            # select valid rows/cols: (H, N_edge, N_edge) → (H, N_v, N_v)
            block_bias = bias_instance[i][:, safe_asgn, :][:, :, safe_asgn]
            gnn_mask_2d = in_gnn.float().unsqueeze(1) * in_gnn.float().unsqueeze(0)  # (N_v, N_v)
            block_bias = block_bias * gnn_mask_2d.to(dtype).unsqueeze(0)  # (H, N_v, N_v)

            # expand to token level: (H, N_v, N_v) → (H, N_v*T, N_v*T)
            token_bias = block_bias.repeat_interleave(T, dim=1).repeat_interleave(T, dim=2)
            full_bias[i, :, st_i:ed_i, st_i:ed_i] = token_bias

        return full_bias  # (B, H, S, S)
    # <<< Attn bias <<<

    # >>> Hierarchy >>>
    def _build_room_tokens(self, gnn_feats_i, room_ids_i, room_geo_i, scene_mask_i, device):
        """K-slot attention pooling per room → (R*K, llm_dim).

        Args:
            gnn_feats_i  : (N_edge, gnn_hidden)  — GNN output; N_edge ≤ max_obj_num
            room_ids_i   : (max_obj_num,)         — room index per scene slot, -1=unassigned/padding
            room_geo_i   : (R, 7)                 — room geometry (CPU)
            scene_mask_i : (max_obj_num,) bool    — True for valid (non-padding) slots
            device       : target device
        Returns:
            (R*K, llm_dim) — K consecutive tokens per room, rooms ordered 0..R-1
        """
        import math
        R      = room_geo_i.shape[0]
        K      = self.room_n_slots
        N_edge = gnn_feats_i.shape[0]
        hidden = gnn_feats_i.shape[1]
        dtype  = gnn_feats_i.dtype
        device = gnn_feats_i.device   # authoritative; ignore caller's device arg

        room_geo_dev = room_geo_i.to(device=device, dtype=dtype)   # (R, 7)

        # Bring index tensors to same device as features
        scene_mask_i = scene_mask_i.to(device=device)
        room_ids_i   = room_ids_i.to(device=device)

        # Invariant: N_edge must cover all valid objects (same invariant GNN depends on via
        # gnn_mask = scene_mask[:, :N_edge]). If this trips, the whole GNN path is broken.
        assert not scene_mask_i[N_edge:].any(), \
            f"valid objects beyond N_edge={N_edge}; n_valid={int(scene_mask_i.sum().item())}"

        # Truncate mask to N_edge — prevents crash and padding contamination.
        # Alignment is correct: GNN runs before permutation (same scene-slot order as room_ids_i).
        valid_mask_n   = scene_mask_i[:N_edge].bool()              # (N_edge,)
        valid_feats    = gnn_feats_i[valid_mask_n]                 # (N_valid, hidden)
        valid_room_ids = room_ids_i[:N_edge][valid_mask_n]         # (N_valid,)

        # Range check: catch data pipeline R vs room_id mismatch early
        pos_ids = valid_room_ids[valid_room_ids >= 0]
        if pos_ids.numel() > 0:
            assert int(pos_ids.max().item()) < R, \
                f"room_id {int(pos_ids.max().item())} out of range [0, {R})"

        # Queries: (K, hidden) — shared across rooms
        queries = self.room_pool_q.weight.float()                  # (K, hidden)

        N_valid = valid_feats.shape[0]

        # ── Batched attention pooling over all R rooms at once ──────────────
        # Membership: (R, N_valid)  mem[r, j] = True iff obj j belongs to room r
        room_idx = torch.arange(R, device=device)
        mem = (valid_room_ids.unsqueeze(0) == room_idx.unsqueeze(1))   # (R, N_valid)
        N_r_each = mem.sum(dim=1)                                       # (R,) count per room

        # All object keys in one Linear forward: (N_valid, hidden)
        all_keys = self.room_pool_k(valid_feats.float())               # (N_valid, hidden)

        # Scores for all objs: (K, N_valid)
        all_scores = (queries @ all_keys.T) / (hidden ** 0.5)

        # Per-room masked softmax: (R, K, N_valid)
        # Expand scores and mask non-members with -inf
        scores_rk = all_scores.unsqueeze(0).expand(R, -1, -1).clone()  # (R, K, N_valid)
        scores_rk.masked_fill_(~mem.unsqueeze(1), float('-inf'))
        # Empty rooms: replace all-inf with 0 so softmax doesn't produce NaN
        empty_rooms = N_r_each == 0                                     # (R,)
        if empty_rooms.any():
            scores_rk[empty_rooms] = 0.0
        wts = torch.softmax(scores_rk, dim=-1)                         # (R, K, N_valid)
        wts = wts * mem.unsqueeze(1).float()                           # zero non-members
        if empty_rooms.any():
            wts[empty_rooms] = 0.0

        # Pool: (R, K, N_valid) @ (N_valid, hidden) → (R, K, hidden)
        pool_k = (wts.float() @ valid_feats.float()).to(dtype)         # (R, K, hidden)

        # Log counts and geometry: (R, K, h+8)
        log_counts = torch.log(N_r_each.float() + 1)                  # (R,)
        geo_all = room_geo_dev.unsqueeze(1).expand(-1, K, -1)         # (R, K, 7)
        lc_all  = log_counts.view(R, 1, 1).expand(R, K, 1).to(dtype) # (R, K, 1)
        room_in = torch.cat([pool_k, geo_all.to(dtype), lc_all], dim=-1)  # (R, K, h+8)

        # Single projection + type embed for all R*K slots
        slot_toks = self.room_token_proj(room_in.reshape(R * K, -1).float()).to(dtype)  # (R*K, llm_dim)
        slot_toks = (slot_toks.reshape(R, K, -1)
                     + self.room_type_embed.to(dtype).unsqueeze(0))    # (R, K, llm_dim)
        return slot_toks.reshape(R * K, -1)                            # (R*K, llm_dim)

    def _compute_room_bias(self, room_ids_batch, room_geo_list, room_adj_list,
                           room_counts, obj_intervals, scene_locs, scene_mask,
                           max_seq_len, device, dtype,
                           assigned_ids_batch=None):
        """Build room-level additive bias in (B, H, S, S) space.

        Writes to two non-overlapping quadrants (separate from obj-obj bias):
          [room_pos, obj_pos] / [obj_pos, room_pos] — room-obj membership (feature-derived, 5d)
          [room_pos, room_pos]                       — room-room connectivity (feature-derived, 4d)

        Args:
            room_ids_batch    : (B, max_obj_num) — room id per physical object
            room_geo_list     : list of (R_i, 7) tensors
            room_adj_list     : list of (R_i, R_i) bool tensors
            room_counts       : list of R_i ints per batch item
            obj_intervals     : list of (obj_st, obj_ed) — obj-only token positions
            scene_locs        : (B, max_obj_num, 6)
            scene_mask        : (B, max_obj_num) bool
            assigned_ids_batch: (B, max_obj_num) slot→phys permutation; required for
                                correct room lookup when objects are shuffled
        """
        B = len(room_counts)
        H = self.n_bias_heads
        full_bias = torch.zeros(B, H, max_seq_len, max_seq_len, device=device, dtype=dtype)

        for i in range(B):
            R_total = room_counts[i]   # = R * K (total room tokens after K-slot upgrade)
            if R_total == 0:
                continue
            K_slots  = self.room_n_slots
            assert R_total % K_slots == 0, \
                f"room_counts not divisible: {R_total} vs K={K_slots}"
            R        = R_total // K_slots   # actual number of rooms

            room_geo_i = room_geo_list[i].to(device=device, dtype=torch.float32)  # (R, 7)
            room_adj_i = room_adj_list[i].to(device=device)                        # (R, R) bool
            assert room_adj_i.shape[0] == R and room_adj_i.shape[1] == R, \
                f"room_adj shape {tuple(room_adj_i.shape)} != (R,R)=({R},{R})"
            room_ids_i = room_ids_batch[i]                                         # (max_obj_num,)
            obj_st, obj_ed = obj_intervals[i]
            block_st   = obj_st - R_total   # room token block start in sequence

            valid_ids_i = torch.where(scene_mask[i])[0]   # (N_v,) — slot indices
            N_v = valid_ids_i.shape[0]
            if N_v == 0:
                continue
            T = (obj_ed - obj_st) // N_v   # tokens per obj

            # slot→phys permutation for this batch item (identity fallback if not provided)
            asgn_i = assigned_ids_batch[i] if assigned_ids_batch is not None \
                     else torch.arange(room_ids_i.shape[0], device=room_ids_i.device)

            room_centroids = room_geo_i[:, :3]   # (R, 3)
            room_half_ext  = room_geo_i[:, 3:6]  # (R, 3)

            # ── room-obj membership bias (vectorised over all N_v objects) ──────
            phys_all = asgn_i[valid_ids_i]           # (N_v,) physical IDs
            r_all    = room_ids_i[phys_all]           # (N_v,) room IDs
            valid_obj = (r_all >= 0) & (r_all < R)   # (N_v,) bool — skip unassigned

            if valid_obj.any():
                j_valid    = valid_obj.nonzero(as_tuple=True)[0]          # (M,) seq indices
                phys_valid = phys_all[j_valid]                             # (M,) physical IDs
                r_valid    = r_all[j_valid]                                # (M,) room IDs
                M = j_valid.shape[0]

                obj_centers = scene_locs[i, phys_valid, :3].to(device=device, dtype=torch.float32)
                obj_sizes   = scene_locs[i, phys_valid, 3:6].to(device=device, dtype=torch.float32)
                r_centroids_v = room_centroids[r_valid]                    # (M, 3)
                r_halves_v    = room_half_ext[r_valid]                     # (M, 3)

                delta    = obj_centers - r_centroids_v                     # (M, 3)
                dist     = delta.norm(dim=-1, keepdim=True)                # (M, 1)
                room_vol = (2 * r_halves_v).prod(dim=-1, keepdim=True).clamp(min=1e-6)
                obj_vol  = obj_sizes.prod(dim=-1, keepdim=True).clamp(min=1e-6)
                log_cr   = (obj_vol / room_vol).log()                      # (M, 1)
                feat_5d  = torch.cat([delta, dist, log_cr], dim=-1)        # (M, 5)

                bias_vals = self.room_obj_bias_proj(feat_5d).to(dtype)     # (M, H)

                # Build flat scatter indices into full_bias[i] (H, S*S)
                k_off = torch.arange(K_slots, device=device)               # (K,)
                t_off = torch.arange(T, device=device)                     # (T,)
                # room rows: (M, K);  obj cols: (M, T)
                rows = block_st + r_valid.unsqueeze(1) * K_slots + k_off  # (M, K)
                cols = obj_st   + j_valid.unsqueeze(1) * T       + t_off  # (M, T)
                # expand to (M, K, T) outer product per pair
                rows_e = rows.unsqueeze(2).expand(-1, -1, T)               # (M, K, T)
                cols_e = cols.unsqueeze(1).expand(-1, K_slots, -1)         # (M, K, T)

                flat_ro = (rows_e * max_seq_len + cols_e).reshape(-1)      # (M*K*T,)
                flat_or = (cols_e * max_seq_len + rows_e).reshape(-1)      # symmetric

                # Values: (H, M*K*T) — bias_vals broadcast over K*T block
                vals = (bias_vals.T                                         # (H, M)
                        .unsqueeze(2).unsqueeze(3)
                        .expand(-1, -1, K_slots, T)
                        .reshape(H, -1))

                fb_flat = full_bias[i].reshape(H, -1)
                fb_flat.scatter_add_(1, flat_ro.unsqueeze(0).expand(H, -1), vals)
                fb_flat.scatter_add_(1, flat_or.unsqueeze(0).expand(H, -1), vals)

            # ── room-room connectivity bias (vectorised over adjacent pairs) ──
            adj_pairs = torch.nonzero(torch.triu(room_adj_i, diagonal=1))  # (P, 2)
            if adj_pairs.shape[0] > 0:
                r1_idx = adj_pairs[:, 0]                                    # (P,)
                r2_idx = adj_pairs[:, 1]                                    # (P,)

                delta_rr = room_centroids[r1_idx] - room_centroids[r2_idx]  # (P, 3)
                dist_rr  = delta_rr.norm(dim=-1, keepdim=True)              # (P, 1)
                feat_4d  = torch.cat([delta_rr, dist_rr], dim=-1)           # (P, 4)
                bias_rr  = self.room_room_bias_proj(feat_4d).to(dtype)      # (P, H)

                k_off  = torch.arange(K_slots, device=device)
                rp1    = block_st + r1_idx.unsqueeze(1) * K_slots + k_off  # (P, K)
                rp2    = block_st + r2_idx.unsqueeze(1) * K_slots + k_off  # (P, K)
                rp1_e  = rp1.unsqueeze(2).expand(-1, -1, K_slots)          # (P, K, K)
                rp2_e  = rp2.unsqueeze(1).expand(-1, K_slots, -1)          # (P, K, K)

                flat_12 = (rp1_e * max_seq_len + rp2_e).reshape(-1)
                flat_21 = (rp2_e * max_seq_len + rp1_e).reshape(-1)

                vals_rr = (bias_rr.T
                           .unsqueeze(2).unsqueeze(3)
                           .expand(-1, -1, K_slots, K_slots)
                           .reshape(H, -1))

                fb_flat = full_bias[i].reshape(H, -1)
                fb_flat.scatter_add_(1, flat_12.unsqueeze(0).expand(H, -1), vals_rr)
                fb_flat.scatter_add_(1, flat_21.unsqueeze(0).expand(H, -1), vals_rr)

        return full_bias  # (B, H, S, S)
    # <<< Hierarchy <<<

    def _apply_room_partitioned_mask(self, causal_mask, i, room_ids_i,
                                     scene_mask_i, obj_st, obj_ed, block_st, min_dtype,
                                     assigned_ids_i=None):
        """Replace the full bidirectional obj block with a room-partitioned version.

        Visibility rules:
          - Room tokens: fully bidirectional among themselves
          - Room token r ↔ all objects in room r: bidirectional
          - Obj token ↔ ALL room tokens: bidirectional (cross-room pathway via room tokens)
          - Obj token ↔ same-room obj tokens only: bidirectional
          - Obj token ↔ different-room obj tokens: blocked (min_dtype)

        Falls back to full bidirectional when R_i==0 or room_ids_i is None.
        """
        total_room_tokens = obj_st - block_st   # = R*K
        K = self.room_n_slots
        assert total_room_tokens == 0 or total_room_tokens % K == 0, \
            f"room token count {total_room_tokens} not divisible by K={K}"
        R = total_room_tokens // K              # actual room count
        if total_room_tokens == 0 or room_ids_i is None:
            causal_mask[i, 0, block_st:obj_ed, block_st:obj_ed] = 0.0
            return
        valid_ids_i = torch.where(scene_mask_i)[0]   # (N_v,)
        N_v = valid_ids_i.shape[0]
        if N_v == 0:
            return
        T = (obj_ed - obj_st) // N_v
        assert (obj_ed - obj_st) % N_v == 0, \
            f"block size {obj_ed - obj_st} not divisible by N_v={N_v}"

        # Room assignment per sequence object.
        # assigned_ids_i[slot] → phys; room_ids_i[phys] → room.
        # Fallback to identity (slot == phys) when not provided.
        if assigned_ids_i is not None:
            phys_ids = assigned_ids_i[valid_ids_i]
        else:
            phys_ids = valid_ids_i
        room_ids_seq = room_ids_i[phys_ids].clone()   # (N_v,)
        # Unassigned(-1) → sentinel R so they form one shared group among themselves
        unassigned = room_ids_seq < 0
        if unassigned.any():
            room_ids_seq[unassigned] = R

        # Same-room bool matrix (N_v, N_v) → expand to token level
        same_room = room_ids_seq.unsqueeze(0) == room_ids_seq.unsqueeze(1)   # (N_v, N_v)
        same_room_tok = same_room.repeat_interleave(T, dim=0).repeat_interleave(T, dim=1)

        # 1. Room-room: fully bidirectional
        causal_mask[i, 0, block_st:obj_st, block_st:obj_st] = 0.0
        # 2. Obj ↔ all room tokens: bidirectional
        causal_mask[i, 0, obj_st:obj_ed, block_st:obj_st] = 0.0
        causal_mask[i, 0, block_st:obj_st, obj_st:obj_ed] = 0.0
        # 3. Obj-obj: block cross-room first, then allow same-room (bidirectional)
        causal_mask[i, 0, obj_st:obj_ed, obj_st:obj_ed] = min_dtype
        obj_block = causal_mask[i, 0, obj_st:obj_ed, obj_st:obj_ed]
        obj_block[same_room_tok] = 0.0
        causal_mask[i, 0, obj_st:obj_ed, obj_st:obj_ed] = obj_block

    def forward_train(self, scene_feat, scene_img_feat, scene_locs, scene_mask, obj_ids, assigned_ids, questions, answers, is_eval=False, **kwargs):
        object_embed, object_img_embed = self.encode_object_feat(scene_feat, scene_img_feat, scene_locs)
        device = object_embed.device
        batch_size = object_embed.shape[0]
        proj_object_embed = self.object_proj(object_embed)
        proj_object_img_embed = self.object_img_proj(object_img_embed)

        # >>> GNN >>>
        edge_feats = neighbor_ids = None   # kept in scope for the attn bias below
        proj_graph_embed = None
        if self.gnn_enabled:
            edge_feats = kwargs.get('edge_feats')      # (B, N_edge, K, 512)
            neighbor_ids = kwargs.get('neighbor_ids')   # (B, N_edge, K)
            N_edge = edge_feats.shape[1]
            # GNN operates on raw Mask3D instance space (first N_edge objects)
            gnn_input = object_embed[:, :N_edge, :]     # (B, N_edge, 1024)
            gnn_locs = scene_locs[:, :N_edge, :]        # (B, N_edge, 6)
            gnn_mask = scene_mask[:, :N_edge]            # (B, N_edge)
            edge_feats = edge_feats.nan_to_num(0.0)   # guard against NaN in edge feature files
            graph_feats = self.gnn(gnn_input, gnn_locs, edge_feats, neighbor_ids, gnn_mask)  # (B, N_edge, hidden)
            proj_graph = self.graph_proj(graph_feats)    # (B, N_edge, llm_dim)
            # Pad to match full scene_feat dimension
            N_total = object_embed.shape[1]
            if N_edge < N_total:
                pad = torch.zeros(batch_size, N_total - N_edge, self.llm_dim, device=device, dtype=proj_graph.dtype)
                proj_graph_embed = torch.cat([proj_graph, pad], dim=1)  # (B, N_total, llm_dim)
            else:
                proj_graph_embed = proj_graph
        # <<< GNN <<<

        input_embed_list, attn_list, target_list = [], [], []
        max_seq_len = 0
        p_0_embed = self.p_0_embed.to(device)
        p_1_embed = self.p_1_embed.to(device)
        object_list_intervals = []
        # >>> Hierarchy >>>
        room_counts = []   # R_i per batch item (0 when use_hierarchy=False)
        if self.use_hierarchy:
            room_ids_batch = kwargs.get('room_ids')   # (B, max_obj_num)
            room_geo_list  = kwargs.get('room_geo')   # list of (R_i, 7)
            room_adj_list  = kwargs.get('room_adj')   # list of (R_i, R_i)
        else:
            room_ids_batch = room_geo_list = room_adj_list = None
        # <<< Hierarchy <<<

        # Batch-tokenize all prompts and answers → single llm_embed_tokens call each
        # end_sym may be a str or a list; use the first symbol as the training EOS marker.
        _train_end = self.end_sym[0] if isinstance(self.end_sym, list) else self.end_sym
        all_prompts = [f"{q} {self.role[1]}: " for q in questions]
        all_answers = [a + _train_end for a in answers]
        prompt_tok = self.llm_tokenizer(
            all_prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(device)
        answer_tok = self.llm_tokenizer(
            all_answers, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(device)
        prompt_lens = prompt_tok.attention_mask.sum(dim=1)   # (B,) real token counts
        answer_lens = answer_tok.attention_mask.sum(dim=1)   # (B,)
        # Single forward for each text type
        _prompt_embeds = self.llm_embed_tokens(prompt_tok.input_ids)  # (B, Lp, D)
        _answer_embeds = self.llm_embed_tokens(answer_tok.input_ids)  # (B, La, D)
        if self.train_emb:
            _pi = (prompt_tok.input_ids >= self.ori_vocab_size).unsqueeze(-1).float()
            _ai = (answer_tok.input_ids >= self.ori_vocab_size).unsqueeze(-1).float()
            _prompt_embeds = (1 - _pi) * _prompt_embeds.detach() + _pi * _prompt_embeds
            _answer_embeds = (1 - _ai) * _answer_embeds.detach() + _ai * _answer_embeds
        else:
            _prompt_embeds = _prompt_embeds.detach()
            _answer_embeds = _answer_embeds.detach()

        for i, question in enumerate(questions):
            Lp = prompt_lens[i].item()
            La = answer_lens[i].item()
            prompt_embed    = _prompt_embeds[i, :Lp]   # strip right-padding
            to_regress_embed = _answer_embeds[i, :La]
            ans_ids          = answer_tok.input_ids[i, :La]
            # Mask true padding tokens out of the loss target.
            # Guard: when pad_token==eos_token (e.g. LLaMA-3 fallback), skip masking
            # so the real end-of-sequence token is included in the loss.
            _pad_id = self.llm_tokenizer.pad_token_id
            _eos_id = self.llm_tokenizer.eos_token_id
            if _pad_id is not None and _pad_id != _eos_id:
                answer_target = ans_ids.masked_fill(ans_ids == _pad_id, -100)
            else:
                answer_target = ans_ids
            object_list_embed = self.get_object_list_embed(
                proj_object_embed[i],
                proj_object_img_embed[i] if self.add_img_token else None,
                scene_mask[i],
                obj_ids[i],
                assigned_ids[i],
                # >>> GNN >>>
                proj_graph_embed[i] if proj_graph_embed is not None else None,
                # <<< GNN <<<
            )
            # >>> Hierarchy: prepend room tokens to obj block >>>
            if self.use_hierarchy:
                if self.gnn_enabled:
                    room_feats_i = graph_feats[i]
                else:
                    # baseline: project Uni3D feats to gnn_hidden for room pooling
                    N_edge_i = int(scene_mask[i].sum())
                    room_feats_i = self.room_feat_proj(object_embed[i, :N_edge_i, :])
                room_embed_i = self._build_room_tokens(
                    room_feats_i, room_ids_batch[i], room_geo_list[i], scene_mask[i], device
                )  # (R_i*K, llm_dim)
                R_i    = room_embed_i.shape[0]
                obj_st = p_0_embed.shape[0] + R_i
                obj_ed = obj_st + object_list_embed.shape[0]
                object_list_intervals.append((obj_st, obj_ed))
                room_counts.append(R_i)
                wrapped_embed = torch.cat([p_0_embed, room_embed_i, object_list_embed, p_1_embed, prompt_embed], dim=0)
            else:
                obj_st = p_0_embed.shape[0]
                obj_ed = obj_st + object_list_embed.shape[0]
                object_list_intervals.append((obj_st, obj_ed))
                room_counts.append(0)
                wrapped_embed = torch.cat([p_0_embed, object_list_embed, p_1_embed, prompt_embed], dim=0)
            # <<< Hierarchy <<<
            wrapped_attn = torch.ones(wrapped_embed.size()[:-1], dtype=torch.long).to(wrapped_embed.device)
            empty_target = torch.full((wrapped_attn.shape[0],), -100, dtype=torch.long, device=device)

            target = torch.cat([empty_target, answer_target], dim=0)
            input_embed = torch.cat([wrapped_embed, to_regress_embed], dim=0)
            attn = torch.cat([wrapped_attn, answer_tok.attention_mask[i, :La]], dim=0)
            input_embed_list.append(input_embed)
            attn_list.append(attn)
            target_list.append(target)
            max_seq_len = max(max_seq_len, target.shape[0])
        
        _default_cap = 768
        _max_seq_cap = getattr(self.config.model, 'max_seq_len', _default_cap)
        max_seq_len = min(_max_seq_cap, max_seq_len)

        def pad_and_trim(tensor_list, max_len, batch_first=True, padding_value=0):
            padded = pad_sequence(tensor_list, batch_first=batch_first, padding_value=padding_value)
            if padded.shape[1] > max_len:
                return padded[:, :max_len]
            return padded
        
        input_embeds = pad_and_trim(input_embed_list, max_seq_len, batch_first=True, padding_value=0).to(device)
        targets = pad_and_trim(target_list, max_seq_len, batch_first=True, padding_value=-100).to(device)
        attention_mask = pad_and_trim(attn_list, max_seq_len, batch_first=True, padding_value=0).to(device)
        if self.bidirection:
            # Build a 4-D additive attention mask with a fully-connected block over
            # the object list region.
            #
            # Qwen3 (and modern HF models): _preprocess_mask_arguments returns any
            # 4D tensor AS-IS, which is then used as an additive bias in SDPA:
            #   0.0       → attend (no effect on scores)
            #   min_dtype → block  (-inf drives softmax weight to 0)
            input_dtype = input_embeds.dtype
            min_dtype = torch.finfo(input_dtype).min
            # triu(diagonal=1): upper triangle stays min_dtype, lower tri+diag → 0.0
            causal_mask = torch.full((max_seq_len, max_seq_len), fill_value=min_dtype, dtype=input_dtype, device=device)
            causal_mask = causal_mask.triu(diagonal=1)
            causal_mask = causal_mask[None, None, :, :].expand(input_embeds.shape[0], 1, -1, -1).clone()
            # Block padding key-columns: positions allowed by causal (0.0) but padded → min_dtype
            padding_mask = causal_mask[..., :].eq(0.0) * attention_mask[:, None, None, :].eq(0.0)
            causal_mask[..., :] = causal_mask[..., :].masked_fill(padding_mask, min_dtype)
            # Object block (+ room tokens if use_hierarchy): bidirectional
            for i in range(causal_mask.shape[0]):
                obj_st, obj_ed = object_list_intervals[i]
                block_st = obj_st - room_counts[i]   # room tokens sit before obj tokens
                if self.room_partitioned_mask and room_ids_batch is not None:
                    self._apply_room_partitioned_mask(
                        causal_mask, i, room_ids_batch[i], scene_mask[i],
                        obj_st, obj_ed, block_st, min_dtype,
                        assigned_ids_i=assigned_ids[i])
                else:
                    causal_mask[i, :, block_st:obj_ed, block_st:obj_ed] = 0.0
            attention_mask = causal_mask
        
        # label_weights = torch.ones(self.llm.config.vocab_size, device=device)
        # label_weights[self.objid_start_idx:self.objid_end_idx] = 10

        # >>> Attn bias >>>
        if self.n_bias_layers > 0 and edge_feats is not None:
            bias = self._compute_block_bias(
                edge_feats, neighbor_ids, scene_locs, assigned_ids, object_list_intervals,
                scene_mask, max_seq_len, device, input_embeds.dtype
            )
            if self.use_hierarchy and room_ids_batch is not None:
                room_bias = self._compute_room_bias(
                    room_ids_batch, room_geo_list, room_adj_list,
                    room_counts, object_list_intervals, scene_locs, scene_mask,
                    max_seq_len, device, input_embeds.dtype,
                    assigned_ids_batch=assigned_ids,
                )
                bias = bias + room_bias   # non-overlapping regions
            for idx in range(self.n_bias_layers):
                self.bias_store[idx] = bias
        # <<< Attn bias <<<

        with self.maybe_autocast():
            if (self._llm_is_vlm_wrapper
                    and attention_mask is not None
                    and attention_mask.dim() == 4):
                # Gemma3ForConditionalGeneration uses attention_mask for loss computation
                # (shift_logits[mask != 0]) and crashes on a 4D tensor.  Inject the mask
                # via a one-shot hook on the inner text model instead, and pass None to
                # the top-level forward so it skips the loss-masking path.
                # Targets already have -100 on non-answer positions so loss is correct.
                _mask_4d = attention_mask
                _fired = {"v": False}
                _inner_text_model = _llm_get_inner_model(self.llm)
                def _train_mask_hook(module, args, kwargs):
                    if not _fired["v"]:
                        _fired["v"] = True
                        kwargs['attention_mask'] = _mask_4d
                    return args, kwargs
                _hook_handle = _inner_text_model.register_forward_pre_hook(
                    _train_mask_hook, with_kwargs=True
                )
                outputs = self.llm(
                    inputs_embeds=input_embeds,
                    attention_mask=None,
                    return_dict=True,
                    labels=targets,
                )
                _hook_handle.remove()
            else:
                outputs = self.llm(
                    inputs_embeds=input_embeds,
                    attention_mask=attention_mask,
                    return_dict=True,
                    labels=targets,
                )
        self.bias_store.clear()  # >>> Attn bias <<<

        return dict(
            loss=outputs.loss,
            obj_norm=proj_object_embed.norm(dim=-1).mean().detach().cpu(),
            obj_img_norm=proj_object_img_embed.norm(dim=-1).mean().detach().cpu(),
            objid_norm=self.get_objid_embeds().norm(dim=-1).mean().detach().cpu(),
            # >>> GNN >>>
            graph_norm=proj_graph_embed.norm(dim=-1).mean().detach().cpu() if proj_graph_embed is not None else 0.,
            # <<< GNN <<<
            max_seq_len=max_seq_len
        )

    def evaluate(self, scene_feat, scene_img_feat, scene_locs, scene_mask, custom_prompt, obj_ids, assigned_ids, is_eval=True, **kwargs):
        object_embed, object_img_embed = self.encode_object_feat(scene_feat, scene_img_feat, scene_locs)
        device = object_embed.device
        batch_size, obj_num = object_embed.shape[:2]
        proj_object_embed = self.object_proj(object_embed)
        proj_object_img_embed = self.object_img_proj(object_img_embed)
        # >>> GNN >>>
        edge_feats = neighbor_ids = None   # kept in scope for the attn bias below
        proj_graph_embed = None
        graph_feats = None  # safe reference for hierarchy block below
        if self.gnn_enabled:
            edge_feats = kwargs.get('edge_feats')      # (B, N_edge, K, 512)
            neighbor_ids = kwargs.get('neighbor_ids')   # (B, N_edge, K)
            N_edge = edge_feats.shape[1]
            gnn_input = object_embed[:, :N_edge, :]
            gnn_locs = scene_locs[:, :N_edge, :]
            gnn_mask = scene_mask[:, :N_edge]
            edge_feats = edge_feats.nan_to_num(0.0)   # guard against NaN in edge feature files
            graph_feats = self.gnn(gnn_input, gnn_locs, edge_feats, neighbor_ids, gnn_mask)
            proj_graph = self.graph_proj(graph_feats)
            N_total = object_embed.shape[1]
            if N_edge < N_total:
                pad = torch.zeros(batch_size, N_total - N_edge, self.llm_dim, device=device, dtype=proj_graph.dtype)
                proj_graph_embed = torch.cat([proj_graph, pad], dim=1)
            else:
                proj_graph_embed = proj_graph
        # <<< GNN <<<

        output_texts = []
        p_0_embed = self.p_0_embed.to(device).unsqueeze(0)
        p_1_embed = self.p_1_embed.to(device).unsqueeze(0)
        # >>> Hierarchy >>>
        if self.use_hierarchy:
            eval_room_ids = kwargs.get('room_ids')   # (B, max_obj_num)
            eval_room_geo = kwargs.get('room_geo')   # list of (R_i, 7)
            eval_room_adj = kwargs.get('room_adj')   # list of (R_i, R_i)
        else:
            eval_room_ids = eval_room_geo = eval_room_adj = None
        # <<< Hierarchy <<<
        # Clone so in-place reorder doesn't corrupt the batch tensor from the dataloader
        if self.obj_reorder:
            assigned_ids = assigned_ids.clone()
        for i in range(batch_size):
            tmp_prompt = f" {custom_prompt[i]} {self.role[1]}: "
            tmp_prompt = update_caption(tmp_prompt, assigned_ids[i])
            prompt_embed = self.get_text_emb(tmp_prompt, device=device)

            scene_mask_i = scene_mask[i]    # may be replaced by filtered version

            # >>> Semantic object reordering >>>
            if self.obj_reorder:
                N_valid_i = int(scene_mask_i.sum())
                if N_valid_i > 1:
                    # Query vector: mean of question token embeddings (already computed)
                    q_emb = prompt_embed.squeeze(0).mean(0, keepdim=True)  # (1, llm_dim)
                    # Object embeddings in LLM space
                    slots = assigned_ids[i, :N_valid_i]                    # (N_valid,)
                    obj_embs = proj_object_embed[i, slots]                 # (N_valid, llm_dim)
                    scores = F.cosine_similarity(q_emb, obj_embs)          # (N_valid,)
                    order  = scores.argsort(descending=True)
                    assigned_ids[i, :N_valid_i] = slots[order]

                    # Optional top-K: mask out objects beyond rank K
                    if self.obj_topk is not None:
                        keep = min(self.obj_topk, N_valid_i)
                        scene_mask_i = scene_mask_i.clone()
                        scene_mask_i[keep:N_valid_i] = False
            # <<< Semantic object reordering <<<

            object_list_embed = self.get_object_list_embed(
                proj_object_embed[i],
                proj_object_img_embed[i] if self.add_img_token else None,
                scene_mask_i,
                obj_ids[i],
                assigned_ids[i],
                # >>> GNN >>>
                proj_graph_embed[i] if proj_graph_embed is not None else None,
                # <<< GNN <<<
            )
            object_list_embed = object_list_embed.unsqueeze(0)
            # >>> Hierarchy: prepend room tokens >>>
            if self.use_hierarchy and eval_room_ids is not None:
                if self.gnn_enabled and graph_feats is not None:
                    room_feats_i = graph_feats[i]
                else:
                    N_edge_i = int(scene_mask[i].sum())
                    room_feats_i = self.room_feat_proj(object_embed[i, :N_edge_i, :])
                room_embed_i = self._build_room_tokens(
                    room_feats_i, eval_room_ids[i], eval_room_geo[i], scene_mask[i], device
                ).unsqueeze(0)  # (1, R_i*K, llm_dim)
                R_i    = room_embed_i.shape[1]
                wrapped_embed = torch.cat([p_0_embed, room_embed_i, object_list_embed, p_1_embed, prompt_embed], dim=1)
            else:
                R_i = 0
                wrapped_embed = torch.cat([p_0_embed, object_list_embed, p_1_embed, prompt_embed], dim=1)
            # <<< Hierarchy <<<
            obj_st = p_0_embed.shape[1] + R_i
            obj_ed = obj_st + object_list_embed.shape[1]

            attention_mask = None
            if self.bidirection:
                seq_len = wrapped_embed.shape[1]
                min_dtype = torch.finfo(wrapped_embed.dtype).min
                attention_mask = torch.full((seq_len, seq_len), fill_value=min_dtype, dtype=wrapped_embed.dtype, device=device)
                attention_mask = attention_mask.triu(diagonal=1)
                attention_mask = attention_mask[None, None, :, :].expand(1, 1, -1, -1).clone()
                block_st = obj_st - R_i   # = p_0_embed.shape[1] always
                room_ids_i_eval = eval_room_ids[i] if (self.use_hierarchy and eval_room_ids is not None) else None
                if self.room_partitioned_mask and room_ids_i_eval is not None:
                    self._apply_room_partitioned_mask(
                        attention_mask, 0, room_ids_i_eval, scene_mask_i,
                        obj_st, obj_ed, block_st, min_dtype,
                        assigned_ids_i=assigned_ids[i])
                else:
                    attention_mask[:, :, block_st:obj_ed, block_st:obj_ed] = 0.0

            # >>> Attn bias >>>
            if self.n_bias_layers > 0 and edge_feats is not None:
                seq_len = wrapped_embed.shape[1]
                bias = self._compute_block_bias(
                    edge_feats[[i]], neighbor_ids[[i]], scene_locs[[i]], assigned_ids[[i]],
                    [(obj_st, obj_ed)],
                    scene_mask[[i]], seq_len, device, wrapped_embed.dtype
                )
                if self.use_hierarchy and eval_room_ids is not None:
                    room_bias = self._compute_room_bias(
                        eval_room_ids[[i]], [eval_room_geo[i]], [eval_room_adj[i]],
                        [R_i], [(obj_st, obj_ed)], scene_locs[[i]], scene_mask[[i]],
                        seq_len, device, wrapped_embed.dtype,
                        assigned_ids_batch=assigned_ids[[i]],
                    )
                    bias = bias + room_bias
                for idx in range(self.n_bias_layers):
                    self.bias_store[idx] = bias
            # <<< Attn bias <<<

            with self.maybe_autocast():
                gen_kwargs = dict(
                    inputs_embeds=wrapped_embed,
                    max_new_tokens=self.max_txt_len,
                    num_beams=5,
                    min_length=1,
                    repetition_penalty=3.0,
                    length_penalty=1,
                    temperature=1.0,
                )
                if attention_mask is not None:
                    # Passing a 4D mask as
                    # attention_mask to generate() breaks beam search.
                    # HF's _update_model_kwargs_for_generation tries to extend the 4D
                    # mask each decode step (designed for 2D only), corrupting
                    # position_ids → RoPE shape mismatch.
                    #
                    # Fix: hook Qwen3Model.forward (the inner transformer, always
                    # called regardless of PEFT wrapping) and inject the 4D mask
                    # ONLY when past_key_values is None (= prefill). Decode steps
                    # naturally receive past_key_values != None and are left alone.
                    _prefill_mask = attention_mask  # (1, 1, seq_len, seq_len)
                    # Sanity-check: must be 4D additive {min_dtype, 0.0} mask.
                    # Use tolerance instead of == 0.0 to survive minor fp quirks.
                    _mx = float(_prefill_mask.max())
                    _mn = float(_prefill_mask.min())
                    assert _prefill_mask.dim() == 4 and abs(_mx) < 1e-6 and _mn < -1e20, \
                        f"prefill mask must be 4D additive (|max|<1e-6, min<-1e20), " \
                        f"got shape={tuple(_prefill_mask.shape)} max={_mx:.3e} min={_mn:.3e}"
                    # Hook Qwen3ForCausalLM — the object generate()'s inner loop calls
                    # via self(**model_inputs).
                    #   LoRA  : self.llm is PeftModelForCausalLM; PEFT's generate()
                    #           redirects to base_model.generate(), which via __getattr__
                    #           resolves to Qwen3ForCausalLM.generate().  The loop's
                    #           self(**…) is Qwen3ForCausalLM.  Reach it via .model
                    #           (PEFT __getattr__ → LoraModel.model = Qwen3ForCausalLM).
                    #   No LoRA: self.llm IS Qwen3ForCausalLM; use it directly.
                    # Hooking one level deeper (Qwen3Model) was empirically confirmed
                    # not to fire — do not go to .model.model.
                    _inner_model = _llm_unwrap(self.llm)
                    _fired = {"v": False}
                    def _prefill_hook(module, args, kwargs):
                        if _fired["v"]:          # inject exactly once
                            return args, kwargs
                        pkv = kwargs.get('past_key_values')
                        # Detect prefill step.  Old HF: pkv is None.
                        # New HF (≥4.40 DynamicCache): pkv is an empty DynamicCache
                        # with get_seq_length()==0 — never None even on first call.
                        is_prefill = (
                            pkv is None
                            or (hasattr(pkv, 'get_seq_length') and pkv.get_seq_length() == 0)
                            or (isinstance(pkv, (list, tuple)) and len(pkv) == 0)
                        )
                        if is_prefill:
                            kwargs['attention_mask'] = _prefill_mask
                            _fired["v"] = True
                        return args, kwargs
                    _hook = _inner_model.register_forward_pre_hook(
                        _prefill_hook, with_kwargs=True)
                    # Pass 2D all-ones mask in gen_kwargs so HF's beam-search loop
                    # can correctly manage position_ids during decode steps.
                    # Using wrapped_embed.shape[0] instead of 1 is future-safe for
                    # batch generation; currently eval loops per-sample so it is 1.
                    gen_kwargs['attention_mask'] = torch.ones(
                        wrapped_embed.shape[0], seq_len, dtype=torch.long, device=device)
                    try:
                        outputs = self.llm.generate(**gen_kwargs)
                    finally:
                        _hook.remove()
                    assert _fired["v"], \
                        "Prefill hook never fired — _inner_model is wrong; " \
                        "bidirectional mask was NOT applied during generation!"
                else:
                    # Suppress "pad token == eos token" warning by providing an
                    # explicit all-ones attention mask (no padding in our embeds).
                    gen_kwargs['attention_mask'] = torch.ones(
                        wrapped_embed.shape[0], wrapped_embed.shape[1],
                        dtype=torch.long, device=device)
                    outputs = self.llm.generate(**gen_kwargs)
            self.bias_store.clear()  # >>> Attn bias <<<
            output_token = outputs[0]
            output_text = self.llm_tokenizer.decode(output_token)
            # end_sym may be a str or a list of stop tokens (e.g. LLaMA-3-Instruct
            # can stop at either <|end_of_text|> or <|eot_id|>).
            _stop_syms = self.end_sym if isinstance(self.end_sym, list) else [self.end_sym]
            for _sym in _stop_syms:
                output_text = output_text.split(_sym)[0]
            output_text = output_text.replace('  ', ' ').replace(' .', '.').strip()
            output_text = recover_caption(output_text, assigned_ids[i].tolist())
            output_texts.append(output_text)
        return output_texts

    # >>> Probe helper >>>
    def get_last_hidden(self, input_embeds, attention_mask):
        """Run LLM with output_hidden_states=True, return last-layer hidden states.

        Used by probe/run.py.  The caller builds input_embeds and attention_mask;
        this method only handles the LLM call and bias_store bookkeeping.

        Returns: (1, S, llm_dim) float32
        """
        S, device, dtype = input_embeds.shape[1], input_embeds.device, input_embeds.dtype
        if self.n_bias_layers > 0 and len(self.bias_store) == 0:
            # Caller has not pre-populated bias_store — neutralise hooks with zeros.
            # If caller already set bias_store (e.g. from _compute_room_bias), leave it.
            self.bias_store = {
                i: torch.zeros(1, self.n_bias_heads, S, S, device=device, dtype=dtype)
                for i in range(self.n_bias_layers)
            }
        with self.maybe_autocast():
            out = self.llm(
                inputs_embeds=input_embeds,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
        self.bias_store.clear()
        return out.hidden_states[-1].float()   # (1, S, llm_dim)
    # <<< Probe helper <<<

    def forward(self, **kwargs):
        if "answers" in kwargs:
            return self.forward_train(**kwargs)
        if "custom_prompt" in kwargs:
            return self.evaluate(**kwargs)
        return None

    def _get_text_len(self, text):
        return self.llm_tokenizer(text, return_tensors="pt").input_ids.shape[1]

    def maybe_autocast(self, dtype=torch.bfloat16):
        # if on cpu, don't use autocast
        # if on gpu, use autocast with dtype if provided, otherwise use torch.float16
        enable_autocast = self.device != torch.device("cpu")

        if enable_autocast:
            return torch.cuda.amp.autocast(dtype=dtype)
        else:
            return contextlib.nullcontext()

    @property
    def device(self):
        return list(self.parameters())[0].device
