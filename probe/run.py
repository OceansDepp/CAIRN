"""probe/run.py — Same-room binary classification probe.

Two configs to compare:
  Config A  (--use_hierarchy False):  frozen LLM + frozen backbone, MLP head only.
  Config B  (--use_hierarchy True):   frozen LLM + frozen backbone, train hierarchy
                                       params + MLP head.

Both start from the same single-room checkpoint.  Hierarchy params are always
re-initialised before training (they were never trained on multi-room tasks).

How it works:
  1. probe_forward() builds input_embeds + attention_mask exactly as
     forward_train does, then calls model.get_last_hidden() — no hooks,
     no layer-path branching.
  2. Extract 3D-token hidden state for phys_i and phys_j:
       pos = obj_st + slot * T + T_3D_OFFSET
     With identity assigned_ids (no shuffle): slot == phys_idx.
  3. SameRoomProbeHead([h_i, h_j, |h_i-h_j|, h_i*h_j]) → BCE loss.

Usage:
  CUDA_VISIBLE_DEVICES=0 python probe/run.py \
      scripts/config.py \
      --ckpt /path/to/single_room.pth \
      --use_hierarchy True \
      --n_pairs 4000 --val_pairs 1000 \
      --epochs 30 --lr 1e-3 --device cuda:0
"""
import argparse
import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from probe.dataset import SameRoomProbeDataset
from probe.head import SameRoomProbeHead

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Same-room probe experiment")
    p.add_argument("config_file",             help="Path to scripts/config.py")
    p.add_argument("--ckpt",       required=True, help="Single-room checkpoint (.pth)")
    p.add_argument("--use_hierarchy",
                   type=lambda x: x.lower() != 'false',
                   default=True,   help="Config B=True, Config A=False")
    p.add_argument("--n_pairs",    type=int,   default=4000)
    p.add_argument("--val_pairs",  type=int,   default=1000)
    p.add_argument("--epochs",     type=int,   default=30)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--device",     default="cuda:0")
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--wandb",      action="store_true")
    p.add_argument("--run_name",   default=None)
    p.add_argument("--head_hidden", type=int,  default=256)
    p.add_argument("--no_preextract", action="store_true",
                   help="Disable pre-extraction for Config A (slow, for debugging)")
    p.add_argument("--cache_file",  default=None,
                   help="Path to save/load pre-extracted features (.pt)")
    p.add_argument("--batch_size",  type=int, default=32,
                   help="Batch size for cached-feature training (Config A only)")
    args, extras = p.parse_known_args()
    args.extras = extras
    return args


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_file, use_hierarchy, extras):
    sys.argv = [sys.argv[0], config_file] + extras
    from utils.config import Config
    cfg = Config.get_config()
    cfg.model.use_hierarchy = use_hierarchy
    cfg.batch_size   = 1
    cfg.gpu_num      = 1
    cfg.debug        = False
    cfg.wandb.enable = False
    cfg.do_save      = False
    cfg.evaluate     = False
    return cfg


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

HIERARCHY_PARAM_KEYS = [
    'room_token_proj', 'room_obj_bias_proj', 'room_room_bias_proj',
    'room_pool_q', 'room_pool_k', 'room_type_embed', 'room_feat_proj',
]


def get_3d_offset(model):
    """Index of the 3D-feature token within each object's T-token block.
    GNN      [objid, 3d, img, graph] → 1
    Baseline [objid, 3d, img]        → 1
    """
    return 1


def configure_grad(model, use_hierarchy):
    for p in model.parameters():
        p.requires_grad_(False)
    if use_hierarchy:
        n = 0
        for name, p in model.named_parameters():
            if any(k in name for k in HIERARCHY_PARAM_KEYS):
                p.requires_grad_(True)
                n += p.numel()
        print(f"  Hierarchy trainable params: {n/1e6:.3f}M")
    else:
        print("  Config A: all model params frozen (probe head only).")


# ---------------------------------------------------------------------------
# Core forward: batch → (h_i, h_j)
# ---------------------------------------------------------------------------

def probe_forward(model, batch, device, use_hierarchy, t_3d_offset):
    """Build input_embeds + mask, call model.get_last_hidden, extract h_i/h_j.

    With identity assigned_ids: slot k == phys k for valid objects.
    pos_3d(phys_k) = obj_st + phys_k * T + t_3d_offset.
    """
    scene_feat     = batch['scene_feat'].to(device)       # (1, N, D)
    scene_img_feat = batch['scene_img_feat'].to(device)   # (1, N, D)
    scene_locs     = batch['scene_locs'].to(device)       # (1, N, 6)
    scene_mask     = batch['scene_mask'].to(device)       # (1, N) int
    assigned_ids   = batch['assigned_ids'].to(device)     # (1, N) identity
    edge_feats     = batch['edge_feats'].to(device)       # (1, N, K, 512)
    neighbor_ids   = batch['neighbor_ids'].to(device)     # (1, N, K)
    phys_i         = batch['phys_i'].item()
    phys_j         = batch['phys_j'].item()

    # ---- object encoding (same as forward_train) ----------------------------
    object_embed, object_img_embed = model.encode_object_feat(
        scene_feat, scene_img_feat, scene_locs
    )
    proj_obj     = model.object_proj(object_embed)
    proj_obj_img = model.object_img_proj(object_img_embed)


    # ---- GNN -----------------------------------------------------------------
    graph_feats = proj_graph = None

    if model.gnn_enabled:
        N_e         = edge_feats.shape[1]
        graph_feats = model.gnn(
            object_embed[:, :N_e], scene_locs[:, :N_e],
            edge_feats.nan_to_num(0.0), neighbor_ids, scene_mask[:, :N_e].bool()
        )
        proj_graph_ = model.graph_proj(graph_feats)
        if N_e < object_embed.shape[1]:
            pad = torch.zeros(1, object_embed.shape[1] - N_e, model.llm_dim,
                              device=device, dtype=proj_graph_.dtype)
            proj_graph = torch.cat([proj_graph_, pad], dim=1)
        else:
            proj_graph = proj_graph_

    # ---- per-object token list (i=0) ----------------------------------------
    obj_ids_dummy = torch.arange(model.max_obj_num, device=device)
    obj_embed_list = model.get_object_list_embed(
        proj_obj[0],
        proj_obj_img[0] if model.add_img_token else None,
        scene_mask[0],
        obj_ids_dummy,
        assigned_ids[0],
        proj_graph[0] if proj_graph is not None else None,
    )  # (N_v * T, llm_dim)

    # ---- room tokens + sequence layout  -------------------------------------
    p0 = model.p_0_embed.to(device)
    p1 = model.p_1_embed.to(device)

    if use_hierarchy:
        room_ids = batch['room_ids'].to(device)          # (1, N)
        room_geo = batch['room_geo'][0].to(device)       # (R, 7) — strip batch dim

        room_feats_i = (
            graph_feats[0] if model.gnn_enabled
            else model.room_feat_proj(
                object_embed[0, :int(scene_mask[0].sum()), :]
            )
        )
        room_embed = model._build_room_tokens(
            room_feats_i, room_ids[0], room_geo, scene_mask[0], device
        )  # (R*K, llm_dim)
        R = room_embed.shape[0]
        obj_st = p0.shape[0] + R
        obj_ed = obj_st + obj_embed_list.shape[0]
        sequence = torch.cat([p0, room_embed, obj_embed_list, p1], dim=0)
    else:
        obj_st = p0.shape[0]
        obj_ed = obj_st + obj_embed_list.shape[0]
        sequence = torch.cat([p0, obj_embed_list, p1], dim=0)

    N_v = int(scene_mask[0].sum())
    T   = (obj_ed - obj_st) // N_v
    S   = sequence.shape[0]

    input_embeds = sequence.unsqueeze(0)   # (1, S, llm_dim)

    # ---- attention mask (causal, with optional room partition) --------------
    dtype     = sequence.dtype
    min_dtype = torch.finfo(dtype).min

    causal_mask = torch.zeros(1, 1, S, S, dtype=dtype, device=device)
    causal_mask[0, 0] = torch.triu(
        torch.full((S, S), min_dtype, dtype=dtype, device=device), diagonal=1
    )

    if use_hierarchy:
        model._apply_room_partitioned_mask(
            causal_mask, 0,
            room_ids[0], scene_mask[0],
            obj_st, obj_ed, p0.shape[0], min_dtype,
            assigned_ids_i=assigned_ids[0],
        )
    elif model.bidirection:
        causal_mask[0, 0, obj_st:obj_ed, obj_st:obj_ed] = 0.0

    # ---- room bias (full hierarchy: populate bias_store before LLM call) ---
    if use_hierarchy and model.n_bias_layers > 0:
        room_adj = batch['room_adj'][0]   # (R_rooms, R_rooms) bool — no device move needed
        room_bias = model._compute_room_bias(
            room_ids,                     # (1, max_obj)
            [room_geo],                   # list of (R_rooms, 7)
            [room_adj],                   # list of (R_rooms, R_rooms)
            [R],                          # room_counts: [R*K slots]
            [(obj_st, obj_ed)],           # obj_intervals
            scene_locs,                   # (1, max_obj, 6)
            scene_mask,                   # (1, max_obj) int
            S,                            # max_seq_len
            device, sequence.dtype,
            assigned_ids_batch=assigned_ids,
        )  # (1, H, S, S)
        model.bias_store = {idx: room_bias for idx in range(model.n_bias_layers)}

    # ---- LLM forward --------------------------------------------------------
    hidden = model.get_last_hidden(input_embeds, causal_mask)  # (1, S, llm_dim)

    # ---- extract 3D-token positions (slot k == phys k with identity aids) ---
    h_i = hidden[0, obj_st + phys_i * T + t_3d_offset, :]
    h_j = hidden[0, obj_st + phys_j * T + t_3d_offset, :]
    return h_i, h_j


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, probe_head, loader, device, use_hierarchy, t_3d_offset):
    probe_head.eval()
    correct = total = 0
    total_loss = 0.0
    for batch in loader:
        label = batch['label'].to(device)
        h_i, h_j = probe_forward(model, batch, device, use_hierarchy, t_3d_offset)
        logit = probe_head(h_i.unsqueeze(0), h_j.unsqueeze(0))
        total_loss += SameRoomProbeHead.loss(logit, label).item()
        correct    += ((logit.sigmoid() > 0.5).float() == label).sum().item()
        total      += label.numel()
    probe_head.train()
    return correct / max(total, 1), total_loss / max(len(loader), 1)


# ---------------------------------------------------------------------------
# Pre-extraction (Config A only — frozen LLM, deterministic outputs)
# ---------------------------------------------------------------------------

@torch.no_grad()
def preextract_features(model, loader, device, t_3d_offset, desc=""):
    """Run probe_forward once for every sample, return CPU tensors (N, llm_dim) x2."""
    H_i_list, H_j_list, L_list = [], [], []
    n = len(loader)
    for idx, batch in enumerate(loader):
        if idx % 20 == 0:
            print(f"  {desc} extracting {idx}/{n} …", flush=True)
        h_i, h_j = probe_forward(model, batch, device,
                                 use_hierarchy=False, t_3d_offset=t_3d_offset)
        H_i_list.append(h_i.cpu())
        H_j_list.append(h_j.cpu())
        L_list.append(batch['label'].float())
    return (torch.stack(H_i_list),   # (N, D)
            torch.stack(H_j_list),   # (N, D)
            torch.cat(L_list))       # (N,)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    cfg   = load_config(args.config_file, args.use_hierarchy, args.extras)
    label = ("Config B (hierarchy ON)" if args.use_hierarchy
             else "Config A (no hierarchy)")
    print(f"\n{'='*60}\n  Same-Room Probe  —  {label}\n{'='*60}\n")

    if args.wandb:
        import wandb
        wandb.init(project="cairn-probe",
                   name=args.run_name or
                        f"probe_{'hier' if args.use_hierarchy else 'base'}"
                        f"_n{args.n_pairs}_ep{args.epochs}",
                   config=vars(args))

    # ---- model ---------------------------------------------------------------
    print("Building Cairn model …")
    from models.cairn import Cairn
    model = Cairn(cfg).to(device)

    if args.use_hierarchy:
        print("  Re-initialising hierarchy params …")
        for name, module in model.named_modules():
            if any(k in name for k in HIERARCHY_PARAM_KEYS):
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, std=0.02)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.Embedding):
                    nn.init.normal_(module.weight, std=0.02)
                elif isinstance(module, nn.LayerNorm):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)

    print(f"  Loading: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location='cpu')
    msg  = model.load_state_dict(ckpt.get('model', ckpt), strict=False)
    if msg.missing_keys:
        print(f"  Missing ({len(msg.missing_keys)}): {msg.missing_keys[:5]} …")

    configure_grad(model, args.use_hierarchy)
    model.eval()
    if args.use_hierarchy:
        for name, m in model.named_modules():
            if any(k in name for k in HIERARCHY_PARAM_KEYS):
                m.train()
        # Gradient checkpointing: LLM must be in train mode for recomputation.
        # LLM params stay frozen (requires_grad=False); only hierarchy params train.
        model.llm.train()
        model.llm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        print("  Gradient checkpointing enabled (use_reentrant=False).")

    t_3d_offset = get_3d_offset(model)
    print(f"  3D-token offset: {t_3d_offset}")

    # ---- probe head ----------------------------------------------------------
    probe_head = SameRoomProbeHead(model.llm_dim, hidden=args.head_hidden).to(device)
    print(f"  Head: 4×{model.llm_dim} → {args.head_hidden} → 1")

    # ---- data ----------------------------------------------------------------
    anno = os.environ.get("ANNO_ROOT", "annotations")
    all_data = SameRoomProbeDataset(
        feat_file      = f"{anno}/hm3d_multiroom_uni3d_feats.pt",
        img_feat_file  = f"{anno}/hm3d_multiroom_img_feats.pt",
        attr_file      = f"{anno}/hm3d_multiroom_attributes.pt",
        edge_feat_file = f"{anno}/hm3d_multiroom_edge_features_k4.pt",
        room_info_file = f"{anno}/hm3d_multiroom_room_info.pt",
        n_pairs        = args.n_pairs + args.val_pairs,
        seed=args.seed, max_obj_num=cfg.model.max_obj_num, edge_knn=4,
    )
    n_train = min(args.n_pairs, len(all_data) - args.val_pairs)
    n_val   = len(all_data) - n_train
    train_ds, val_ds = random_split(
        all_data, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed)
    )
    print(f"  Train: {len(train_ds)}  Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                              num_workers=0, collate_fn=_collate1)
    val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False,
                              num_workers=0, collate_fn=_collate1)

    # ---- pre-extraction for Config A (frozen LLM → cache once, train MLP fast) -
    use_preextract = (not args.use_hierarchy) and (not args.no_preextract)

    if use_preextract:
        cache_file = args.cache_file or f"/tmp/probe_cache_n{args.n_pairs}_v{args.val_pairs}_s{args.seed}.pt"
        if os.path.exists(cache_file):
            print(f"\nLoading cached features from {cache_file} …")
            cached = torch.load(cache_file, map_location='cpu')
            tr_hi, tr_hj, tr_lb = cached['tr_hi'], cached['tr_hj'], cached['tr_lb']
            va_hi, va_hj, va_lb = cached['va_hi'], cached['va_hj'], cached['va_lb']
        else:
            print("\nPre-extracting features (frozen LLM, one-time) …")
            tr_hi, tr_hj, tr_lb = preextract_features(
                model, train_loader, device, t_3d_offset, desc="train")
            va_hi, va_hj, va_lb = preextract_features(
                model, val_loader,   device, t_3d_offset, desc="val  ")
            torch.save({'tr_hi': tr_hi, 'tr_hj': tr_hj, 'tr_lb': tr_lb,
                        'va_hi': va_hi, 'va_hj': va_hj, 'va_lb': va_lb}, cache_file)
            print(f"  Saved to {cache_file}")

        # free the big model from GPU now that features are extracted
        model.cpu()
        torch.cuda.empty_cache()

        tr_ds_fast = TensorDataset(tr_hi, tr_hj, tr_lb)
        va_ds_fast = TensorDataset(va_hi, va_hj, va_lb)
        tr_ldr_fast = DataLoader(tr_ds_fast, batch_size=args.batch_size, shuffle=True)
        va_ldr_fast = DataLoader(va_ds_fast, batch_size=args.batch_size)

        trainable = list(probe_head.parameters())
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.epochs * len(tr_ldr_fast)
        )

        print("\nTraining (cached features) …\n")
        best_val = 0.0
        for epoch in range(1, args.epochs + 1):
            probe_head.train()
            run_loss = run_ok = run_n = 0
            for hi, hj, lbl in tr_ldr_fast:
                hi, hj, lbl = hi.to(device), hj.to(device), lbl.to(device)
                logit = probe_head(hi, hj)
                loss  = SameRoomProbeHead.loss(logit, lbl)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step(); sch.step()
                with torch.no_grad():
                    run_ok   += ((logit.detach().sigmoid() > 0.5).float() == lbl).sum().item()
                    run_n    += lbl.numel()
                    run_loss += loss.item()

            probe_head.eval()
            with torch.no_grad():
                v_ok = v_n = 0; v_loss = 0.0
                for hi, hj, lbl in va_ldr_fast:
                    hi, hj, lbl = hi.to(device), hj.to(device), lbl.to(device)
                    logit = probe_head(hi, hj)
                    v_loss += SameRoomProbeHead.loss(logit, lbl).item()
                    v_ok   += ((logit.sigmoid() > 0.5).float() == lbl).sum().item()
                    v_n    += lbl.numel()
            val_acc  = v_ok / max(v_n, 1)
            val_loss = v_loss / max(len(va_ldr_fast), 1)
            best_val = max(best_val, val_acc)
            print(f"Ep {epoch:3d}/{args.epochs} | "
                  f"tr loss={run_loss/len(tr_ldr_fast):.4f} acc={run_ok/run_n:.3f} | "
                  f"val loss={val_loss:.4f} acc={val_acc:.3f} | best={best_val:.3f}",
                  flush=True)
            if args.wandb:
                import wandb
                wandb.log({"train/loss": run_loss/len(tr_ldr_fast),
                           "train/acc": run_ok/run_n,
                           "val/loss": val_loss, "val/acc": val_acc}, step=epoch)

        print(f"\nBest val acc: {best_val:.4f}")
        if args.wandb:
            import wandb
            wandb.log({"best_val_acc": best_val})
            wandb.finish()
        return

    # ---- online training loop (Config B — hierarchy params need grad) --------
    trainable = list(probe_head.parameters())
    if args.use_hierarchy:
        trainable += [p for p in model.parameters() if p.requires_grad]

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * len(train_loader)
    )

    print("\nTraining …\n")
    best_val = 0.0
    for epoch in range(1, args.epochs + 1):
        probe_head.train()
        run_loss = run_ok = run_n = 0

        for batch in train_loader:
            label = batch['label'].to(device)
            h_i, h_j = probe_forward(model, batch, device,
                                     args.use_hierarchy, t_3d_offset)
            logit = probe_head(h_i.unsqueeze(0), h_j.unsqueeze(0))
            loss  = SameRoomProbeHead.loss(logit, label)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sch.step()

            with torch.no_grad():
                run_ok   += ((logit.detach().sigmoid() > 0.5).float() == label).sum().item()
                run_n    += label.numel()
                run_loss += loss.item()

        val_acc, val_loss = evaluate(model, probe_head, val_loader, device,
                                     args.use_hierarchy, t_3d_offset)
        best_val = max(best_val, val_acc)
        print(f"Ep {epoch:3d}/{args.epochs} | "
              f"tr loss={run_loss/len(train_loader):.4f} acc={run_ok/run_n:.3f} | "
              f"val loss={val_loss:.4f} acc={val_acc:.3f} | best={best_val:.3f}",
              flush=True)

        if args.wandb:
            import wandb
            wandb.log({"train/loss": run_loss/len(train_loader),
                       "train/acc": run_ok/run_n,
                       "val/loss": val_loss, "val/acc": val_acc}, step=epoch)

    print(f"\nBest val acc: {best_val:.4f}")
    if args.wandb:
        import wandb
        wandb.log({"best_val_acc": best_val})
        wandb.finish()


def _collate1(batch):
    """batch_size=1 collate — add batch dim to all tensors."""
    assert len(batch) == 1
    out = {}
    for k, v in batch[0].items():
        out[k] = v.unsqueeze(0) if isinstance(v, torch.Tensor) else v
    return out


if __name__ == '__main__':
    main()
