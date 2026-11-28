"""GNN encoder reconstruction test — features + geometry.

Trains NodeDecoder and EdgeDecoder to reconstruct both semantic features
and geometric information from GNN-encoded outputs.

Targets:
  Node: uni3d_feats (1024d, L2-norm) + norm_center_xyz (3d) + sizes (3d)
  Edge: vlsat_feats (512d, L2-norm) + edge_geo [delta_xyz (3d), dist (1d)]

Metrics:
  Features   → cosine similarity (unit-vector targets)
  Geometry   → MAE, R²; edge direction → dir-cosine; edge dist → relative MAE

Modes:
  scratch (default) — jointly train encoder + decoders on fixed synthetic data
  freeze            — load encoder from --ckpt, train decoders only

Run examples:
  python tests/test_gnn_reconstruction.py --n_steps 3000
  python tests/test_gnn_reconstruction.py \\
      --edge_feat_file $ANNO_ROOT/scannet_mask3d_val_edge_features_k4.pt
  python tests/test_gnn_reconstruction.py --mode freeze --ckpt <path>
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.graph_message_passing import GraphMessagePassing, gather_neighbours
from utils.pc_util import shift_scale_points


# ── Geometry target computation (mirrors GNN internals) ───────────────────────

def compute_geo_targets(scene_locs, neighbor_ids, scene_mask):
    """Compute norm_centers, sizes, and edge_geo — same logic as GNN forward.

    Args:
        scene_locs:   (B, N, 6)  [center_xyz, size_xyz]
        neighbor_ids: (B, N, K)
        scene_mask:   (B, N)

    Returns:
        norm_centers: (B, N, 3)     in [0,1] per scene
        sizes:        (B, N, 3)     normalized by max scene size
        edge_geo:     (B, N, K, 4)  [delta_xyz, dist] in norm_center space
    """
    centers = scene_locs[:, :, :3]
    raw_sizes = scene_locs[:, :, 3:]

    # same normalization as GNN._get_min_max + shift_scale_points
    mins, maxs = GraphMessagePassing._get_min_max(centers, scene_mask)
    norm_centers = shift_scale_points(centers, src_range=[mins, maxs])  # (B,N,3)

    # normalize sizes by max size in scene for scale invariance
    max_sz = raw_sizes.amax(dim=(1, 2), keepdim=True).clamp(min=1e-3)  # (B,1,1)
    sizes = raw_sizes / max_sz                                           # (B,N,3) in [0,1]

    # edge geometry in norm_center space
    neighbor_centers, valid_mask = gather_neighbours(norm_centers, neighbor_ids)  # (B,N,K,3)
    delta_xyz = neighbor_centers - norm_centers.unsqueeze(2)                      # (B,N,K,3)
    dist = delta_xyz.norm(dim=-1, keepdim=True)                                   # (B,N,K,1)
    edge_geo = torch.cat([delta_xyz, dist], dim=-1)                               # (B,N,K,4)

    return norm_centers, sizes, edge_geo


# ── Decoder architectures ─────────────────────────────────────────────────────

class NodeDecoder(nn.Module):
    """Shared trunk + two heads: feature (→1024) and geometry (→6)."""

    def __init__(self, hidden_dim=512):
        super().__init__()
        trunk_dim = hidden_dim * 2
        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim, trunk_dim),
            nn.GELU(),
            nn.LayerNorm(trunk_dim),
        )
        self.head_feat = nn.Linear(trunk_dim, 1024)   # → uni3d_feats
        self.head_geo  = nn.Linear(trunk_dim, 6)      # → [norm_center_xyz (3), sizes (3)]

    def forward(self, node_feats):
        """Args: node_feats (B,N,D). Returns: feat (B,N,1024), geo (B,N,6)."""
        h = self.trunk(node_feats)
        return self.head_feat(h), self.head_geo(h)


class EdgeDecoder(nn.Module):
    """Shared trunk + two heads: feature (→512) and geometry (→4)."""

    def __init__(self, hidden_dim=512):
        super().__init__()
        in_dim   = hidden_dim * 2   # concat [node_i, node_j]
        trunk_dim = hidden_dim * 2
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, trunk_dim),
            nn.GELU(),
            nn.LayerNorm(trunk_dim),
        )
        self.head_feat = nn.Linear(trunk_dim, 512)   # → vlsat_feats
        self.head_geo  = nn.Linear(trunk_dim, 4)     # → [delta_xyz (3), dist (1)]

    def forward(self, node_feats, neighbor_ids):
        """Returns: feat (B,N,K,512), geo (B,N,K,4), valid_mask (B,N,K)."""
        K = neighbor_ids.shape[-1]
        node_j, valid_mask = gather_neighbours(node_feats, neighbor_ids)     # (B,N,K,D)
        node_i = node_feats.unsqueeze(2).expand(-1, -1, K, -1)              # (B,N,K,D)
        h = self.trunk(torch.cat([node_i, node_j], dim=-1))                 # (B,N,K,trunk)
        return self.head_feat(h), self.head_geo(h), valid_mask


# ── Metrics ───────────────────────────────────────────────────────────────────

def feat_metrics(recon, target, mask):
    """Cosine similarity metrics for L2-normalized targets.
    recon/target: (..., D), mask: (...) bool."""
    r, t = recon[mask], target[mask]
    if r.numel() == 0:
        return dict(cos_mean=float('nan'), cos_std=float('nan'), r2=float('nan'))
    cos = F.cosine_similarity(r, t, dim=-1)
    r_n = F.normalize(r, dim=-1)
    mse = F.mse_loss(r_n, t).item()
    var = t.var(dim=0).mean().item()
    return dict(cos_mean=cos.mean().item(), cos_std=cos.std().item(),
                r2=1.0 - mse / (var + 1e-8))


def geo_metrics_node(recon_geo, norm_centers, sizes, mask):
    """Metrics for node geometry reconstruction.
    recon_geo: (B,N,6); norm_centers: (B,N,3); sizes: (B,N,3); mask: (B,N)."""
    r = recon_geo[mask]                   # (M,6)
    tc = norm_centers[mask]               # (M,3)
    ts = sizes[mask]                      # (M,3)
    if r.numel() == 0:
        nan = float('nan')
        return dict(center_mae=nan, center_r2=nan, size_mae=nan, size_r2=nan)

    rc, rs = r[:, :3], r[:, 3:]

    center_mae = (rc - tc).abs().mean().item()
    var_c = tc.var(dim=0).mean().item()
    center_r2 = 1.0 - F.mse_loss(rc, tc).item() / (var_c + 1e-8)

    size_mae = (rs - ts).abs().mean().item()
    var_s = ts.var(dim=0).mean().item()
    size_r2 = 1.0 - F.mse_loss(rs, ts).item() / (var_s + 1e-8)

    return dict(center_mae=center_mae, center_r2=center_r2,
                size_mae=size_mae,    size_r2=size_r2)


def geo_metrics_edge(recon_geo, edge_geo, mask):
    """Metrics for edge geometry reconstruction.
    recon_geo / edge_geo: (B,N,K,4); mask: (B,N,K)."""
    r = recon_geo[mask]     # (M,4)
    t = edge_geo[mask]      # (M,4)
    if r.numel() == 0:
        nan = float('nan')
        return dict(delta_mae=nan, delta_dir_cos=nan, dist_mae=nan, dist_rel_mae=nan, geo_r2=nan)

    r_dxyz, r_dist = r[:, :3], r[:, 3]
    t_dxyz, t_dist = t[:, :3], t[:, 3]

    delta_mae = (r_dxyz - t_dxyz).abs().mean().item()
    # direction cosine of delta_xyz (meaningful when dist > 0)
    nonzero = t_dist > 1e-4
    if nonzero.any():
        dir_cos = F.cosine_similarity(
            r_dxyz[nonzero], t_dxyz[nonzero], dim=-1).mean().item()
    else:
        dir_cos = float('nan')

    dist_mae = (r_dist - t_dist).abs().mean().item()
    dist_rel_mae = ((r_dist - t_dist).abs() / (t_dist + 1e-4)).mean().item()

    var_all = t.var(dim=0).mean().item()
    geo_r2 = 1.0 - F.mse_loss(r, t).item() / (var_all + 1e-8)

    return dict(delta_mae=delta_mae, delta_dir_cos=dir_cos,
                dist_mae=dist_mae, dist_rel_mae=dist_rel_mae, geo_r2=geo_r2)


# ── Data ──────────────────────────────────────────────────────────────────────

def make_synthetic_batch(B=4, N=30, K=4, device='cpu', seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    uni3d_feats  = F.normalize(torch.randn(B, N, 1024, device=device), dim=-1)
    centers      = torch.rand(B, N, 3, device=device) * 10.0
    sizes        = torch.rand(B, N, 3, device=device) * 2.0 + 0.5
    scene_locs   = torch.cat([centers, sizes], dim=-1)
    vlsat_feats  = F.normalize(torch.randn(B, N, K, 512, device=device), dim=-1)
    neighbor_ids = torch.zeros(B, N, K, dtype=torch.long, device=device)
    for b in range(B):
        for n in range(N):
            cands  = [i for i in range(N) if i != n]
            chosen = torch.randperm(len(cands))[:K]
            ids    = torch.tensor([cands[c] for c in chosen], dtype=torch.long)
            nf     = min(K, len(ids))
            neighbor_ids[b, n, :nf] = ids[:nf]
            neighbor_ids[b, n, nf:] = -1
    scene_mask = torch.ones(B, N, dtype=torch.bool, device=device)
    return dict(uni3d_feats=uni3d_feats, scene_locs=scene_locs,
                vlsat_feats=vlsat_feats, neighbor_ids=neighbor_ids, scene_mask=scene_mask)


def load_real_batch(edge_feat_file, scene_feat_root=None, B=4, device='cpu'):
    print(f"  Loading edge features from: {edge_feat_file}")
    try:
        data = torch.load(edge_feat_file, map_location='cpu', weights_only=False)
    except Exception as e:
        print(f"  WARNING: could not load: {e}")
        return None

    if isinstance(data, dict):
        scan_ids = list(data.keys())[:B]
        samples  = [data[s] for s in scan_ids]
    else:
        print(f"  WARNING: unexpected format {type(data)}")
        return None

    vlsat_list, nid_list, n_list = [], [], []
    for s in samples:
        if not isinstance(s, dict):
            print("  WARNING: sample not a dict"); return None
        ef = s.get('edge_feats', s.get('edge_features', s.get('vlsat_feats')))
        ni = s.get('neighbor_ids', s.get('neighbor_indices'))
        if ef is None or ni is None:
            print("  WARNING: missing edge_feats or neighbor_ids"); return None
        vlsat_list.append(ef); nid_list.append(ni); n_list.append(ef.shape[0])

    N = min(n_list)
    K = vlsat_list[0].shape[1]
    vlsat_feats  = torch.stack([v[:N, :K] for v in vlsat_list]).float()
    neighbor_ids = torch.stack([n[:N, :K] for n in nid_list]).long()
    scene_mask   = torch.ones(B, N, dtype=torch.bool)
    uni3d_feats  = F.normalize(torch.randn(B, N, 1024), dim=-1)

    if scene_feat_root:
        print(f"  Loading Uni3D features from: {scene_feat_root}")
        loaded = 0
        for i, sid in enumerate(scan_ids):
            for cand in [os.path.join(scene_feat_root, f"{sid}.pt"),
                         os.path.join(scene_feat_root, f"{sid}_inst_nostuff.pt")]:
                if os.path.exists(cand):
                    feat = torch.load(cand, map_location='cpu', weights_only=False).float()
                    M = min(feat.shape[0], N)
                    uni3d_feats[i, :M] = F.normalize(feat[:M], dim=-1)
                    loaded += 1; break
        print(f"  Uni3D loaded for {loaded}/{B} scans.")

    centers  = torch.rand(B, N, 3) * 10.0
    sizes    = torch.rand(B, N, 3) * 2.0 + 0.5
    scene_locs = torch.cat([centers, sizes], dim=-1)

    batch = dict(uni3d_feats=uni3d_feats.to(device), scene_locs=scene_locs.to(device),
                 vlsat_feats=vlsat_feats.to(device), neighbor_ids=neighbor_ids.to(device),
                 scene_mask=scene_mask.to(device))
    print(f"  Loaded batch: N={N}, K={K}, B={B}")
    return batch


# ── Training + eval ───────────────────────────────────────────────────────────

def run(args):
    torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    print(f"Mode: {args.mode}  |  steps: {args.n_steps}  |  hidden_dim: {args.hidden_dim}")

    # ── encoder ───────────────────────────────────────────────────────────────
    encoder = GraphMessagePassing(
        uni3d_dim=1024, vlsat_dim=512,
        hidden_dim=args.hidden_dim, num_layers=2, aggregation='mean',
    ).to(device)

    if args.mode == 'freeze':
        if not args.ckpt:
            raise ValueError("--mode freeze requires --ckpt")
        print(f"Loading encoder from: {args.ckpt}")
        state = torch.load(args.ckpt, map_location=device, weights_only=False)
        if isinstance(state, dict) and 'model' in state:
            state = state['model']
        state = {k.replace('gnn.', '', 1): v for k, v in state.items()
                 if k.startswith('gnn.') or not any(k.startswith(p)
                    for p in ['graph_proj', 'edge_bias'])}
        encoder.load_state_dict(state, strict=False)
        for p in encoder.parameters():
            p.requires_grad_(False)
        encoder.eval()
        print("Encoder frozen.")
    else:
        print("Encoder trained jointly (scratch mode).")

    # ── decoders ──────────────────────────────────────────────────────────────
    node_dec = NodeDecoder(hidden_dim=args.hidden_dim).to(device)
    edge_dec = EdgeDecoder(hidden_dim=args.hidden_dim).to(device)

    params = list(node_dec.parameters()) + list(edge_dec.parameters())
    if args.mode == 'scratch':
        params += list(encoder.parameters())
    optimizer = torch.optim.Adam(params, lr=1e-3)

    # ── fixed batch ───────────────────────────────────────────────────────────
    if args.edge_feat_file:
        batch = load_real_batch(args.edge_feat_file, args.scene_feat_root, B=4, device=device)
        if batch is None:
            print("  Falling back to synthetic.")
            batch = make_synthetic_batch(B=4, device=device, seed=args.seed)
    else:
        batch = make_synthetic_batch(B=4, device=device, seed=args.seed)

    # pre-compute geometry targets (fixed throughout training)
    with torch.no_grad():
        norm_centers, sizes, edge_geo = compute_geo_targets(
            batch['scene_locs'], batch['neighbor_ids'], batch['scene_mask'])

    # ── training ──────────────────────────────────────────────────────────────
    print()
    print(f"{'Step':>6}  {'total':>9}  "
          f"{'nFeat↓':>8}  {'nGeo↓':>8}  {'eFeat↓':>8}  {'eGeo↓':>8}")
    print("-" * 60)

    for step in range(1, args.n_steps + 1):
        if args.mode == 'scratch':
            encoder.train()
        node_dec.train(); edge_dec.train()

        node_feats = encoder(
            batch['uni3d_feats'], batch['scene_locs'],
            batch['vlsat_feats'], batch['neighbor_ids'], batch['scene_mask'],
        )  # (B,N,hidden_dim)

        # ── node ──────────────────────────────────────────────────────────────
        r_nfeat, r_ngeo = node_dec(node_feats)          # (B,N,1024), (B,N,6)
        nmask = batch['scene_mask']

        loss_nfeat = (1.0 - F.cosine_similarity(
            r_nfeat[nmask], batch['uni3d_feats'][nmask], dim=-1)).mean()

        tgeo_node = torch.cat([norm_centers, sizes], dim=-1)  # (B,N,6)
        loss_ngeo = F.mse_loss(r_ngeo[nmask], tgeo_node[nmask])

        # ── edge ──────────────────────────────────────────────────────────────
        r_efeat, r_egeo, valid_e = edge_dec(node_feats, batch['neighbor_ids'])
        emask = valid_e & batch['scene_mask'].unsqueeze(-1)  # (B,N,K)

        loss_efeat = (1.0 - F.cosine_similarity(
            r_efeat[emask], batch['vlsat_feats'][emask], dim=-1)).mean()

        loss_egeo = F.mse_loss(r_egeo[emask], edge_geo[emask])

        loss = loss_nfeat + loss_ngeo + loss_efeat + loss_egeo

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 200 == 0 or step == 1:
            print(f"{step:>6}  {loss.item():>9.5f}  "
                  f"{loss_nfeat.item():>8.5f}  {loss_ngeo.item():>8.5f}  "
                  f"{loss_efeat.item():>8.5f}  {loss_egeo.item():>8.5f}")

    # ── final evaluation ──────────────────────────────────────────────────────
    encoder.eval(); node_dec.eval(); edge_dec.eval()
    with torch.no_grad():
        node_feats = encoder(
            batch['uni3d_feats'], batch['scene_locs'],
            batch['vlsat_feats'], batch['neighbor_ids'], batch['scene_mask'],
        )
        r_nfeat, r_ngeo = node_dec(node_feats)
        r_efeat, r_egeo, valid_e = edge_dec(node_feats, batch['neighbor_ids'])

    nmask = batch['scene_mask']
    emask = valid_e & batch['scene_mask'].unsqueeze(-1)
    tgeo_node = torch.cat([norm_centers, sizes], dim=-1)

    nf_m  = feat_metrics(r_nfeat, batch['uni3d_feats'], nmask)
    ng_m  = geo_metrics_node(r_ngeo, norm_centers, sizes, nmask)
    ef_m  = feat_metrics(r_efeat, batch['vlsat_feats'], emask)
    eg_m  = geo_metrics_edge(r_egeo, edge_geo, emask)

    print()
    print("=" * 70)
    print("Final evaluation")
    print("=" * 70)

    # ── node table ────────────────────────────────────────────────────────────
    print("\n[NODE]")
    print(f"  Feat (→uni3d 1024d):  cosine = {nf_m['cos_mean']:.4f} ± {nf_m['cos_std']:.4f}"
          f"   R² = {nf_m['r2']:.4f}")
    print(f"  Geo  center (3d):     MAE    = {ng_m['center_mae']:.4f}"
          f"                   R² = {ng_m['center_r2']:.4f}")
    print(f"  Geo  sizes  (3d):     MAE    = {ng_m['size_mae']:.4f}"
          f"                   R² = {ng_m['size_r2']:.4f}")

    # ── edge table ────────────────────────────────────────────────────────────
    print("\n[EDGE]")
    print(f"  Feat (→vlsat 512d):   cosine = {ef_m['cos_mean']:.4f} ± {ef_m['cos_std']:.4f}"
          f"   R² = {ef_m['r2']:.4f}")
    print(f"  Geo  delta_xyz (3d):  MAE    = {eg_m['delta_mae']:.4f}"
          f"   dir-cos = {eg_m['delta_dir_cos']:.4f}")
    print(f"  Geo  distance  (1d):  MAE    = {eg_m['dist_mae']:.4f}"
          f"   rel-MAE = {eg_m['dist_rel_mae']:.4f}"
          f"   R²(all) = {eg_m['geo_r2']:.4f}")

    # ── assertions (scratch + synthetic only) ─────────────────────────────────
    print()
    if args.mode == 'scratch' and not args.edge_feat_file:
        cos_thr = 0.9
        r2_thr  = 0.8
        checks = [
            ("node feat cosine",   nf_m['cos_mean'],    cos_thr, '>='),
            ("node feat R²",       nf_m['r2'],          r2_thr,  '>='),
            ("node center R²",     ng_m['center_r2'],   r2_thr,  '>='),
            ("node size R²",       ng_m['size_r2'],     r2_thr,  '>='),
            ("edge feat cosine",   ef_m['cos_mean'],    cos_thr, '>='),
            ("edge delta dir-cos", eg_m['delta_dir_cos'], cos_thr, '>='),
            ("edge geo R²",        eg_m['geo_r2'],      r2_thr,  '>='),
        ]
        all_pass = True
        for name, val, thr, op in checks:
            ok = val >= thr
            status = "PASS" if ok else "FAIL"
            print(f"  CHECK {name:<22} {val:>7.4f} {op} {thr}  → {status}")
            all_pass = all_pass and ok
        print()
        if all_pass:
            print("All checks PASSED.")
        else:
            print("Some checks FAILED — may need more steps.")
    else:
        print("(no threshold checks in freeze/real-data mode)")

    print()
    print("test_gnn_reconstruction: DONE")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',            choices=['scratch', 'freeze'], default='scratch')
    parser.add_argument('--n_steps',         type=int, default=3000)
    parser.add_argument('--hidden_dim',      type=int, default=512)
    parser.add_argument('--ckpt',            type=str, default=None)
    parser.add_argument('--edge_feat_file',  type=str, default=None)
    parser.add_argument('--scene_feat_root', type=str, default=None)
    parser.add_argument('--seed',            type=int, default=42)
    args = parser.parse_args()
    run(args)
