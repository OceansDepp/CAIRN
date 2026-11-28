"""GraphSAGE-style message passing for 3D scene graphs.

Enriches per-object node features by aggregating information from
spatial neighbours and their VL-SAT edge features.

Architecture (per layer):
    message:  m_ij = phi(o_j, e_ij)                      -- MLP on concat of neighbour + edge
    aggregate: m_i = cross_attn(query=o_i, kv=m_ij)      -- query-key attention over K neighbours
    update:   o_i' = o_i + MLP([o_i ; m_i])              -- residual update

Cross-attention aggregation preserves individual edge semantics: each neighbour
gets a weight based on how relevant its (neighbour_feat, edge_feat) message is
to the current node query, rather than treating all neighbours equally.
"""

import torch
import torch.nn as nn
from utils.pc_util import shift_scale_points


def gather_neighbours(node_feats, neighbor_ids):
    """Gather neighbour features using precomputed neighbour indices.

    Args:
        node_feats:   (B, N, D)
        neighbor_ids: (B, N, K)  -- indices into dim 1 of node_feats, -1 = invalid

    Returns:
        (B, N, K, D)  -- gathered features, zeros for invalid neighbours
    """
    B, N, K = neighbor_ids.shape
    D = node_feats.shape[-1]

    # clamp invalid ids to 0 for safe gather, mask later
    valid_mask = neighbor_ids >= 0                              # (B, N, K)
    safe_ids = neighbor_ids.clamp(min=0)                        # (B, N, K)

    flat_ids = safe_ids.reshape(B, N * K)                       # (B, N*K)
    flat_ids = flat_ids.unsqueeze(-1).expand(-1, -1, D)         # (B, N*K, D)
    gathered = torch.gather(node_feats, 1, flat_ids)            # (B, N*K, D)
    gathered = gathered.reshape(B, N, K, D)                     # (B, N, K, D)

    # zero out invalid
    gathered = gathered * valid_mask.unsqueeze(-1).float()
    return gathered, valid_mask


class MPLayer(nn.Module):
    """Single message-passing layer.

    aggregation: 'mean'       — uniform average over valid neighbours
                 'cross_attn' — query-key attention weighted by current node
    """

    def __init__(self, hidden_dim, aggregation='mean'):
        super().__init__()
        assert aggregation in ('mean', 'cross_attn'), \
            f"aggregation must be 'mean' or 'cross_attn', got {aggregation}"
        self.aggregation = aggregation
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        if aggregation == 'cross_attn':
            # query projection for cross-attention over neighbour messages
            self.attn_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.scale = hidden_dim ** -0.5
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, node_h, edge_h, neighbor_ids):
        """
        Args:
            node_h:       (B, N, D)
            edge_h:       (B, N, K, D)   -- precomputed edge embeddings (fixed across layers)
            neighbor_ids: (B, N, K)

        Returns:
            node_h:       (B, N, D)
        """
        # gather neighbour node features (updated from previous layer)
        neighbor_h, valid_mask = gather_neighbours(node_h, neighbor_ids)   # (B, N, K, D)

        # message: phi(o_j, e_ij) → used as both keys and values
        messages = self.message_mlp(torch.cat([neighbor_h, edge_h], dim=-1))  # (B, N, K, D)

        if self.aggregation == 'cross_attn':
            # query = current node, keys/values = messages
            query = self.attn_q(node_h).unsqueeze(2)                           # (B, N, 1, D)
            attn_logits = (query * messages).sum(-1) * self.scale              # (B, N, K)
            attn_logits = attn_logits.masked_fill(~valid_mask, float('-inf'))
            attn_weights = torch.softmax(attn_logits, dim=-1)                  # (B, N, K)
            attn_weights = torch.nan_to_num(attn_weights, nan=0.0)             # guard all-invalid rows
            agg = (attn_weights.unsqueeze(-1) * messages).sum(dim=2)           # (B, N, D)
        else:  # mean
            # mask invalid neighbours, then average over valid ones
            messages = messages * valid_mask.unsqueeze(-1).float()             # (B, N, K, D)
            n_valid = valid_mask.float().sum(dim=-1, keepdim=True).clamp(min=1)  # (B, N, 1)
            agg = messages.sum(dim=2) / n_valid                                # (B, N, D)

        # update with residual: o_i' = o_i + MLP([norm(o_i) ; m_i])
        node_h = node_h + self.update_mlp(torch.cat([self.norm(node_h), agg], dim=-1))
        # L2 normalize after each layer (standard GraphSAGE)
        node_h = nn.functional.normalize(node_h, dim=-1)
        return node_h


class GraphMessagePassing(nn.Module):
    """Multi-layer GraphSAGE-style message passing module.

    Node input:  Uni3D features (1024) + normalized center xyz (3)  →  hidden_dim
    Edge input:  VL-SAT features (512) + relative geometry (4)      →  hidden_dim

    Output:      enriched node features (hidden_dim)
    """

    def __init__(self, uni3d_dim=1024, vlsat_dim=512, hidden_dim=256, num_layers=2, aggregation='mean'):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # input projections: concat raw features → hidden_dim
        self.node_input_proj = nn.Sequential(
            nn.Linear(uni3d_dim + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_input_proj = nn.Sequential(
            nn.Linear(vlsat_dim + 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # message passing layers (separate params per layer)
        self.layers = nn.ModuleList([MPLayer(hidden_dim, aggregation) for _ in range(num_layers)])

    def _compute_edge_geometry(self, centers, neighbor_ids):
        """Compute relative geometric features for edges.

        Args:
            centers:      (B, N, 3)  -- normalized center coordinates
            neighbor_ids: (B, N, K)

        Returns:
            edge_geo:     (B, N, K, 4)  -- [delta_xyz (3), distance (1)]
        """
        neighbor_centers, _ = gather_neighbours(centers, neighbor_ids)     # (B, N, K, 3)
        delta_xyz = neighbor_centers - centers.unsqueeze(2)                # (B, N, K, 3)
        distance = delta_xyz.norm(dim=-1, keepdim=True)                    # (B, N, K, 1)
        return torch.cat([delta_xyz, distance], dim=-1)                    # (B, N, K, 4)

    def forward(self, uni3d_feats, scene_locs, vlsat_feats, neighbor_ids, scene_mask):
        """
        Args:
            uni3d_feats:  (B, N, 1024)  -- L2-normalized Uni3D features (first N slots)
            scene_locs:   (B, N, 6)     -- [center_xyz, size_xyz]
            vlsat_feats:  (B, N, K, 512)
            neighbor_ids: (B, N, K)
            scene_mask:   (B, N)        -- True for valid instances

        Returns:
            node_feats:   (B, N, hidden_dim)
        """
        centers = scene_locs[:, :, :3]  # (B, N, 3)

        # normalize centers to [0, 1] using scene bounding box
        mins, maxs = self._get_min_max(centers, scene_mask)
        norm_centers = shift_scale_points(centers, src_range=[mins, maxs])  # (B, N, 3)

        # node input: [uni3d ; normalized_center]
        node_h = self.node_input_proj(
            torch.cat([uni3d_feats, norm_centers], dim=-1)
        )  # (B, N, hidden)

        # edge input: [vlsat ; relative_geometry]
        edge_geo = self._compute_edge_geometry(norm_centers, neighbor_ids)  # (B, N, K, 4)
        edge_h = self.edge_input_proj(
            torch.cat([vlsat_feats, edge_geo], dim=-1)
        )  # (B, N, K, hidden)

        # message passing
        for layer in self.layers:
            node_h = layer(node_h, edge_h, neighbor_ids)

        # Zero out padded positions so spurious MLP-bias features don't leak
        node_h = node_h * scene_mask.unsqueeze(-1)

        return node_h  # (B, N, hidden_dim)

    @staticmethod
    def _get_min_max(xyz, mask):
        """Compute per-batch min/max from valid points only."""
        mask_expanded = mask.unsqueeze(-1).expand_as(xyz)        # (B, N, 3)
        masked_min = torch.where(mask_expanded, xyz, torch.full_like(xyz, float("inf")))
        masked_max = torch.where(mask_expanded, xyz, torch.full_like(xyz, float("-inf")))
        mins = masked_min.min(dim=1)[0]  # (B, 3)
        maxs = masked_max.max(dim=1)[0]  # (B, 3)
        return mins, maxs
