"""SameRoomProbeHead

Lightweight MLP classifier that decides whether two objects are in the
same room given their LLM hidden-state vectors.

Input feature: standard Siamese concat [h_i, h_j, |h_i-h_j|, h_i*h_j]
             = 4 × llm_dim dimensions.
Output: scalar logit (BCE with logits loss).

Zero-init on the final linear layer for stable training start.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SameRoomProbeHead(nn.Module):

    def __init__(self, llm_dim: int, hidden: int = 256):
        super().__init__()
        in_dim = 4 * llm_dim
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        # Zero-init last layer → logit=0 at init → balanced 50/50 start
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, h_i: torch.Tensor, h_j: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h_i, h_j: (B, llm_dim) float32 hidden states for the two objects.
        Returns:
            logits: (B,) — raw (un-sigmoided) score for same-room.
        """
        feat = torch.cat(
            [h_i, h_j, (h_i - h_j).abs(), h_i * h_j], dim=-1
        )  # (B, 4*llm_dim)
        return self.mlp(feat).squeeze(-1)  # (B,)

    @staticmethod
    def loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(logits, labels)
