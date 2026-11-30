"""Quantile-token attribute expert for threshold-dominated traffic features."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class QuantileTokenExpert(nn.Module):
    """Embed per-feature quantile bins and residually refine GatedProv logits.

    Bin boundaries are estimated from fit features only and stored as a model
    buffer.  The trainable embedding/MLP remains fully neural; labels are not
    used to construct the quantile boundaries.
    """

    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        bins: int,
        embedding_dim: int,
        hidden: int,
        dropout: float,
        boundaries: Tensor,
    ) -> None:
        super().__init__()
        if boundaries.shape != (feature_dim, bins - 1):
            raise ValueError("boundaries must have shape [feature_dim, bins - 1]")
        self.feature_dim = feature_dim
        self.bins = bins
        self.register_buffer("boundaries", boundaries.float())
        self.embedding = nn.Embedding(feature_dim * bins, embedding_dim)
        self.feature_offset = nn.Parameter(torch.empty(feature_dim, embedding_dim))
        nn.init.normal_(self.embedding.weight, std=0.04)
        nn.init.normal_(self.feature_offset, std=0.03)
        input_dim = feature_dim * embedding_dim + feature_dim
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.LayerNorm(hidden // 2),
            nn.Dropout(dropout),
        )
        self.binary_head = nn.Linear(hidden // 2, 1)
        self.multiclass_head = nn.Linear(hidden // 2, num_classes)
        self.residual = nn.Sequential(
            nn.Linear(3, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.residual_scale_logit = nn.Parameter(torch.tensor(-0.4))
        self.base_scale_log = nn.Parameter(torch.tensor(0.0))

    def forward(self, raw: Tensor, base_logit: Tensor):
        indices = (raw.unsqueeze(-1) > self.boundaries.unsqueeze(0)).sum(dim=-1)
        feature_index = torch.arange(
            self.feature_dim, device=raw.device
        ).view(1, -1)
        token_id = feature_index * self.bins + indices
        token = self.embedding(token_id) + self.feature_offset.unsqueeze(0)
        hidden = self.backbone(torch.cat((token.flatten(1), raw), dim=1))
        binary = self.binary_head(hidden).squeeze(-1)
        multiclass = self.multiclass_head(hidden)
        attack_energy = (
            torch.logsumexp(multiclass[:, 1:], dim=-1) - multiclass[:, 0]
        )
        residual = self.residual(
            torch.stack((base_logit, binary, attack_energy), dim=1)
        ).squeeze(-1)
        final = (
            torch.exp(self.base_scale_log).clamp(0.25, 4.0) * base_logit
            + torch.sigmoid(self.residual_scale_logit) * residual
        )
        return final, binary, multiclass


def quantile_boundaries(raw: Tensor, bins: int) -> Tensor:
    """Return fit-only, label-free per-feature quantile boundaries."""

    if bins < 2:
        raise ValueError("bins must be at least two")
    quantiles = torch.linspace(0.0, 1.0, bins + 1, device=raw.device)[1:-1]
    return torch.quantile(raw.float(), quantiles, dim=0).transpose(0, 1).contiguous()
