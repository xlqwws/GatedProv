"""Confidence-aware cross-view consistency for traffic GatedProv."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class DynamicConsistencyConfig:
    dimension: int
    num_views: int = 3
    hidden_dim: int = 64
    agreement_temperature: float = 0.25
    minimum_reliability: float = 0.10

    def __post_init__(self) -> None:
        if min(self.dimension, self.num_views, self.hidden_dim) <= 0:
            raise ValueError("dynamic consistency dimensions must be positive")
        if self.agreement_temperature <= 0.0:
            raise ValueError("agreement_temperature must be positive")
        if not 0.0 <= self.minimum_reliability < 1.0:
            raise ValueError("minimum_reliability must be in [0, 1)")


@dataclass(frozen=True)
class DynamicConsistencyOutput:
    reliability: Tensor
    reliability_logits: Tensor
    confidence: Tensor
    agreement: Tensor
    consensus_probability: Tensor
    disagreement: Tensor
    consistency_weight: Tensor


class DynamicConsistencyController(nn.Module):
    """Estimate when each view should teach, agree with, or defer to others.

    The quality estimator is learned, while confidence and agreement are
    deterministic and auditable.  A non-zero reliability floor prevents a
    temporarily uncertain view from being permanently starved of gradients.
    """

    def __init__(self, config: DynamicConsistencyConfig) -> None:
        super().__init__()
        self.config = config
        self.quality_estimator = nn.Sequential(
            nn.Linear(config.dimension + 3, config.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, 1),
        )
        self.view_bias = nn.Parameter(torch.zeros(config.num_views))

    def forward(
        self,
        view_embeddings: Tensor,
        view_logits: Tensor,
        view_mask: Tensor,
    ) -> DynamicConsistencyOutput:
        if view_embeddings.ndim != 3:
            raise ValueError("view_embeddings must have shape [E, V, D]")
        if tuple(view_embeddings.shape[1:]) != (
            self.config.num_views,
            self.config.dimension,
        ):
            raise ValueError("view embedding shape does not match config")
        if view_logits.shape != view_embeddings.shape[:2]:
            raise ValueError("view_logits must have shape [E, V]")
        if view_mask.shape != view_logits.shape or view_mask.dtype != torch.bool:
            raise TypeError("view_mask must be boolean with shape [E, V]")

        probability = torch.sigmoid(view_logits)
        float_mask = view_mask.to(dtype=probability.dtype)
        active_count = float_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        initial_consensus = (probability * float_mask).sum(
            dim=1, keepdim=True
        ) / active_count
        confidence = (2.0 * probability - 1.0).abs()
        distance = (probability - initial_consensus).abs()
        agreement = torch.exp(
            -distance / self.config.agreement_temperature
        )
        estimator_input = torch.cat(
            (
                view_embeddings.detach(),
                probability.detach().unsqueeze(-1),
                confidence.detach().unsqueeze(-1),
                agreement.detach().unsqueeze(-1),
            ),
            dim=-1,
        )
        reliability_logits = self.quality_estimator(estimator_input).squeeze(-1)
        reliability_logits = reliability_logits + self.view_bias.view(1, -1)
        learned_quality = torch.sigmoid(reliability_logits)

        # The geometric factors make reliability immediately meaningful before
        # the quality estimator has learned, while retaining a learnable path.
        evidence = learned_quality * (0.5 + 0.5 * confidence) * (
            0.5 + 0.5 * agreement
        )
        floor = self.config.minimum_reliability
        reliability = floor + (1.0 - floor) * evidence
        reliability = reliability * float_mask
        normalized = reliability / reliability.sum(
            dim=1, keepdim=True
        ).clamp_min(torch.finfo(reliability.dtype).eps)
        consensus = (normalized * probability).sum(dim=1)
        disagreement = (
            normalized * (probability - consensus.unsqueeze(-1)).square()
        ).sum(dim=1).sqrt()
        consensus_confidence = (2.0 * consensus - 1.0).abs()
        mean_agreement = (agreement * normalized).sum(dim=1)
        consistency_weight = (
            consensus_confidence * mean_agreement * (1.0 - disagreement.clamp(max=1.0))
        )
        return DynamicConsistencyOutput(
            reliability=reliability,
            reliability_logits=reliability_logits,
            confidence=confidence * float_mask,
            agreement=agreement * float_mask,
            consensus_probability=consensus,
            disagreement=disagreement,
            consistency_weight=consistency_weight,
        )
