"""Session-evidence GatedProv for compact metadata-rich traffic captures.

The model keeps the three-view contract while addressing a limitation of plain
MLPs on small tabular captures: rare but highly diagnostic threshold regions
are easily washed out by global normalization.  Each view therefore receives
fit-only Empirical-Bayes quantile evidence tokens, followed by the original
pre-softmax I/M/O fusion and adaptive feedforward block.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import torch
from torch import Tensor, nn

from .gated_fusion import FusionOutput, GatedFusion, GatedFusionConfig


def fit_quantile_evidence(
    features: Tensor,
    target: Tensor,
    bins: int = 24,
    smoothing: float = 1.0,
) -> Tuple[Tensor, Tensor]:
    """Fit label-free boundaries and supervised likelihood-ratio evidence.

    Only the fit partition may be passed here. Boundaries depend on feature
    marginals; labels are used solely for Laplace-smoothed bin likelihoods.
    """

    if features.ndim != 2 or target.ndim != 1 or len(features) != len(target):
        raise ValueError("features/target shapes are inconsistent")
    if bins < 2 or smoothing <= 0.0:
        raise ValueError("invalid evidence hyperparameters")
    quantiles = torch.linspace(0.0, 1.0, bins + 1, device=features.device)[1:-1]
    boundaries = torch.quantile(features.float(), quantiles, dim=0).transpose(0, 1)
    index = (features.unsqueeze(-1) > boundaries.unsqueeze(0)).sum(dim=-1)
    positive = target > 0.5
    negative = ~positive
    positive_total = float(positive.sum().item())
    negative_total = float(negative.sum().item())
    evidence = features.new_empty((features.shape[1], bins), dtype=torch.float32)
    for feature_index in range(features.shape[1]):
        bucket = index[:, feature_index]
        positive_count = torch.bincount(bucket[positive], minlength=bins).float()
        negative_count = torch.bincount(bucket[negative], minlength=bins).float()
        positive_probability = (positive_count + smoothing) / (
            positive_total + smoothing * bins
        )
        negative_probability = (negative_count + smoothing) / (
            negative_total + smoothing * bins
        )
        evidence[feature_index] = torch.log(positive_probability) - torch.log(
            negative_probability
        )
    return boundaries.float().contiguous(), evidence.float().contiguous()


class EvidenceViewEncoder(nn.Module):
    """Encode one view with quantile identities and fit-only log evidence."""

    def __init__(
        self,
        feature_dim: int,
        bins: int,
        boundaries: Tensor,
        evidence: Tensor,
        output_dim: int,
        token_dim: int = 16,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        if boundaries.shape != (feature_dim, bins - 1):
            raise ValueError("boundary shape mismatch")
        if evidence.shape != (feature_dim, bins):
            raise ValueError("evidence shape mismatch")
        self.feature_dim = int(feature_dim)
        self.bins = int(bins)
        self.register_buffer("boundaries", boundaries.float())
        self.register_buffer("evidence", evidence.float())
        self.bin_embedding = nn.Embedding(feature_dim * bins, token_dim)
        self.feature_embedding = nn.Parameter(torch.empty(feature_dim, token_dim))
        self.evidence_projection = nn.Linear(1, token_dim, bias=False)
        self.token_score = nn.Sequential(
            nn.Linear(token_dim, token_dim), nn.Tanh(), nn.Linear(token_dim, 1, bias=False)
        )
        nn.init.normal_(self.bin_embedding.weight, std=0.04)
        nn.init.normal_(self.feature_embedding, std=0.03)
        hidden = max(64, min(256, 2 * feature_dim))
        self.raw_path = nn.Sequential(
            nn.Linear(2 * feature_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, output_dim),
        )
        self.token_path = nn.Sequential(
            nn.Linear(token_dim, output_dim), nn.GELU(), nn.LayerNorm(output_dim)
        )
        self.output_norm = nn.LayerNorm(output_dim)
        self.view_head = nn.Sequential(
            nn.Linear(output_dim + 3, max(32, output_dim // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(32, output_dim // 2), 1),
        )

    def lookup(self, features: Tensor) -> Tuple[Tensor, Tensor]:
        indices = (features.unsqueeze(-1) > self.boundaries.unsqueeze(0)).sum(dim=-1)
        feature_index = torch.arange(self.feature_dim, device=features.device).view(1, -1)
        evidence = self.evidence[feature_index, indices]
        token_id = feature_index * self.bins + indices
        token = self.bin_embedding(token_id) + self.feature_embedding.unsqueeze(0)
        token = token + self.evidence_projection(evidence.unsqueeze(-1))
        return token, evidence

    def forward(self, features: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        token, evidence = self.lookup(features)
        # Evidence magnitude is a confidence prior, not a label-dependent test
        # operation: the lookup table was frozen from fit samples only.
        token_score = self.token_score(token).squeeze(-1) + 0.2 * evidence.abs()
        token_weight = torch.softmax(token_score, dim=-1)
        pooled = (token * token_weight.unsqueeze(-1)).sum(dim=1)
        raw_hidden = self.raw_path(torch.cat((features, evidence), dim=-1))
        output = self.output_norm(raw_hidden + self.token_path(pooled))
        evidence_summary = torch.stack(
            (
                evidence.mean(dim=1),
                evidence.max(dim=1).values,
                evidence.min(dim=1).values,
            ),
            dim=1,
        )
        view_logit = self.view_head(torch.cat((output, evidence_summary), dim=1)).squeeze(-1)
        reliability = torch.sigmoid(evidence.abs().mean(dim=1))
        return output, view_logit, reliability, token_weight


@dataclass(frozen=True)
class SessionEvidenceOutput:
    logits: Tensor
    probability: Tensor
    fused: Tensor
    view_embeddings: Tensor
    view_logits: Tensor
    view_reliability: Tensor
    token_weights: Tuple[Tensor, Tensor, Tensor]
    fusion: FusionOutput

    @property
    def attention(self) -> Tensor:
        return self.fusion.attention

    @property
    def input_gate(self) -> Tensor:
        return self.fusion.input_gate

    @property
    def memory_gate(self) -> Tensor:
        return self.fusion.memory_gate

    @property
    def output_gate(self) -> Tensor:
        return self.fusion.output_gate


class SessionEvidenceGatedProv(nn.Module):
    """Three-view session-aware detector with explainable dynamic fusion."""

    def __init__(
        self,
        feature_dims: Sequence[int],
        boundaries: Sequence[Tensor],
        evidence: Sequence[Tensor],
        bins: int = 24,
        dimension: int = 96,
        heads: int = 4,
        dropout: float = 0.08,
        robust_decision: bool = False,
    ) -> None:
        super().__init__()
        if len(feature_dims) != 3 or len(boundaries) != 3 or len(evidence) != 3:
            raise ValueError("attribute/structure/temporal views are required")
        self.encoders = nn.ModuleList(
            [
                EvidenceViewEncoder(
                    int(feature_dims[index]), bins, boundaries[index], evidence[index],
                    dimension, token_dim=16, dropout=dropout,
                )
                for index in range(3)
            ]
        )
        self.fusion = GatedFusion(
            GatedFusionConfig(
                dimension=dimension,
                num_views=3,
                num_heads=heads,
                dropout=dropout,
                fusion_type="dynamic_gatedprov",
                gate_hidden_dim=24,
                adaptive_feedforward=True,
                feedforward_multiplier=3,
                readout_type="learned_attention",
                reliability_score_strength=0.8,
                reliability_readout_strength=0.8,
            )
        )
        self.fused_head = nn.Sequential(
            nn.Linear(dimension, dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dimension, 1),
        )
        self.robust_decision = bool(robust_decision)
        self.decision = nn.Linear(6 if self.robust_decision else 4, 1)
        with torch.no_grad():
            self.decision.weight.fill_(0.25)
            self.decision.bias.zero_()

    def forward(self, views: Sequence[Tensor]) -> SessionEvidenceOutput:
        if len(views) != 3:
            raise ValueError("three view tensors are required")
        encoded = [encoder(view) for encoder, view in zip(self.encoders, views)]
        embeddings = torch.stack([item[0] for item in encoded], dim=1)
        view_logits = torch.stack([item[1] for item in encoded], dim=1)
        reliability = torch.stack([item[2] for item in encoded], dim=1)
        fusion = self.fusion(embeddings, view_reliability=reliability)
        fused_logit = self.fused_head(fusion.fused).squeeze(-1)
        decision_features = [fused_logit.unsqueeze(1), view_logits]
        if self.robust_decision:
            reliability_weight = reliability / reliability.sum(dim=1, keepdim=True).clamp_min(1.0e-6)
            reliability_vote = (reliability_weight * view_logits).sum(dim=1, keepdim=True)
            strongest_vote = view_logits.max(dim=1, keepdim=True).values
            decision_features.extend((reliability_vote, strongest_vote))
        logits = self.decision(torch.cat(decision_features, dim=1)).squeeze(-1)
        return SessionEvidenceOutput(
            logits=logits,
            probability=torch.sigmoid(logits),
            fused=fusion.fused,
            view_embeddings=embeddings,
            view_logits=view_logits,
            view_reliability=reliability,
            token_weights=(encoded[0][3], encoded[1][3], encoded[2][3]),
            fusion=fusion,
        )
