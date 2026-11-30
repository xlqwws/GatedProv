"""Reliability-gated residual adapter for feature-mimicry robustness."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .quantile_token_expert import QuantileTokenExpert


class RobustViewAdapter(nn.Module):
    """Fuse a frozen feature expert with the three GatedProv view states.

    The reliability scorer observes disagreement between each view logit and
    the feature-expert decision.  A gated residual can therefore defer to the
    structural/temporal states when mutable flow features become unreliable,
    while starting as an identity mapping of the clean feature expert.
    """

    def __init__(
        self,
        feature_expert: QuantileTokenExpert,
        view_dimension: int,
        hidden_dimension: int = 192,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.feature_expert = feature_expert
        for parameter in self.feature_expert.parameters():
            parameter.requires_grad_(False)
        self.view_projection = nn.Sequential(
            nn.LayerNorm(view_dimension),
            nn.Linear(view_dimension, hidden_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.reliability = nn.Sequential(
            nn.Linear(hidden_dimension + 3, hidden_dimension // 2),
            nn.GELU(),
            nn.Linear(hidden_dimension // 2, 1),
        )
        signal_dimension = (
            3 * hidden_dimension  # all projected view tokens
            + hidden_dimension  # reliability-weighted pooled token
            + 4  # base, feature final, feature binary, attack energy
            + 3  # individual view logits
            + 3  # absolute view/feature disagreement
        )
        self.residual = nn.Sequential(
            nn.LayerNorm(signal_dimension),
            nn.Linear(signal_dimension, 2 * hidden_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dimension, hidden_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dimension, 1),
        )
        self.output_gate = nn.Sequential(
            nn.Linear(signal_dimension, hidden_dimension // 2),
            nn.GELU(),
            nn.Linear(hidden_dimension // 2, 1),
        )
        self.view_auxiliary = nn.ModuleList(
            [nn.Linear(hidden_dimension, 1) for _ in range(3)]
        )
        # Preserve the frozen clean expert exactly at initialization.
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        nn.init.zeros_(self.output_gate[-1].weight)
        nn.init.constant_(self.output_gate[-1].bias, -1.0)

    def train(self, mode: bool = True):
        super().train(mode)
        # The selected feature checkpoint is a fixed teacher, including its
        # dropout layers; deterministic teacher outputs simplify distillation.
        self.feature_expert.eval()
        return self

    def forward(
        self,
        raw: Tensor,
        base_logit: Tensor,
        view_embedding: Tensor,
        view_logit: Tensor,
    ):
        if view_embedding.ndim != 3 or int(view_embedding.shape[1]) != 3:
            raise ValueError("view_embedding must have shape [E, 3, D]")
        if view_logit.shape != view_embedding.shape[:2]:
            raise ValueError("view_logit must have shape [E, 3]")
        with torch.no_grad():
            feature_final, feature_binary, feature_multiclass = (
                self.feature_expert(raw, base_logit)
            )
        attack_energy = (
            torch.logsumexp(feature_multiclass[:, 1:], dim=-1)
            - feature_multiclass[:, 0]
        )
        token = self.view_projection(view_embedding)
        disagreement = (view_logit - feature_final.unsqueeze(1)).abs()
        reliability_input = torch.cat(
            (
                token,
                view_logit.unsqueeze(-1),
                disagreement.unsqueeze(-1),
                torch.tanh(feature_final).view(-1, 1, 1).expand(-1, 3, 1),
            ),
            dim=-1,
        )
        reliability = torch.softmax(
            self.reliability(reliability_input).squeeze(-1), dim=1
        )
        pooled = (token * reliability.unsqueeze(-1)).sum(dim=1)
        signals = torch.cat(
            (
                token.flatten(1),
                pooled,
                base_logit.unsqueeze(1),
                feature_final.unsqueeze(1),
                feature_binary.unsqueeze(1),
                attack_energy.unsqueeze(1),
                view_logit,
                disagreement,
            ),
            dim=1,
        )
        correction = self.residual(signals).squeeze(-1)
        gate = torch.sigmoid(self.output_gate(signals).squeeze(-1))
        final = feature_final + gate * correction
        auxiliary = torch.stack(
            [head(token[:, index]).squeeze(-1) for index, head in enumerate(self.view_auxiliary)],
            dim=1,
        )
        return final, gate, reliability, auxiliary, feature_final
