"""PortScan-selective rescue/veto mixture for CICIDS hard negatives."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .robust_view_adapter import RobustViewAdapter


class PortScanHardNegativeMoE(nn.Module):
    """Apply two explicit corrections only near the PortScan decision region.

    The frozen robust model remains the default expert.  A rescue expert raises
    low-scoring PortScan examples, while a veto expert suppresses benign hard
    negatives.  Prototype supervision separates benign, PortScan and all other
    attacks in the selector representation.
    """

    def __init__(
        self,
        robust_model: RobustViewAdapter,
        feature_dim: int,
        view_dim: int,
        num_classes: int,
        portscan_class: int = 10,
        hidden_dim: int = 128,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        if not 0 <= portscan_class < num_classes:
            raise ValueError("portscan_class is outside the class vocabulary")
        self.robust_model = robust_model
        self.portscan_class = int(portscan_class)
        self.num_classes = int(num_classes)
        for parameter in self.robust_model.parameters():
            parameter.requires_grad_(False)
        self.raw_encoder = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        view_hidden = hidden_dim // 2
        self.view_encoder = nn.Sequential(
            nn.LayerNorm(view_dim),
            nn.Linear(view_dim, view_hidden),
            nn.GELU(),
        )
        # robust, feature, base, three view logits, multiclass logits, robust
        # output gate, three reliability weights and three disagreement cues.
        scalar_dim = 1 + 1 + 1 + 3 + num_classes + 1 + 3 + 3
        self.scalar_encoder = nn.Sequential(
            nn.LayerNorm(scalar_dim),
            nn.Linear(scalar_dim, view_hidden),
            nn.GELU(),
        )
        fused_dim = hidden_dim + 3 * view_hidden + view_hidden
        self.selector = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.prototype_projection = nn.Linear(hidden_dim, hidden_dim // 2)
        self.prototypes = nn.Parameter(torch.empty(3, hidden_dim // 2))
        nn.init.normal_(self.prototypes, std=0.08)
        self.region_gate = nn.Linear(hidden_dim, 1)
        self.rescue_gate = nn.Linear(hidden_dim, 1)
        self.veto_gate = nn.Linear(hidden_dim, 1)
        self.rescue_magnitude = nn.Linear(hidden_dim, 1)
        self.veto_magnitude = nn.Linear(hidden_dim, 1)
        for gate in (self.region_gate, self.rescue_gate, self.veto_gate):
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -2.5)
        for magnitude in (self.rescue_magnitude, self.veto_magnitude):
            nn.init.zeros_(magnitude.weight)
            nn.init.constant_(magnitude.bias, -3.0)

    def train(self, mode: bool = True):
        super().train(mode)
        self.robust_model.eval()
        return self

    def forward(
        self,
        raw: Tensor,
        base_logit: Tensor,
        view_embedding: Tensor,
        view_logit: Tensor,
    ):
        with torch.no_grad():
            robust, robust_gate, reliability, _, feature_final = self.robust_model(
                raw, base_logit, view_embedding, view_logit
            )
            _, _, multiclass = self.robust_model.feature_expert(raw, base_logit)
        probability = torch.softmax(multiclass, dim=-1)
        portscan_probability = probability[:, self.portscan_class]
        benign_probability = probability[:, 0]
        portscan_margin = portscan_probability - benign_probability
        disagreement = torch.stack(
            (
                (base_logit - feature_final).abs(),
                (view_logit[:, 0] - view_logit[:, 2]).abs(),
                (robust - feature_final).abs(),
            ),
            dim=1,
        )
        scalar = torch.cat(
            (
                robust.unsqueeze(1), feature_final.unsqueeze(1),
                base_logit.unsqueeze(1), view_logit, multiclass,
                robust_gate.unsqueeze(1), reliability, disagreement,
            ),
            dim=1,
        )
        raw_hidden = self.raw_encoder(raw)
        view_hidden = self.view_encoder(view_embedding).flatten(1)
        scalar_hidden = self.scalar_encoder(scalar)
        hidden = self.selector(
            torch.cat((raw_hidden, view_hidden, scalar_hidden), dim=1)
        )
        # PortScan probability supplies a semantic prior, while the learned
        # gate may reject it for benign lookalikes.
        semantic_prior = 5.0 * (portscan_probability - 0.10)
        region = torch.sigmoid(
            self.region_gate(hidden).squeeze(-1) + semantic_prior
        )
        rescue_gate = region * torch.sigmoid(
            self.rescue_gate(hidden).squeeze(-1)
        )
        veto_gate = region * torch.sigmoid(
            self.veto_gate(hidden).squeeze(-1)
        )
        rescue = 5.0 * torch.nn.functional.softplus(
            self.rescue_magnitude(hidden).squeeze(-1)
        )
        veto = 5.0 * torch.nn.functional.softplus(
            self.veto_magnitude(hidden).squeeze(-1)
        )
        correction = rescue_gate * rescue - veto_gate * veto
        final = robust + correction
        embedding = torch.nn.functional.normalize(
            self.prototype_projection(hidden), dim=-1
        )
        prototypes = torch.nn.functional.normalize(self.prototypes, dim=-1)
        prototype_logits = embedding @ prototypes.transpose(0, 1) / 0.15
        return {
            "final": final,
            "robust": robust,
            "correction": correction,
            "region_gate": region,
            "rescue_gate": rescue_gate,
            "veto_gate": veto_gate,
            "prototype_logits": prototype_logits,
            "multiclass_logits": multiclass,
            "portscan_margin": portscan_margin,
        }
