"""Static edge-level GatedProv for the six paper9 traffic datasets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from data.traffic_graph_adapter import TrafficWindow

from .advanced_structural_encoder import (
    DRRGMAE,
    DRRGMAEConfig,
    DRRGMAEOutput,
    drr_gmae_reconstruction_loss,
)
from .dual_timescale_tgn import (
    DHTTGN,
    DHTTGNConfig,
    DHTTGNOutput,
    DHTTGNState,
    dht_edge_type_loss,
)
from .dynamic_consistency import (
    DynamicConsistencyConfig,
    DynamicConsistencyController,
    DynamicConsistencyOutput,
)
from .gated_fusion import FusionOutput, GatedFusion, GatedFusionConfig


@dataclass(frozen=True)
class FlowAttributeConfig:
    feature_dim: int
    output_dim: int = 128
    token_dim: int = 16
    hidden_dim: int = 256
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if min(self.feature_dim, self.output_dim, self.token_dim, self.hidden_dim) <= 0:
            raise ValueError("attribute dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class FlowAttributeOutput:
    embedding: Tensor
    reconstruction: Tensor
    feature_attention: Tensor


class FlowAttributeEncoder(nn.Module):
    """Feature-token encoder with a residual full-vector path."""

    def __init__(self, config: FlowAttributeConfig) -> None:
        super().__init__()
        self.config = config
        self.normalization = nn.LayerNorm(config.feature_dim)
        self.feature_weight = nn.Parameter(
            torch.empty(config.feature_dim, config.token_dim)
        )
        self.feature_bias = nn.Parameter(
            torch.empty(config.feature_dim, config.token_dim)
        )
        self.mask_token = nn.Parameter(
            torch.empty(config.feature_dim, config.token_dim)
        )
        self.feature_score = nn.Sequential(
            nn.Linear(config.token_dim, config.token_dim),
            nn.GELU(),
            nn.Linear(config.token_dim, 1),
        )
        self.token_projection = nn.Sequential(
            nn.Linear(config.token_dim, config.output_dim),
            nn.GELU(),
        )
        self.vector_projection = nn.Sequential(
            nn.Linear(2 * config.feature_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.output_dim),
        )
        self.mix_gate = nn.Linear(2 * config.output_dim, config.output_dim)
        self.output_normalization = nn.LayerNorm(config.output_dim)
        self.decoder = nn.Sequential(
            nn.Linear(config.output_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.feature_dim),
        )
        nn.init.normal_(self.feature_weight, std=0.02)
        nn.init.normal_(self.feature_bias, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(
        self, features: Tensor, masked_feature_mask: Optional[Tensor] = None
    ) -> FlowAttributeOutput:
        if features.ndim != 2 or int(features.shape[1]) != self.config.feature_dim:
            raise ValueError("features must have shape [E, feature_dim]")
        if masked_feature_mask is None:
            masked_feature_mask = torch.zeros_like(features, dtype=torch.bool)
        if masked_feature_mask.dtype != torch.bool or masked_feature_mask.shape != features.shape:
            raise TypeError("masked_feature_mask must be boolean with shape [E, F]")
        normalized = self.normalization(features)
        corrupted = normalized.masked_fill(masked_feature_mask, 0.0)
        raw = features.clamp(min=-10.0, max=10.0) / 5.0
        corrupted_raw = raw.masked_fill(masked_feature_mask, 0.0)
        tokens = (
            corrupted.unsqueeze(-1) * self.feature_weight.unsqueeze(0)
            + self.feature_bias.unsqueeze(0)
        )
        if masked_feature_mask.any().item():
            tokens = torch.where(
                masked_feature_mask.unsqueeze(-1),
                self.mask_token.unsqueeze(0),
                tokens,
            )
        attention = torch.softmax(self.feature_score(tokens).squeeze(-1), dim=1)
        pooled = (tokens * attention.unsqueeze(-1)).sum(dim=1)
        token_path = self.token_projection(pooled)
        vector_path = self.vector_projection(
            torch.cat((corrupted, corrupted_raw), dim=-1)
        )
        gate = torch.sigmoid(
            self.mix_gate(torch.cat((token_path, vector_path), dim=-1))
        )
        embedding = self.output_normalization(
            gate * token_path + (1.0 - gate) * vector_path
        )
        return FlowAttributeOutput(
            embedding=embedding,
            reconstruction=self.decoder(embedding),
            feature_attention=attention,
        )


class RawFeatureExpert(nn.Module):
    """Soft-binned residual expert with additive and low-rank interactions."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        bins: int = 9,
        dropout: float = 0.1,
        use_additive_interactions: bool = False,
    ) -> None:
        super().__init__()
        if min(feature_dim, hidden_dim, bins) <= 0:
            raise ValueError("raw expert dimensions must be positive")
        self.feature_dim = feature_dim
        self.bin_count = bins
        self.register_buffer(
            "thresholds", torch.linspace(-4.0, 4.0, bins), persistent=True
        )
        input_dim = feature_dim * (bins + 1)
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.residual_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, 2 * hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(2 * hidden_dim, hidden_dim),
                )
                for _ in range(2)
            ]
        )
        self.block_normalizations = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(2)]
        )
        self.output = nn.Linear(hidden_dim, 1)
        # The additive path is a neural GAM over soft bins.  The low-rank path
        # captures pairwise feature conjunctions without materializing all
        # O(F^2) pairs, which is important for CICIDS-style tabular flows.
        self.additive_output = (
            nn.Linear(input_dim, 1, bias=False)
            if use_additive_interactions else None
        )
        if use_additive_interactions:
            interaction_rank = max(4, min(16, hidden_dim // 16))
            self.interaction_weight = nn.Parameter(
                torch.empty(feature_dim, bins + 1, interaction_rank)
            )
            nn.init.xavier_uniform_(self.interaction_weight)
            self.interaction_output = nn.Linear(interaction_rank, 1, bias=False)
        else:
            self.register_parameter("interaction_weight", None)
            self.interaction_output = None

    def _expand(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or int(features.shape[1]) != self.feature_dim:
            raise ValueError("raw expert feature shape mismatch")
        soft_bins = torch.sigmoid(
            2.0 * (features.unsqueeze(-1) - self.thresholds.view(1, 1, -1))
        )
        return torch.cat((features.unsqueeze(-1), soft_bins), dim=-1)

    @staticmethod
    def _flatten(expanded: Tensor) -> Tensor:
        # Preserve the original checkpoint layout: all continuous values first,
        # followed by all per-feature soft-bin activations.
        return torch.cat(
            (expanded[:, :, 0], expanded[:, :, 1:].flatten(start_dim=1)), dim=1
        )

    def encode(self, features: Tensor) -> Tensor:
        expanded = self._expand(features)
        hidden = self.input_projection(self._flatten(expanded))
        for block, normalization in zip(
            self.residual_blocks, self.block_normalizations
        ):
            hidden = normalization(hidden + block(hidden))
        return hidden

    def binary_logits(
        self, features: Tensor, embedding: Optional[Tensor] = None
    ) -> Tensor:
        expanded = self._expand(features)
        if embedding is None:
            embedding = self.encode(features)
        if (
            self.additive_output is None
            or self.interaction_weight is None
            or self.interaction_output is None
        ):
            return self.output(embedding).squeeze(-1)
        additive = self.additive_output(self._flatten(expanded))
        interaction = torch.einsum(
            "bfi,fir->bfr", expanded, self.interaction_weight
        )
        summed = interaction.sum(dim=1)
        pairwise = 0.5 * (
            summed.square() - interaction.square().sum(dim=1)
        ) / math.sqrt(float(self.feature_dim))
        return (
            self.output(embedding)
            + additive
            + self.interaction_output(pairwise)
        ).squeeze(-1)

    def forward(self, features: Tensor) -> Tensor:
        return self.binary_logits(features).unsqueeze(-1)


class EmpiricalBayesRawFeatureExpert(nn.Module):
    """Fit-only quantile evidence expert with a trainable neural residual.

    The boundaries and log-likelihood ratios are estimated by the experiment
    runner from the fit partition only.  At inference time this module performs
    a frozen table lookup and combines the evidence with learned bin tokens and
    the continuous feature vector.  It therefore adds no validation/test label
    dependency while retaining a fully PyTorch decision path.
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        bins: int,
        boundaries: Tensor,
        evidence: Tensor,
        dropout: float = 0.1,
        token_dim: int = 8,
    ) -> None:
        super().__init__()
        if boundaries.shape != (feature_dim, bins - 1):
            raise ValueError("empirical-Bayes boundary shape mismatch")
        if evidence.shape != (feature_dim, bins):
            raise ValueError("empirical-Bayes evidence shape mismatch")
        if token_dim <= 0:
            raise ValueError("token_dim must be positive")
        self.feature_dim = int(feature_dim)
        self.bin_count = int(bins)
        self.register_buffer("boundaries", boundaries.float().contiguous())
        self.register_buffer("evidence", evidence.float().contiguous())
        self.bin_embedding = nn.Embedding(feature_dim * bins, token_dim)
        self.feature_embedding = nn.Parameter(torch.empty(feature_dim, token_dim))
        self.evidence_projection = nn.Linear(1, token_dim, bias=False)
        self.token_score = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.Tanh(),
            nn.Linear(token_dim, 1, bias=False),
        )
        nn.init.normal_(self.bin_embedding.weight, std=0.04)
        nn.init.normal_(self.feature_embedding, std=0.03)
        self.raw_projection = nn.Sequential(
            nn.Linear(2 * feature_dim + 4, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        self.token_projection = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.residual_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, 2 * hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(2 * hidden_dim, hidden_dim),
                )
                for _ in range(2)
            ]
        )
        self.block_normalizations = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(2)]
        )
        self.output = nn.Linear(hidden_dim + 4, 1)
        # A calibrated naive-Bayes route gives the frozen fit evidence a direct
        # path while allowing training to attenuate correlated features.
        self.evidence_scale = nn.Parameter(torch.tensor(0.0))

    def _lookup(self, features: Tensor) -> Tuple[Tensor, Tensor]:
        if features.ndim != 2 or int(features.shape[1]) != self.feature_dim:
            raise ValueError("empirical-Bayes expert feature shape mismatch")
        indices = (features.unsqueeze(-1) > self.boundaries.unsqueeze(0)).sum(dim=-1)
        feature_index = torch.arange(self.feature_dim, device=features.device).view(1, -1)
        values = self.evidence[feature_index, indices]
        token_ids = feature_index * self.bin_count + indices
        tokens = self.bin_embedding(token_ids) + self.feature_embedding.unsqueeze(0)
        tokens = tokens + self.evidence_projection(values.unsqueeze(-1))
        return tokens, values

    @staticmethod
    def _summary(values: Tensor) -> Tensor:
        return torch.stack(
            (
                values.mean(dim=1),
                values.std(dim=1, unbiased=False),
                values.max(dim=1).values,
                values.min(dim=1).values,
            ),
            dim=1,
        )

    def encode(self, features: Tensor) -> Tensor:
        tokens, values = self._lookup(features)
        scores = self.token_score(tokens).squeeze(-1) + 0.2 * values.abs()
        weights = torch.softmax(scores, dim=1)
        pooled = (tokens * weights.unsqueeze(-1)).sum(dim=1)
        summary = self._summary(values)
        hidden = self.raw_projection(torch.cat((features, values, summary), dim=1))
        hidden = hidden + self.token_projection(pooled)
        for block, normalization in zip(self.residual_blocks, self.block_normalizations):
            hidden = normalization(hidden + block(hidden))
        return hidden

    def binary_logits(
        self, features: Tensor, embedding: Optional[Tensor] = None
    ) -> Tensor:
        _, values = self._lookup(features)
        summary = self._summary(values)
        if embedding is None:
            embedding = self.encode(features)
        neural = self.output(torch.cat((embedding, summary), dim=1)).squeeze(-1)
        evidence_vote = values.sum(dim=1) / math.sqrt(float(self.feature_dim))
        return neural + torch.sigmoid(self.evidence_scale) * evidence_vote

    def forward(self, features: Tensor) -> Tensor:
        return self.binary_logits(features).unsqueeze(-1)


@dataclass(frozen=True)
class TrafficGatedProvConfig:
    attribute: FlowAttributeConfig
    structural: DRRGMAEConfig
    causal: DHTTGNConfig
    fusion: GatedFusionConfig
    classifier_hidden_dim: int = 128
    classifier_dropout: float = 0.1
    use_attribute: bool = True
    use_structure: bool = True
    use_causal: bool = True
    view_auxiliary_heads: bool = True
    dynamic_consistency: Optional[DynamicConsistencyConfig] = None
    dynamic_decision_mixture: bool = False
    raw_expert_hidden_dim: int = 0
    raw_expert_bins: int = 9
    raw_expert_num_classes: int = 0
    raw_multiclass_decision: bool = False
    raw_expert_additive_interactions: bool = False
    raw_expert_type: str = "soft_bin"
    raw_expert_boundaries: Optional[Tensor] = None
    raw_expert_evidence: Optional[Tensor] = None
    raw_expert_token_dim: int = 8
    raw_expert_inject_attribute: bool = False
    raw_expert_logit_residual: bool = True

    def __post_init__(self) -> None:
        if not any((self.use_attribute, self.use_structure, self.use_causal)):
            raise ValueError("at least one view must be enabled")
        if self.fusion.num_views != 3:
            raise ValueError("traffic GatedProv uses exactly three view positions")
        dimensions = (
            self.attribute.output_dim,
            self.structural.output_dim,
            self.causal.output_dim,
        )
        if any(value != self.fusion.dimension for value in dimensions):
            raise ValueError("all view dimensions must match fusion.dimension")
        if self.attribute.feature_dim != self.causal.edge_feature_dim:
            raise ValueError("attribute and temporal feature dimensions differ")
        if self.structural.num_event_types != self.causal.num_event_types:
            raise ValueError("structural and temporal event vocabularies differ")
        if self.structural.num_node_types != self.causal.num_node_types:
            raise ValueError("structural and temporal node vocabularies differ")
        if self.classifier_hidden_dim <= 0:
            raise ValueError("classifier_hidden_dim must be positive")
        if not 0.0 <= self.classifier_dropout < 1.0:
            raise ValueError("classifier_dropout must be in [0, 1)")
        if self.dynamic_consistency is not None:
            if not self.view_auxiliary_heads:
                raise ValueError("dynamic consistency requires view auxiliary heads")
            if self.dynamic_consistency.dimension != self.fusion.dimension:
                raise ValueError("dynamic consistency dimension mismatch")
            if self.dynamic_consistency.num_views != 3:
                raise ValueError("dynamic consistency must use three views")
        if (
            self.fusion.fusion_type == "dynamic_gatedprov"
            and self.dynamic_consistency is None
        ):
            raise ValueError("dynamic_gatedprov requires dynamic_consistency config")
        if self.dynamic_decision_mixture and self.dynamic_consistency is None:
            raise ValueError("dynamic decision mixture requires consistency controller")
        if self.raw_expert_hidden_dim < 0:
            raise ValueError("raw_expert_hidden_dim cannot be negative")
        if self.raw_expert_bins <= 0:
            raise ValueError("raw_expert_bins must be positive")
        if self.raw_expert_num_classes < 0:
            raise ValueError("raw_expert_num_classes cannot be negative")
        if self.raw_expert_type not in {"soft_bin", "empirical_bayes"}:
            raise ValueError("unsupported raw_expert_type")
        if self.raw_expert_token_dim <= 0:
            raise ValueError("raw_expert_token_dim must be positive")
        if self.raw_expert_hidden_dim > 0 and self.raw_expert_type == "empirical_bayes":
            if self.raw_expert_boundaries is None or self.raw_expert_evidence is None:
                raise ValueError("empirical_bayes raw expert requires fit statistics")
        if self.raw_expert_inject_attribute and self.raw_expert_hidden_dim <= 0:
            raise ValueError("raw attribute injection requires a raw expert")


@dataclass(frozen=True)
class TrafficGatedProvOutput:
    logits: Tensor
    base_logits: Tensor
    raw_logits: Optional[Tensor]
    raw_expert_weight: Optional[Tensor]
    raw_multiclass_logits: Optional[Tensor]
    probability: Tensor
    fused: Tensor
    view_embeddings: Tensor
    view_logits: Optional[Tensor]
    view_mask: Tensor
    fusion: FusionOutput
    dynamic_consistency: Optional[DynamicConsistencyOutput]
    decision_gate: Optional[Tensor]
    decision_view_contribution: Optional[Tensor]
    attribute: Optional[FlowAttributeOutput]
    structural: Optional[DRRGMAEOutput]
    causal: Optional[DHTTGNOutput]
    temporal_state: Optional[DHTTGNState]
    masked_feature_mask: Tensor
    masked_node_mask: Tensor
    masked_edge_mask: Tensor

    @property
    def attention(self) -> Optional[Tensor]:
        return self.fusion.attention

    @property
    def input_gate(self) -> Optional[Tensor]:
        return self.fusion.input_gate

    @property
    def memory_gate(self) -> Optional[Tensor]:
        return self.fusion.memory_gate

    @property
    def output_gate(self) -> Optional[Tensor]:
        return self.fusion.output_gate

    @property
    def view_contribution(self) -> Optional[Tensor]:
        if self.decision_view_contribution is not None:
            return self.decision_view_contribution
        return self.fusion.view_contribution


class TrafficGatedProv(nn.Module):
    """Fuse flow attributes, graph structure, and causal temporal context."""

    def __init__(self, config: TrafficGatedProvConfig) -> None:
        super().__init__()
        self.config = config
        dimension = config.fusion.dimension
        self.attribute_encoder = (
            FlowAttributeEncoder(config.attribute) if config.use_attribute else None
        )
        self.structural_encoder = (
            DRRGMAE(config.structural) if config.use_structure else None
        )
        self.causal_encoder = DHTTGN(config.causal) if config.use_causal else None
        self.structural_relation_embedding = nn.Embedding(
            config.structural.num_event_types,
            config.structural.edge_type_embedding_dim,
        )
        structural_input_dim = (
            4 * dimension + config.structural.edge_type_embedding_dim
        )
        self.structural_edge_readout = nn.Sequential(
            nn.Linear(structural_input_dim, 2 * dimension),
            nn.GELU(),
            nn.Dropout(config.classifier_dropout),
            nn.Linear(2 * dimension, dimension),
            nn.LayerNorm(dimension),
        )
        self.view_normalizations = nn.ModuleList(
            [nn.LayerNorm(dimension) for _ in range(3)]
        )
        self.fusion = GatedFusion(config.fusion)
        self.classifier = nn.Sequential(
            nn.Linear(dimension, config.classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.classifier_dropout),
            nn.Linear(config.classifier_hidden_dim, 1),
        )
        self.view_classifiers = (
            nn.ModuleList([nn.Linear(dimension, 1) for _ in range(3)])
            if config.view_auxiliary_heads else None
        )
        self.consistency_controller = (
            DynamicConsistencyController(config.dynamic_consistency)
            if config.dynamic_consistency is not None else None
        )
        self.dynamic_decision_gate = (
            nn.Sequential(
                nn.Linear(dimension + 2, max(16, dimension // 2)),
                nn.GELU(),
                nn.Linear(max(16, dimension // 2), 1),
            )
            if config.dynamic_decision_mixture else None
        )
        if self.dynamic_decision_gate is not None:
            # Begin near the proven fused classifier and learn to consult the
            # reliable view consensus only where validation gradients support it.
            nn.init.zeros_(self.dynamic_decision_gate[-1].weight)
            nn.init.constant_(self.dynamic_decision_gate[-1].bias, 2.2)
        if config.raw_expert_hidden_dim <= 0:
            self.raw_expert = None
        elif config.raw_expert_type == "empirical_bayes":
            if config.raw_expert_boundaries is None or config.raw_expert_evidence is None:
                raise RuntimeError("empirical-Bayes fit statistics are unavailable")
            self.raw_expert = EmpiricalBayesRawFeatureExpert(
                feature_dim=config.attribute.feature_dim,
                hidden_dim=config.raw_expert_hidden_dim,
                bins=config.raw_expert_bins,
                boundaries=config.raw_expert_boundaries,
                evidence=config.raw_expert_evidence,
                dropout=config.classifier_dropout,
                token_dim=config.raw_expert_token_dim,
            )
        else:
            self.raw_expert = RawFeatureExpert(
                feature_dim=config.attribute.feature_dim,
                hidden_dim=config.raw_expert_hidden_dim,
                bins=config.raw_expert_bins,
                dropout=config.classifier_dropout,
                use_additive_interactions=config.raw_expert_additive_interactions,
            )
        self.raw_expert_weight_logit = (
            nn.Parameter(torch.tensor(0.0))
            if self.raw_expert is not None and config.raw_expert_logit_residual
            else None
        )
        self.raw_attribute_projection = (
            nn.Sequential(
                nn.Linear(config.raw_expert_hidden_dim, dimension),
                nn.GELU(),
                nn.LayerNorm(dimension),
            )
            if self.raw_expert is not None and config.raw_expert_inject_attribute
            else None
        )
        self.raw_attribute_gate = (
            nn.Sequential(
                nn.Linear(2 * dimension, dimension),
                nn.GELU(),
                nn.Linear(dimension, dimension),
                nn.Sigmoid(),
            )
            if self.raw_attribute_projection is not None else None
        )
        self.raw_attribute_normalization = (
            nn.LayerNorm(dimension)
            if self.raw_attribute_projection is not None else None
        )
        self.raw_multiclass_head = (
            nn.Linear(config.raw_expert_hidden_dim, config.raw_expert_num_classes)
            if self.raw_expert is not None and config.raw_expert_num_classes > 1
            else None
        )
        self.raw_multiclass_weight_logit = (
            nn.Parameter(torch.tensor(-1.0))
            if self.raw_multiclass_head is not None
            and config.raw_multiclass_decision else None
        )

    def _structural_edge_embedding(
        self, node_embedding: Tensor, window: TrafficWindow
    ) -> Tensor:
        source = node_embedding.index_select(0, window.src)
        destination = node_embedding.index_select(0, window.dst)
        relation = self.structural_relation_embedding(window.edge_type)
        return self.structural_edge_readout(
            torch.cat(
                (
                    source,
                    destination,
                    torch.abs(source - destination),
                    source * destination,
                    relation,
                ),
                dim=-1,
            )
        )

    def forward(
        self,
        window: TrafficWindow,
        temporal_state: Optional[DHTTGNState] = None,
        masked_feature_mask: Optional[Tensor] = None,
        masked_node_mask: Optional[Tensor] = None,
        masked_edge_mask: Optional[Tensor] = None,
        view_mask: Optional[Tensor] = None,
    ) -> TrafficGatedProvOutput:
        edge_count = window.num_edges
        dimension = self.config.fusion.dimension
        if masked_feature_mask is None:
            masked_feature_mask = torch.zeros_like(
                window.flow_features, dtype=torch.bool
            )
        if masked_node_mask is None:
            masked_node_mask = torch.zeros_like(window.node_type, dtype=torch.bool)
        if masked_edge_mask is None:
            masked_edge_mask = torch.zeros_like(window.edge_type, dtype=torch.bool)

        if self.attribute_encoder is None:
            attribute_output = None
            attribute_embedding = window.flow_features.new_zeros(
                (edge_count, dimension)
            )
        else:
            attribute_output = self.attribute_encoder(
                window.flow_features, masked_feature_mask
            )
            attribute_embedding = attribute_output.embedding

        if self.structural_encoder is None:
            structural_output = None
            structural_embedding = window.flow_features.new_zeros(
                (edge_count, dimension)
            )
        else:
            structural_output = self.structural_encoder(
                window.node_type,
                window.edge_index,
                window.edge_type,
                masked_node_mask,
                masked_edge_mask,
            )
            structural_embedding = self._structural_edge_embedding(
                structural_output.embedding, window
            )

        if self.causal_encoder is None:
            causal_output = None
            causal_embedding = window.flow_features.new_zeros(
                (edge_count, dimension)
            )
            output_state = temporal_state
        else:
            src_type = window.node_type.index_select(0, window.src)
            dst_type = window.node_type.index_select(0, window.dst)
            causal_output = self.causal_encoder(
                src=window.global_src,
                dst=window.global_dst,
                src_type=src_type,
                dst_type=dst_type,
                edge_type=window.edge_type,
                timestamp=window.timestamp,
                edge_features=window.flow_features,
                output_node_ids=window.global_node_ids,
                state=temporal_state,
            )
            causal_embedding = causal_output.event_embedding
            output_state = causal_output.state

        raw_embedding = None
        raw_logits = None
        raw_multiclass_logits = None
        if self.raw_expert is not None:
            raw_embedding = self.raw_expert.encode(window.flow_features)
            raw_binary_logits = self.raw_expert.binary_logits(
                window.flow_features, raw_embedding
            )
            if self.raw_multiclass_head is not None:
                raw_multiclass_logits = self.raw_multiclass_head(raw_embedding)
                if self.raw_multiclass_weight_logit is not None:
                    attack_energy = torch.logsumexp(
                        raw_multiclass_logits[:, 1:], dim=-1
                    ) - raw_multiclass_logits[:, 0]
                    raw_logits = raw_binary_logits + torch.sigmoid(
                        self.raw_multiclass_weight_logit
                    ) * attack_energy
                else:
                    raw_logits = raw_binary_logits
            else:
                raw_logits = raw_binary_logits
            if self.raw_attribute_projection is not None:
                if self.raw_attribute_gate is None or self.raw_attribute_normalization is None:
                    raise RuntimeError("raw attribute injection modules are incomplete")
                raw_attribute = self.raw_attribute_projection(raw_embedding)
                injection_gate = self.raw_attribute_gate(
                    torch.cat((attribute_embedding, raw_attribute), dim=-1)
                )
                attribute_embedding = self.raw_attribute_normalization(
                    attribute_embedding + injection_gate * raw_attribute
                )

        views = torch.stack(
            (
                self.view_normalizations[0](attribute_embedding),
                self.view_normalizations[1](structural_embedding),
                self.view_normalizations[2](causal_embedding),
            ),
            dim=1,
        )
        enabled = torch.tensor(
            (
                self.config.use_attribute,
                self.config.use_structure,
                self.config.use_causal,
            ),
            dtype=torch.bool,
            device=views.device,
        ).view(1, 3).expand(edge_count, -1)
        if view_mask is not None:
            if view_mask.dtype != torch.bool or view_mask.shape != enabled.shape:
                raise TypeError("view_mask must be boolean with shape [E, 3]")
            enabled = enabled & view_mask
        view_logits = None
        if self.view_classifiers is not None:
            view_logits = torch.stack(
                [
                    classifier(views[:, index]).squeeze(-1)
                    for index, classifier in enumerate(self.view_classifiers)
                ],
                dim=1,
            )
        consistency_output = None
        if self.consistency_controller is not None:
            if view_logits is None:
                raise RuntimeError("dynamic consistency requires view logits")
            consistency_output = self.consistency_controller(
                views, view_logits, enabled
            )
        fusion_output = self.fusion(
            views,
            enabled,
            None if consistency_output is None else consistency_output.reliability,
        )
        base_logits = self.classifier(fusion_output.fused).squeeze(-1)
        logits = base_logits
        raw_expert_weight = None
        if raw_logits is not None and self.config.raw_expert_logit_residual:
            if self.raw_expert_weight_logit is None:
                raise RuntimeError("raw expert residual weight is unavailable")
            raw_expert_weight = torch.sigmoid(self.raw_expert_weight_logit)
            logits = logits + raw_expert_weight * raw_logits
        decision_gate = None
        decision_contribution = None
        if self.dynamic_decision_gate is not None:
            if consistency_output is None:
                raise RuntimeError("dynamic decision gate requires consistency output")
            consensus_probability = consistency_output.consensus_probability.clamp(
                min=1.0e-5, max=1.0 - 1.0e-5
            )
            consensus_logits = torch.logit(consensus_probability)
            consensus_confidence = (2.0 * consensus_probability - 1.0).abs()
            decision_gate = torch.sigmoid(
                self.dynamic_decision_gate(
                    torch.cat(
                        (
                            fusion_output.fused,
                            consistency_output.disagreement.unsqueeze(-1),
                            consensus_confidence.unsqueeze(-1),
                        ),
                        dim=-1,
                    )
                ).squeeze(-1)
            )
            logits = (
                decision_gate * base_logits
                + (1.0 - decision_gate) * consensus_logits
            )
            consensus_contribution = consistency_output.reliability
            consensus_contribution = consensus_contribution / consensus_contribution.sum(
                dim=1, keepdim=True
            ).clamp_min(1.0e-6)
            fusion_contribution = fusion_output.view_contribution
            if fusion_contribution is None:
                fusion_contribution = enabled.to(dtype=views.dtype)
                fusion_contribution = fusion_contribution / fusion_contribution.sum(
                    dim=1, keepdim=True
                ).clamp_min(1.0)
            decision_contribution = (
                decision_gate.unsqueeze(-1) * fusion_contribution
                + (1.0 - decision_gate).unsqueeze(-1) * consensus_contribution
            )
        return TrafficGatedProvOutput(
            logits=logits,
            base_logits=base_logits,
            raw_logits=raw_logits,
            raw_expert_weight=raw_expert_weight,
            raw_multiclass_logits=raw_multiclass_logits,
            probability=torch.sigmoid(logits),
            fused=fusion_output.fused,
            view_embeddings=views,
            view_logits=view_logits,
            view_mask=enabled,
            fusion=fusion_output,
            dynamic_consistency=consistency_output,
            decision_gate=decision_gate,
            decision_view_contribution=decision_contribution,
            attribute=attribute_output,
            structural=structural_output,
            causal=causal_output,
            temporal_state=output_state,
            masked_feature_mask=masked_feature_mask,
            masked_node_mask=masked_node_mask,
            masked_edge_mask=masked_edge_mask,
        )


@dataclass(frozen=True)
class TrafficLossConfig:
    lambda_struct_node: float = 0.05
    lambda_struct_edge: float = 0.10
    lambda_temporal: float = 0.10
    lambda_attribute: float = 0.05
    lambda_view_detection: float = 0.10
    lambda_ranking: float = 0.05
    lambda_dynamic_consistency: float = 0.0
    lambda_reliability: float = 0.0
    lambda_raw_expert: float = 0.0
    loss_mode: str = "focal"
    balanced_focal_gamma: float = 1.25
    balanced_focal_mix: float = 0.80
    lambda_raw_multiclass: float = 0.0
    focal_gamma: float = 2.0
    positive_weight: Optional[float] = None
    ranking_margin: float = 0.2
    ranking_negative_samples: int = 1024

    def __post_init__(self) -> None:
        coefficients = (
            self.lambda_struct_node,
            self.lambda_struct_edge,
            self.lambda_temporal,
            self.lambda_attribute,
            self.lambda_view_detection,
            self.lambda_ranking,
            self.lambda_dynamic_consistency,
            self.lambda_reliability,
            self.lambda_raw_expert,
            self.lambda_raw_multiclass,
        )
        if any(value < 0.0 for value in coefficients):
            raise ValueError("loss coefficients cannot be negative")
        if self.focal_gamma < 0.0:
            raise ValueError("focal_gamma cannot be negative")
        if self.loss_mode not in {"focal", "balanced_focal"}:
            raise ValueError("unsupported traffic detection loss_mode")
        if self.balanced_focal_gamma < 0.0:
            raise ValueError("balanced_focal_gamma cannot be negative")
        if not 0.0 <= self.balanced_focal_mix <= 1.0:
            raise ValueError("balanced_focal_mix must be in [0, 1]")
        if self.positive_weight is not None and self.positive_weight <= 0.0:
            raise ValueError("positive_weight must be positive")


@dataclass(frozen=True)
class TrafficLossOutput:
    total: Tensor
    detection: Tensor
    structural_node: Tensor
    structural_edge: Tensor
    temporal: Tensor
    attribute: Tensor
    view_detection: Tensor
    ranking: Tensor
    dynamic_consistency: Tensor
    reliability: Tensor
    raw_expert: Tensor
    raw_multiclass: Tensor


class TrafficGatedProvLoss(nn.Module):
    def __init__(self, config: Optional[TrafficLossConfig] = None) -> None:
        super().__init__()
        self.config = config or TrafficLossConfig()

    def _detection(
        self,
        logits: Tensor,
        target: Tensor,
        sample_weight: Optional[Tensor] = None,
    ) -> Tensor:
        target_float = target.to(dtype=logits.dtype)
        if self.config.loss_mode == "balanced_focal":
            if sample_weight is None:
                flow_weight = torch.ones_like(target_float)
            else:
                flow_weight = sample_weight.to(dtype=logits.dtype)
            attack_weight = target_float * flow_weight
            normal_weight = (1.0 - target_float) * flow_weight
            positive_total = attack_weight.sum().clamp_min(1.0)
            negative_total = normal_weight.sum().clamp_min(1.0)
            probability = torch.sigmoid(logits)
            gamma = self.config.balanced_focal_gamma
            positive_loss = -functional.logsigmoid(logits) * (
                1.0 - probability
            ).clamp_min(1.0e-6).pow(gamma)
            negative_loss = -functional.logsigmoid(-logits) * probability.clamp_min(
                1.0e-6
            ).pow(gamma)
            balanced = 0.5 * (
                (positive_loss * attack_weight).sum() / positive_total
                + (negative_loss * normal_weight).sum() / negative_total
            )
            positive_weight = (negative_total / positive_total).clamp(1.0, 50.0)
            micro_element = functional.binary_cross_entropy_with_logits(
                logits,
                target_float,
                pos_weight=positive_weight,
                reduction="none",
            )
            normalized_weight = flow_weight / flow_weight.mean().clamp_min(1.0e-6)
            micro = (micro_element * normalized_weight).sum() / normalized_weight.sum().clamp_min(1.0)
            mix = self.config.balanced_focal_mix
            return mix * balanced + (1.0 - mix) * micro
        positive_weight = None
        if self.config.positive_weight is not None:
            positive_weight = logits.new_tensor(self.config.positive_weight)
        bce = functional.binary_cross_entropy_with_logits(
            logits, target_float, pos_weight=positive_weight, reduction="none"
        )
        if self.config.focal_gamma == 0.0:
            elementwise = bce
        else:
            probability = torch.sigmoid(logits)
            correct_probability = (
                probability * target_float
                + (1.0 - probability) * (1.0 - target_float)
            )
            elementwise = (
                (1.0 - correct_probability).pow(self.config.focal_gamma) * bce
            )
        if sample_weight is None:
            return elementwise.mean()
        weight = sample_weight.to(dtype=elementwise.dtype)
        weight = weight / weight.mean().clamp_min(1.0e-6)
        # Prevent a single heavily aggregated edge from dominating a window.
        weight = weight.clamp(max=20.0)
        return (elementwise * weight).sum() / weight.sum().clamp_min(1.0)

    def _ranking(self, logits: Tensor, target: Tensor) -> Tensor:
        positive = logits[target == 1]
        negative = logits[target == 0]
        if not positive.numel() or not negative.numel():
            return logits.sum() * 0.0
        count = min(int(negative.numel()), self.config.ranking_negative_samples)
        hard_negative = torch.topk(negative, k=count, sorted=False).values
        return functional.softplus(
            self.config.ranking_margin
            - (positive.unsqueeze(1) - hard_negative.unsqueeze(0))
        ).mean()

    @staticmethod
    def _weighted_mean(value: Tensor, weight: Tensor) -> Tensor:
        weight = weight.to(dtype=value.dtype)
        weight = weight / weight.mean().clamp_min(1.0e-6)
        weight = weight.clamp(max=20.0)
        return (value * weight).sum() / weight.sum().clamp_min(1.0)

    def forward(
        self, output: TrafficGatedProvOutput, window: TrafficWindow
    ) -> TrafficLossOutput:
        target = window.target
        flow_count = window.normal_count + window.attack_count
        soft_target = window.attack_count / flow_count.clamp_min(1.0)
        detection = self._detection(output.logits, soft_target, flow_count)
        zero = output.logits.sum() * 0.0
        structural_node = zero
        structural_edge = zero
        if output.structural is not None:
            structural_node, structural_edge = drr_gmae_reconstruction_loss(
                output.structural,
                window.node_type,
                window.edge_type,
                output.masked_node_mask,
                output.masked_edge_mask,
            )
        temporal = zero
        if output.causal is not None:
            temporal = dht_edge_type_loss(
                output.causal, window.edge_type
            )
        attribute = zero
        if output.attribute is not None and output.masked_feature_mask.any().item():
            attribute = functional.smooth_l1_loss(
                output.attribute.reconstruction[output.masked_feature_mask],
                self._normalized_target(window.flow_features)[output.masked_feature_mask],
            )
        view_detection = zero
        if output.view_logits is not None:
            per_view = []
            for index in range(3):
                selected = output.view_mask[:, index]
                if selected.any().item():
                    per_view.append(
                        self._detection(
                            output.view_logits[selected, index],
                            soft_target[selected],
                            flow_count[selected],
                        )
                    )
            if per_view:
                view_detection = torch.stack(per_view).mean()
        ranking = self._ranking(output.logits, target)
        dynamic_consistency = zero
        reliability = zero
        if output.dynamic_consistency is not None and output.view_logits is not None:
            controller = output.dynamic_consistency
            teacher = controller.consensus_probability.detach().unsqueeze(-1)
            consistency_element = functional.binary_cross_entropy_with_logits(
                output.view_logits,
                teacher.expand_as(output.view_logits),
                reduction="none",
            )
            consistency_weight = (
                controller.reliability.detach()
                * controller.consistency_weight.detach().unsqueeze(-1)
                * output.view_mask.to(dtype=output.view_logits.dtype)
                * flow_count.to(dtype=output.view_logits.dtype).unsqueeze(-1)
            )
            if consistency_weight.sum().item() > 0.0:
                dynamic_consistency = self._weighted_mean(
                    consistency_element, consistency_weight
                )

            # Supervise the label-free quality estimator during training.  At
            # inference it receives only embeddings and predictions.
            view_probability = torch.sigmoid(output.view_logits.detach())
            quality_target = 1.0 - (
                view_probability - soft_target.unsqueeze(-1)
            ).abs()
            quality_element = functional.binary_cross_entropy_with_logits(
                controller.reliability_logits,
                quality_target.clamp(0.0, 1.0),
                reduction="none",
            )
            quality_weight = (
                output.view_mask.to(dtype=quality_element.dtype)
                * flow_count.to(dtype=quality_element.dtype).unsqueeze(-1)
            )
            reliability = self._weighted_mean(quality_element, quality_weight)
        raw_expert = zero
        if output.raw_logits is not None:
            raw_expert = self._detection(
                output.raw_logits, soft_target, flow_count
            )
        raw_multiclass = zero
        if (
            output.raw_multiclass_logits is not None
            and window.class_counts is not None
        ):
            distribution = window.class_counts.to(
                dtype=output.raw_multiclass_logits.dtype
            )
            distribution = distribution / distribution.sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)
            multiclass_element = -(
                distribution
                * functional.log_softmax(output.raw_multiclass_logits, dim=-1)
            ).sum(dim=-1)
            raw_multiclass = self._weighted_mean(multiclass_element, flow_count)
        total = (
            detection
            + self.config.lambda_struct_node * structural_node
            + self.config.lambda_struct_edge * structural_edge
            + self.config.lambda_temporal * temporal
            + self.config.lambda_attribute * attribute
            + self.config.lambda_view_detection * view_detection
            + self.config.lambda_ranking * ranking
            + self.config.lambda_dynamic_consistency * dynamic_consistency
            + self.config.lambda_reliability * reliability
            + self.config.lambda_raw_expert * raw_expert
            + self.config.lambda_raw_multiclass * raw_multiclass
        )
        return TrafficLossOutput(
            total=total,
            detection=detection,
            structural_node=structural_node,
            structural_edge=structural_edge,
            temporal=temporal,
            attribute=attribute,
            view_detection=view_detection,
            ranking=ranking,
            dynamic_consistency=dynamic_consistency,
            reliability=reliability,
            raw_expert=raw_expert,
            raw_multiclass=raw_multiclass,
        )

    @staticmethod
    def _normalized_target(features: Tensor) -> Tensor:
        return functional.layer_norm(features, (int(features.shape[-1]),))


def sample_boolean_mask(
    shape: torch.Size,
    ratio: float,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("mask ratio must be in [0, 1]")
    if ratio == 0.0:
        return torch.zeros(shape, dtype=torch.bool, device=device)
    mask = torch.rand(shape, device=device, generator=generator) < ratio
    if mask.numel() and not mask.any().item():
        mask.reshape(-1)[0] = True
    return mask
