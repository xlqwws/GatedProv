"""End-to-end GatedProv multi-view provenance intrusion detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as functional
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from data.temporal_split import PhaseData

from .attribute_encoder import (
    AttributeEncoder,
    AttributeEncoderConfig,
    AttributeEncoderOutput,
    masked_attribute_loss,
)
from .causal_tgn import (
    CausalTGN,
    CausalTGNConfig,
    CausalTGNOutput,
    TGNState,
    weighted_edge_type_loss,
)
from .gated_fusion import FusionOutput, GatedFusion, GatedFusionConfig
from .structural_encoder import (
    StructuralEncoder,
    StructuralEncoderConfig,
    StructuralEncoderOutput,
    masked_node_type_loss,
)


@dataclass(frozen=True)
class GatedProvConfig:
    attribute: AttributeEncoderConfig
    structural: StructuralEncoderConfig
    causal: CausalTGNConfig
    fusion: GatedFusionConfig
    classifier_hidden_dim: int = 128
    classifier_dropout: float = 0.1
    use_attribute: bool = True
    use_structure: bool = True
    use_causal: bool = True
    attribute_mask_token_id: int = 3
    attribute_batch_size: int = 1024
    attribute_gradient_checkpointing: bool = True
    attribute_decoder_batch_size: int = 256
    view_auxiliary_heads: bool = False
    event_auxiliary_head: bool = False
    event_type_embedding_dim: int = 32

    def __post_init__(self) -> None:
        enabled = (self.use_attribute, self.use_structure, self.use_causal)
        if not any(enabled):
            raise ValueError("at least one provenance view must be enabled")
        if self.fusion.num_views != 3:
            raise ValueError("GatedProv requires exactly three configured view positions")
        dimensions = (
            self.attribute.output_dim,
            self.structural.output_dim,
            self.causal.output_dim,
        )
        if any(dimension != self.fusion.dimension for dimension in dimensions):
            raise ValueError("all encoder output dimensions must match fusion.dimension")
        if self.fusion.fusion_type == "static_stgan" and not all(enabled):
            raise ValueError("static_stgan requires all three encoders")
        if self.classifier_hidden_dim <= 0:
            raise ValueError("classifier_hidden_dim must be positive")
        if not 0.0 <= self.classifier_dropout < 1.0:
            raise ValueError("classifier_dropout must be in [0, 1)")
        if not 0 <= self.attribute_mask_token_id < self.attribute.attribute_vocab_size:
            raise ValueError("attribute_mask_token_id is outside the attribute vocabulary")
        if self.attribute_batch_size <= 0 or self.attribute_decoder_batch_size <= 0:
            raise ValueError("attribute batch sizes must be positive")
        if self.event_type_embedding_dim <= 0:
            raise ValueError("event_type_embedding_dim must be positive")


@dataclass(frozen=True)
class GatedProvOutput:
    logits: Tensor
    probability: Tensor
    fused: Tensor
    view_embeddings: Tensor
    view_logits: Optional[Tensor]
    event_logits: Optional[Tensor]
    view_mask: Tensor
    fusion: FusionOutput
    attribute: Optional[AttributeEncoderOutput]
    structural: Optional[StructuralEncoderOutput]
    causal: Optional[CausalTGNOutput]
    temporal_state: Optional[TGNState]
    attribute_target: Optional[Tensor]
    attribute_mask_positions: Optional[Tensor]
    node_type_target: Tensor
    masked_node_mask: Tensor
    edge_type_target: Tensor
    attribute_decoder: Optional[nn.Module]
    attribute_decoder_batch_size: int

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


@dataclass(frozen=True)
class GatedProvLossConfig:
    lambda_struct: float = 0.2
    lambda_causal: float = 0.2
    lambda_attr: float = 0.1
    lambda_kd: float = 0.5
    positive_weight: Optional[float] = None
    auto_positive_weight: bool = True
    positive_weight_cap: float = 100.0
    focal_gamma: float = 0.0
    lambda_view_detection: float = 0.0
    lambda_event_detection: float = 0.0
    lambda_attention_balance: float = 0.0
    lambda_prototype_rehearsal: float = 0.0
    lambda_pairwise_ranking: float = 0.0
    pairwise_ranking_margin: float = 0.2
    pairwise_ranking_negative_samples: int = 1024

    def __post_init__(self) -> None:
        weights = (
            self.lambda_struct,
            self.lambda_causal,
            self.lambda_attr,
            self.lambda_kd,
            self.lambda_view_detection,
            self.lambda_event_detection,
            self.lambda_attention_balance,
            self.lambda_prototype_rehearsal,
            self.lambda_pairwise_ranking,
        )
        if any(weight < 0.0 for weight in weights):
            raise ValueError("loss coefficients cannot be negative")
        if self.positive_weight is not None and self.positive_weight <= 0.0:
            raise ValueError("positive_weight must be positive")
        if self.positive_weight_cap <= 0.0:
            raise ValueError("positive_weight_cap must be positive")
        if self.focal_gamma < 0.0:
            raise ValueError("focal_gamma cannot be negative")
        if self.pairwise_ranking_margin < 0.0:
            raise ValueError("pairwise_ranking_margin cannot be negative")
        if self.pairwise_ranking_negative_samples <= 0:
            raise ValueError(
                "pairwise_ranking_negative_samples must be positive"
            )


@dataclass(frozen=True)
class GatedProvLossOutput:
    total: Tensor
    detection: Tensor
    structure: Tensor
    causal: Tensor
    attribute: Tensor
    distillation: Tensor
    view_detection: Tensor
    event_detection: Tensor
    attention_balance: Tensor
    prototype_rehearsal: Tensor
    pairwise_ranking: Tensor


def sample_mask_positions(
    valid_mask: Tensor,
    ratio: float,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Sample a non-empty reconstruction mask when valid positions exist."""

    if valid_mask.dtype != torch.bool:
        raise TypeError("valid_mask must be boolean")
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("mask ratio must be in [0, 1]")
    if ratio == 0.0 or not valid_mask.any().item():
        return torch.zeros_like(valid_mask)
    sampled = (
        torch.rand(
            valid_mask.shape,
            device=valid_mask.device,
            generator=generator,
        )
        < ratio
    ) & valid_mask
    if not sampled.any().item():
        first_valid = int(valid_mask.reshape(-1).nonzero()[0].item())
        sampled.reshape(-1)[first_valid] = True
    return sampled


class GatedProv(nn.Module):
    """Combine three isolated provenance encoders through dynamic gating."""

    def __init__(self, config: GatedProvConfig) -> None:
        super().__init__()
        self.config = config
        self.attribute_encoder = (
            AttributeEncoder(config.attribute) if config.use_attribute else None
        )
        self.structural_encoder = (
            StructuralEncoder(config.structural) if config.use_structure else None
        )
        self.causal_encoder = CausalTGN(config.causal) if config.use_causal else None
        self.fusion = GatedFusion(config.fusion)
        self.classifier = nn.Sequential(
            nn.Linear(config.fusion.dimension, config.classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.classifier_dropout),
            nn.Linear(config.classifier_hidden_dim, 1),
        )
        self.view_classifiers = (
            nn.ModuleList(
                [
                    nn.Linear(config.fusion.dimension, 1)
                    for _ in range(config.fusion.num_views)
                ]
            )
            if config.view_auxiliary_heads
            else None
        )
        self.event_type_embedding = (
            nn.Embedding(
                config.causal.num_event_types,
                config.event_type_embedding_dim,
            )
            if config.event_auxiliary_head
            else None
        )
        self.event_classifier = (
            nn.Sequential(
                nn.Linear(
                    3 * config.fusion.dimension
                    + config.event_type_embedding_dim,
                    config.classifier_hidden_dim,
                ),
                nn.GELU(),
                nn.Dropout(config.classifier_dropout),
                nn.Linear(config.classifier_hidden_dim, 1),
            )
            if config.event_auxiliary_head
            else None
        )

    @staticmethod
    def _interleave(source: Tensor, destination: Tensor) -> Tensor:
        if source.shape != destination.shape:
            raise ValueError("source and destination endpoint tensors differ")
        return torch.stack((source, destination), dim=1).reshape(
            -1, *source.shape[1:]
        )

    @staticmethod
    def _last_endpoint_by_node(
        endpoint_embedding: Tensor,
        endpoint_node: Tensor,
        node_count: int,
    ) -> Tensor:
        if node_count == 0:
            return endpoint_embedding.new_empty((0, endpoint_embedding.shape[-1]))
        last_position = [-1] * node_count
        for position, node in enumerate(endpoint_node.detach().cpu().tolist()):
            last_position[int(node)] = position
        if any(position < 0 for position in last_position):
            raise ValueError("each phase node must occur in at least one endpoint")
        indices = torch.tensor(
            last_position, dtype=torch.long, device=endpoint_embedding.device
        )
        return endpoint_embedding.index_select(0, indices)

    @staticmethod
    def _last_endpoint_indices(endpoint_node: Tensor, node_count: int) -> Tensor:
        last_position = [-1] * node_count
        for position, node in enumerate(endpoint_node.detach().cpu().tolist()):
            last_position[int(node)] = position
        if any(position < 0 for position in last_position):
            raise ValueError("each phase node must occur in at least one endpoint")
        return torch.tensor(
            last_position, dtype=torch.long, device=endpoint_node.device
        )

    def _attribute_view(
        self,
        phase: PhaseData,
        masked_attribute_positions: Optional[Tensor],
    ) -> tuple[Tensor, Optional[AttributeEncoderOutput], Tensor, Tensor]:
        node_count = phase.num_nodes
        dimension = self.config.fusion.dimension
        endpoint_tokens = self._interleave(
            phase.src_attr_tokens, phase.dst_attr_tokens
        )
        endpoint_mask = self._interleave(
            phase.src_attr_mask, phase.dst_attr_mask
        )
        if masked_attribute_positions is None:
            masked_attribute_positions = torch.zeros_like(
                endpoint_mask, dtype=torch.bool
            )
        if (
            masked_attribute_positions.shape != endpoint_mask.shape
            or masked_attribute_positions.dtype != torch.bool
        ):
            raise TypeError(
                "masked_attribute_positions must be boolean with shape [2E, L]"
            )
        if torch.any(masked_attribute_positions & ~endpoint_mask).item():
            raise ValueError("padding positions cannot be reconstruction targets")
        if self.attribute_encoder is None:
            return (
                phase.node_type.new_zeros(
                    (node_count, dimension), dtype=torch.float32
                ),
                None,
                endpoint_tokens,
                masked_attribute_positions,
            )
        endpoint_type = self._interleave(phase.src_type, phase.dst_type)
        endpoint_node = self._interleave(phase.src, phase.dst)
        last_indices = self._last_endpoint_indices(endpoint_node, node_count)
        node_tokens = endpoint_tokens.index_select(0, last_indices)
        node_valid = endpoint_mask.index_select(0, last_indices)
        node_type = endpoint_type.index_select(0, last_indices)
        node_reconstruction = masked_attribute_positions.index_select(
            0, last_indices
        )
        corrupted_tokens = node_tokens.masked_fill(
            node_reconstruction, self.config.attribute_mask_token_id
        )
        embeddings = []
        masked_hidden = []
        batch_size = self.config.attribute_batch_size
        checkpoint_anchor = self.attribute_encoder.token_embedding.weight.sum()

        def encode_chunk(
            anchor: Tensor,
            chunk_type: Tensor,
            chunk_tokens: Tensor,
            chunk_valid: Tensor,
            chunk_reconstruction: Tensor,
        ) -> tuple[Tensor, Tensor]:
            encoded = self.attribute_encoder.forward_sparse(
                chunk_type,
                chunk_tokens,
                chunk_valid,
                chunk_reconstruction,
            )
            return encoded.embedding + anchor * 0.0, encoded.token_hidden

        for start in range(0, node_count, batch_size):
            end = min(start + batch_size, node_count)
            arguments = (
                checkpoint_anchor,
                node_type[start:end],
                corrupted_tokens[start:end],
                node_valid[start:end],
                node_reconstruction[start:end],
            )
            if self.training and self.config.attribute_gradient_checkpointing:
                chunk_embedding, chunk_hidden = checkpoint(
                    encode_chunk, *arguments
                )
            else:
                chunk_embedding, chunk_hidden = encode_chunk(*arguments)
            embeddings.append(chunk_embedding)
            masked_hidden.append(chunk_hidden)
        node_embedding = torch.cat(embeddings, dim=0)
        selected_hidden = torch.cat(masked_hidden, dim=0)
        attribute_output = AttributeEncoderOutput(
            embedding=node_embedding,
            attr_logits=selected_hidden.new_empty(
                (0, self.attribute_encoder.config.attribute_vocab_size)
            ),
            token_hidden=selected_hidden,
            sparse_reconstruction=True,
        )
        return (
            node_embedding,
            attribute_output,
            node_tokens,
            node_reconstruction,
        )

    def forward(
        self,
        phase: PhaseData,
        temporal_state: Optional[TGNState] = None,
        masked_node_mask: Optional[Tensor] = None,
        masked_attribute_positions: Optional[Tensor] = None,
        view_mask: Optional[Tensor] = None,
        compute_event_logits: bool = True,
    ) -> GatedProvOutput:
        node_count = phase.num_nodes
        dimension = self.config.fusion.dimension
        if masked_node_mask is None:
            masked_node_mask = torch.zeros_like(phase.node_type, dtype=torch.bool)
        if masked_node_mask.shape != phase.node_type.shape or masked_node_mask.dtype != torch.bool:
            raise TypeError("masked_node_mask must be boolean with shape [N]")

        h_attr, attribute_output, attribute_target, attribute_positions = (
            self._attribute_view(phase, masked_attribute_positions)
        )

        if self.structural_encoder is None:
            h_struct = phase.node_type.new_zeros(
                (node_count, dimension), dtype=torch.float32
            )
            structural_output = None
        else:
            structural_output = self.structural_encoder(
                phase.node_type,
                phase.edge_index,
                phase.edge_type,
                masked_node_mask,
            )
            h_struct = structural_output.embedding

        if self.causal_encoder is None:
            h_causal = phase.node_type.new_zeros(
                (node_count, dimension), dtype=torch.float32
            )
            causal_output = None
            output_state = temporal_state
        else:
            global_src = phase.global_node_ids.index_select(0, phase.src)
            global_dst = phase.global_node_ids.index_select(0, phase.dst)
            causal_output = self.causal_encoder(
                src=global_src,
                dst=global_dst,
                src_type=phase.src_type,
                dst_type=phase.dst_type,
                edge_type=phase.edge_type,
                timestamp=phase.timestamp,
                output_node_ids=phase.global_node_ids,
                state=temporal_state,
            )
            h_causal = causal_output.embedding
            output_state = causal_output.state

        views = torch.stack((h_attr, h_struct, h_causal), dim=1)
        enabled = torch.tensor(
            [
                self.config.use_attribute,
                self.config.use_structure,
                self.config.use_causal,
            ],
            dtype=torch.bool,
            device=views.device,
        ).view(1, 3).expand(node_count, -1)
        if view_mask is not None:
            if view_mask.shape != enabled.shape or view_mask.dtype != torch.bool:
                raise TypeError("view_mask must be boolean with shape [N, 3]")
            enabled = enabled & view_mask
        fusion_output = self.fusion(views, enabled)
        logits = self.classifier(fusion_output.fused).squeeze(-1)
        view_logits = None
        if self.view_classifiers is not None:
            view_logits = torch.stack(
                [
                    classifier(views[:, index]).squeeze(-1)
                    for index, classifier in enumerate(self.view_classifiers)
                ],
                dim=1,
            )
        event_logits = None
        if self.event_classifier is not None and compute_event_logits:
            if self.event_type_embedding is None:
                raise RuntimeError("event auxiliary embedding is missing")
            event_source = fusion_output.fused.index_select(0, phase.src)
            event_destination = fusion_output.fused.index_select(0, phase.dst)
            event_features = torch.cat(
                (
                    event_source,
                    event_destination,
                    torch.abs(event_source - event_destination),
                    self.event_type_embedding(phase.edge_type),
                ),
                dim=-1,
            )
            event_logits = self.event_classifier(event_features).squeeze(-1)
        return GatedProvOutput(
            logits=logits,
            probability=torch.sigmoid(logits),
            fused=fusion_output.fused,
            view_embeddings=views,
            view_logits=view_logits,
            event_logits=event_logits,
            view_mask=enabled,
            fusion=fusion_output,
            attribute=attribute_output,
            structural=structural_output,
            causal=causal_output,
            temporal_state=output_state,
            attribute_target=attribute_target,
            attribute_mask_positions=attribute_positions,
            node_type_target=phase.node_type,
            masked_node_mask=masked_node_mask,
            edge_type_target=phase.edge_type,
            attribute_decoder=(
                None
                if self.attribute_encoder is None
                else self.attribute_encoder.attribute_decoder
            ),
            attribute_decoder_batch_size=self.config.attribute_decoder_batch_size,
        )


class GatedProvLoss(nn.Module):
    """Compose detection, self-supervision, and prototype distillation losses."""

    def __init__(self, config: Optional[GatedProvLossConfig] = None) -> None:
        super().__init__()
        self.config = config or GatedProvLossConfig()

    @staticmethod
    def _zero(output: GatedProvOutput) -> Tensor:
        return output.logits.sum() * 0.0

    def _binary_detection_loss(
        self, logits: Tensor, target: Tensor
    ) -> Tensor:
        positive_weight = None
        if self.config.positive_weight is not None:
            positive_weight = logits.new_tensor(self.config.positive_weight)
        elif self.config.auto_positive_weight:
            positive_count = int((target == 1).sum().item())
            negative_count = int((target == 0).sum().item())
            if positive_count > 0 and negative_count > 0:
                positive_weight = logits.new_tensor(
                    min(
                        negative_count / positive_count,
                        self.config.positive_weight_cap,
                    )
                )
        target = target.to(dtype=logits.dtype)
        if self.config.focal_gamma == 0.0:
            return functional.binary_cross_entropy_with_logits(
                logits, target, pos_weight=positive_weight
            )
        elementwise_bce = functional.binary_cross_entropy_with_logits(
            logits,
            target,
            pos_weight=positive_weight,
            reduction="none",
        )
        probability = torch.sigmoid(logits)
        probability_target = (
            probability * target + (1.0 - probability) * (1.0 - target)
        )
        focal_weight = (1.0 - probability_target).pow(
            self.config.focal_gamma
        )
        return (focal_weight * elementwise_bce).mean()

    def _pairwise_ranking_loss(self, logits: Tensor, target: Tensor) -> Tensor:
        """Rank labelled attacks above the hardest labelled benign nodes."""

        positive = logits[target == 1]
        negative = logits[target == 0]
        if not positive.numel() or not negative.numel():
            return logits.sum() * 0.0
        negative_count = min(
            int(negative.numel()),
            self.config.pairwise_ranking_negative_samples,
        )
        hard_negative = torch.topk(
            negative, k=negative_count, largest=True, sorted=False
        ).values
        difference = positive.unsqueeze(1) - hard_negative.unsqueeze(0)
        return functional.softplus(
            self.config.pairwise_ranking_margin - difference
        ).mean()

    def forward(
        self,
        output: GatedProvOutput,
        node_target: Tensor,
        node_label_mask: Tensor,
        edge_class_weights: Optional[Tensor] = None,
        distillation_loss: Optional[Tensor] = None,
        prototype_rehearsal_loss: Optional[Tensor] = None,
        event_target: Optional[Tensor] = None,
        event_label_mask: Optional[Tensor] = None,
    ) -> GatedProvLossOutput:
        if node_target.shape != output.logits.shape:
            raise ValueError("node_target and logits must have identical shape")
        if node_label_mask.shape != node_target.shape or node_label_mask.dtype != torch.bool:
            raise TypeError("node_label_mask must be boolean with shape [N]")
        if node_label_mask.any().item():
            selected_logits = output.logits[node_label_mask]
            selected_target = node_target[node_label_mask]
            detection = self._binary_detection_loss(
                selected_logits, selected_target
            )
            pairwise_ranking = self._pairwise_ranking_loss(
                selected_logits, selected_target
            )
        else:
            detection = self._zero(output)
            pairwise_ranking = self._zero(output)

        view_detection = self._zero(output)
        if output.view_logits is not None and node_label_mask.any().item():
            per_view = []
            for view_index in range(output.view_logits.shape[1]):
                selected = node_label_mask & output.view_mask[:, view_index]
                if selected.any().item():
                    per_view.append(
                        self._binary_detection_loss(
                            output.view_logits[selected, view_index],
                            node_target[selected],
                        )
                    )
            if per_view:
                view_detection = torch.stack(per_view).mean()

        event_detection = self._zero(output)
        if output.event_logits is not None:
            if event_target is None or event_label_mask is None:
                raise ValueError(
                    "event target and mask are required for the event auxiliary head"
                )
            if event_target.shape != output.event_logits.shape:
                raise ValueError("event_target and event_logits must have identical shape")
            if (
                event_label_mask.shape != event_target.shape
                or event_label_mask.dtype != torch.bool
            ):
                raise TypeError("event_label_mask must be boolean with shape [E]")
            selected_events = event_label_mask & (event_target >= 0)
            if selected_events.any().item():
                event_detection = self._binary_detection_loss(
                    output.event_logits[selected_events],
                    event_target[selected_events],
                )

        attention_balance = self._zero(output)
        if output.attention is not None:
            key_mass = output.attention.sum(dim=(1, 2))
            key_mass = key_mass * output.view_mask.to(dtype=key_mass.dtype)
            distribution = key_mass / key_mass.sum(dim=-1, keepdim=True).clamp_min(
                torch.finfo(key_mass.dtype).eps
            )
            uniform = output.view_mask.to(dtype=key_mass.dtype)
            uniform = uniform / uniform.sum(dim=-1, keepdim=True).clamp_min(1.0)
            valid = output.view_mask & (distribution > 0)
            divergence = torch.where(
                valid,
                distribution
                * (
                    distribution.clamp_min(1.0e-12).log()
                    - uniform.clamp_min(1.0e-12).log()
                ),
                torch.zeros_like(distribution),
            ).sum(dim=-1)
            attention_balance = divergence.mean()

        structure = self._zero(output)
        if output.structural is not None:
            structure = masked_node_type_loss(
                output.structural,
                output.node_type_target,
                output.masked_node_mask,
            )

        causal = self._zero(output)
        if output.causal is not None:
            causal = weighted_edge_type_loss(
                output.causal,
                output.edge_type_target,
                class_weights=edge_class_weights,
            )

        attribute = self._zero(output)
        if (
            output.attribute is not None
            and output.attribute_target is not None
            and output.attribute_mask_positions is not None
        ):
            attribute = masked_attribute_loss(
                output.attribute,
                output.attribute_target,
                output.attribute_mask_positions,
                decoder=output.attribute_decoder,
                decoder_batch_size=output.attribute_decoder_batch_size,
            )

        if distillation_loss is None:
            distillation = self._zero(output)
        else:
            if distillation_loss.numel() != 1:
                raise ValueError("distillation_loss must be scalar")
            distillation = distillation_loss.to(
                device=output.logits.device, dtype=output.logits.dtype
            ).reshape(())
        if prototype_rehearsal_loss is None:
            prototype_rehearsal = self._zero(output)
        else:
            if prototype_rehearsal_loss.numel() != 1:
                raise ValueError("prototype_rehearsal_loss must be scalar")
            prototype_rehearsal = prototype_rehearsal_loss.to(
                device=output.logits.device, dtype=output.logits.dtype
            ).reshape(())
        total = detection
        total = total + self.config.lambda_struct * structure
        total = total + self.config.lambda_causal * causal
        total = total + self.config.lambda_attr * attribute
        total = total + self.config.lambda_kd * distillation
        total = total + self.config.lambda_view_detection * view_detection
        total = total + self.config.lambda_event_detection * event_detection
        total = total + self.config.lambda_attention_balance * attention_balance
        total = total + self.config.lambda_prototype_rehearsal * prototype_rehearsal
        total = total + self.config.lambda_pairwise_ranking * pairwise_ranking
        return GatedProvLossOutput(
            total=total,
            detection=detection,
            structure=structure,
            causal=causal,
            attribute=attribute,
            distillation=distillation,
            view_detection=view_detection,
            event_detection=event_detection,
            attention_balance=attention_balance,
            prototype_rehearsal=prototype_rehearsal,
            pairwise_ranking=pairwise_ranking,
        )
