"""Attribute-only semantic encoder for GatedProv.

This module intentionally exposes no graph input. Each node/event endpoint is
encoded independently from its node type and semantic attribute tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as functional
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class AttributeEncoderConfig:
    num_node_types: int
    attribute_vocab_size: int
    max_length: int = 64
    type_embedding_dim: int = 32
    token_embedding_dim: int = 128
    output_dim: int = 256
    transformer_layers: int = 2
    transformer_heads: int = 4
    feedforward_multiplier: int = 4
    dropout: float = 0.1
    pad_token_id: int = 0

    def __post_init__(self) -> None:
        if self.num_node_types <= 0 or self.attribute_vocab_size <= 0:
            raise ValueError("vocabulary sizes must be positive")
        if self.max_length <= 0:
            raise ValueError("max_length must be positive")
        if self.token_embedding_dim % self.transformer_heads != 0:
            raise ValueError("token_embedding_dim must be divisible by transformer_heads")
        if self.transformer_layers <= 0 or self.transformer_heads <= 0:
            raise ValueError("transformer depth and heads must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class AttributeEncoderOutput:
    embedding: Tensor
    attr_logits: Tensor
    token_hidden: Tensor
    sparse_reconstruction: bool = False


class AttributeEncoder(nn.Module):
    """Encode node semantics without any graph message passing."""

    def __init__(self, config: AttributeEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.type_embedding = nn.Embedding(
            config.num_node_types, config.type_embedding_dim
        )
        self.token_embedding = nn.Embedding(
            config.attribute_vocab_size,
            config.token_embedding_dim,
            padding_idx=config.pad_token_id,
        )
        self.position_embedding = nn.Embedding(
            config.max_length, config.token_embedding_dim
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.token_embedding_dim,
            nhead=config.transformer_heads,
            dim_feedforward=config.token_embedding_dim * config.feedforward_multiplier,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.semantic_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=config.transformer_layers
        )
        self.output_projection = nn.Sequential(
            nn.Linear(
                config.type_embedding_dim + config.token_embedding_dim,
                config.output_dim,
            ),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.LayerNorm(config.output_dim),
        )
        self.attribute_decoder = nn.Linear(
            config.token_embedding_dim, config.attribute_vocab_size
        )

    def _validate_inputs(
        self,
        node_type: Tensor,
        attribute_token_ids: Tensor,
        attribute_mask: Tensor,
    ) -> None:
        if node_type.ndim != 1:
            raise ValueError("node_type must have shape [B]")
        if attribute_token_ids.ndim != 2:
            raise ValueError("attribute_token_ids must have shape [B, L]")
        if attribute_token_ids.shape != attribute_mask.shape:
            raise ValueError("attribute token IDs and mask must have identical shape")
        if int(attribute_token_ids.shape[0]) != int(node_type.shape[0]):
            raise ValueError("node type and attribute batch sizes differ")
        if int(attribute_token_ids.shape[1]) > self.config.max_length:
            raise ValueError("attribute sequence exceeds configured max_length")
        if attribute_mask.dtype != torch.bool:
            raise TypeError("attribute_mask must be boolean")
        if node_type.dtype != torch.long or attribute_token_ids.dtype != torch.long:
            raise TypeError("node_type and attribute_token_ids must be torch.long")
        if attribute_mask.numel() and torch.any(~attribute_mask.any(dim=1)).item():
            raise ValueError("each attribute sequence must contain at least one valid token")

    def _encode(
        self,
        node_type: Tensor,
        attribute_token_ids: Tensor,
        attribute_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        self._validate_inputs(node_type, attribute_token_ids, attribute_mask)
        batch_size, sequence_length = attribute_token_ids.shape
        positions = torch.arange(
            sequence_length, device=attribute_token_ids.device, dtype=torch.long
        ).unsqueeze(0)
        token_input = self.token_embedding(attribute_token_ids)
        token_input = token_input + self.position_embedding(positions)
        token_hidden = self.semantic_encoder(
            token_input,
            src_key_padding_mask=~attribute_mask,
        )
        float_mask = attribute_mask.unsqueeze(-1).to(dtype=token_hidden.dtype)
        semantic = (token_hidden * float_mask).sum(dim=1)
        semantic = semantic / float_mask.sum(dim=1).clamp_min(1.0)
        type_hidden = self.type_embedding(node_type)
        embedding = self.output_projection(torch.cat((type_hidden, semantic), dim=-1))
        return embedding, token_hidden

    def forward(
        self,
        node_type: Tensor,
        attribute_token_ids: Tensor,
        attribute_mask: Tensor,
    ) -> AttributeEncoderOutput:
        embedding, token_hidden = self._encode(
            node_type, attribute_token_ids, attribute_mask
        )
        batch_size = int(attribute_token_ids.shape[0])
        attr_logits = self.attribute_decoder(token_hidden)
        if embedding.shape != (batch_size, self.config.output_dim):
            raise RuntimeError("unexpected attribute embedding shape")
        return AttributeEncoderOutput(
            embedding=embedding,
            attr_logits=attr_logits,
            token_hidden=token_hidden,
        )

    def forward_sparse(
        self,
        node_type: Tensor,
        attribute_token_ids: Tensor,
        attribute_mask: Tensor,
        reconstruction_mask: Tensor,
    ) -> AttributeEncoderOutput:
        """Encode embeddings while retaining hidden states only at masked tokens."""

        if reconstruction_mask.shape != attribute_token_ids.shape:
            raise ValueError("reconstruction_mask must match attribute tokens")
        if reconstruction_mask.dtype != torch.bool:
            raise TypeError("reconstruction_mask must be boolean")
        if torch.any(reconstruction_mask & ~attribute_mask).item():
            raise ValueError("padding positions cannot be reconstruction targets")
        embedding, token_hidden = self._encode(
            node_type, attribute_token_ids, attribute_mask
        )
        selected_hidden = token_hidden[reconstruction_mask]
        return AttributeEncoderOutput(
            embedding=embedding,
            attr_logits=selected_hidden.new_empty(
                (0, self.config.attribute_vocab_size)
            ),
            token_hidden=selected_hidden,
            sparse_reconstruction=True,
        )


def masked_attribute_loss(
    output: AttributeEncoderOutput,
    target_token_ids: Tensor,
    masked_token_mask: Tensor,
    decoder: Optional[nn.Module] = None,
    decoder_batch_size: int = 256,
) -> Tensor:
    """Cross entropy evaluated only at deliberately masked token positions."""

    if target_token_ids.ndim != 2 or target_token_ids.dtype != torch.long:
        raise TypeError("target_token_ids must be torch.long with shape [B, L]")
    if masked_token_mask.shape != target_token_ids.shape:
        raise ValueError("masked_token_mask and target_token_ids must have identical shape")
    if masked_token_mask.dtype != torch.bool:
        raise TypeError("masked_token_mask must be boolean")
    if decoder_batch_size <= 0:
        raise ValueError("decoder_batch_size must be positive")
    if output.sparse_reconstruction:
        selected_targets = target_token_ids[masked_token_mask]
        if int(output.token_hidden.shape[0]) != int(selected_targets.numel()):
            raise ValueError("sparse hidden states and masked targets do not align")
        if not selected_targets.numel():
            return output.embedding.sum() * 0.0
        if decoder is None:
            raise ValueError("sparse reconstruction requires an attribute decoder")
        losses = []
        def decode_loss(hidden: Tensor, target: Tensor) -> Tensor:
            return functional.cross_entropy(
                decoder(hidden), target, reduction="sum"
            )
        for start in range(0, int(selected_targets.numel()), decoder_batch_size):
            end = min(start + decoder_batch_size, int(selected_targets.numel()))
            hidden = output.token_hidden[start:end]
            target = selected_targets[start:end]
            losses.append(
                checkpoint(decode_loss, hidden, target)
                if torch.is_grad_enabled() and hidden.requires_grad
                else decode_loss(hidden, target)
            )
        return torch.stack(losses).sum() / float(selected_targets.numel())
    if output.attr_logits.shape[:2] != target_token_ids.shape:
        raise ValueError("attribute logits and token targets have incompatible shapes")
    if not masked_token_mask.any().item():
        return output.attr_logits.sum() * 0.0
    return functional.cross_entropy(
        output.attr_logits[masked_token_mask],
        target_token_ids[masked_token_mask],
    )
