"""Type-only, edge-aware structural encoder for GatedProv."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as functional
from torch import Tensor, nn
from torch_geometric.utils import softmax


@dataclass(frozen=True)
class StructuralEncoderConfig:
    num_node_types: int
    num_event_types: int
    node_type_embedding_dim: int = 64
    edge_type_embedding_dim: int = 64
    hidden_dim: int = 256
    output_dim: int = 256
    heads: int = 4
    layers: int = 2
    dropout: float = 0.1
    add_self_loops: bool = True

    def __post_init__(self) -> None:
        if self.num_node_types <= 0 or self.num_event_types <= 0:
            raise ValueError("type vocabulary sizes must be positive")
        if self.layers != 2:
            raise ValueError("GatedProv structural encoder requires exactly two layers")
        if self.hidden_dim % self.heads != 0 or self.output_dim % self.heads != 0:
            raise ValueError("hidden_dim and output_dim must be divisible by heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class StructuralEncoderOutput:
    embedding: Tensor
    node_type_logits: Tensor
    attention: Tuple[Tensor, Tensor]


class EdgeAwareGATLayer(nn.Module):
    """Directed multi-head graph attention with event-type edge features."""

    def __init__(
        self,
        input_dim: int,
        edge_dim: int,
        output_dim: int,
        heads: int,
        dropout: float,
        add_self_loops: bool,
    ) -> None:
        super().__init__()
        if output_dim % heads != 0:
            raise ValueError("output_dim must be divisible by heads")
        self.output_dim = output_dim
        self.heads = heads
        self.head_dim = output_dim // heads
        self.dropout = float(dropout)
        self.add_self_loops = bool(add_self_loops)

        self.query = nn.Linear(input_dim, output_dim, bias=False)
        self.key = nn.Linear(input_dim, output_dim, bias=False)
        self.value = nn.Linear(input_dim, output_dim, bias=False)
        self.edge_key = nn.Linear(edge_dim, output_dim, bias=False)
        self.edge_value = nn.Linear(edge_dim, output_dim, bias=False)
        self.attention_vector = nn.Parameter(torch.empty(heads, self.head_dim))
        self.self_edge = nn.Parameter(torch.zeros(edge_dim))
        self.residual = (
            nn.Identity() if input_dim == output_dim else nn.Linear(input_dim, output_dim)
        )
        self.normalization = nn.LayerNorm(output_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in (
            self.query,
            self.key,
            self.value,
            self.edge_key,
            self.edge_value,
        ):
            nn.init.xavier_uniform_(module.weight)
        if isinstance(self.residual, nn.Linear):
            nn.init.xavier_uniform_(self.residual.weight)
            if self.residual.bias is not None:
                nn.init.zeros_(self.residual.bias)
        nn.init.xavier_uniform_(self.attention_vector)
        nn.init.zeros_(self.self_edge)
        self.normalization.reset_parameters()

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        if node_features.ndim != 2:
            raise ValueError("node_features must have shape [N, D]")
        if edge_index.ndim != 2 or int(edge_index.shape[0]) != 2:
            raise ValueError("edge_index must have shape [2, E]")
        if edge_features.ndim != 2 or int(edge_features.shape[0]) != int(edge_index.shape[1]):
            raise ValueError("edge_features must have shape [E, D_e]")
        node_count = int(node_features.shape[0])
        source, destination = edge_index[0], edge_index[1]

        if self.add_self_loops and node_count:
            self_nodes = torch.arange(node_count, dtype=torch.long, device=edge_index.device)
            source = torch.cat((source, self_nodes), dim=0)
            destination = torch.cat((destination, self_nodes), dim=0)
            self_features = self.self_edge.unsqueeze(0).expand(node_count, -1)
            edge_features = torch.cat((edge_features, self_features), dim=0)

        query = self.query(node_features).view(node_count, self.heads, self.head_dim)
        key = self.key(node_features).view(node_count, self.heads, self.head_dim)
        value = self.value(node_features).view(node_count, self.heads, self.head_dim)
        edge_key = self.edge_key(edge_features).view(-1, self.heads, self.head_dim)
        edge_value = self.edge_value(edge_features).view(-1, self.heads, self.head_dim)

        if source.numel():
            score_features = query[destination] + key[source] + edge_key
            scores = functional.leaky_relu(
                (score_features * self.attention_vector).sum(dim=-1),
                negative_slope=0.2,
            )
            attention = softmax(scores, destination, num_nodes=node_count)
            attention = functional.dropout(
                attention, p=self.dropout, training=self.training
            )
            messages = attention.unsqueeze(-1) * (value[source] + edge_value)
            aggregated = node_features.new_zeros(
                (node_count, self.heads, self.head_dim)
            )
            aggregated.index_add_(0, destination, messages)
        else:
            attention = node_features.new_empty((0, self.heads))
            aggregated = node_features.new_zeros(
                (node_count, self.heads, self.head_dim)
            )

        output = aggregated.reshape(node_count, self.output_dim)
        output = self.normalization(output + self.residual(node_features))
        return output, attention


class StructuralEncoder(nn.Module):
    """Two-layer GAT that consumes only node and event types."""

    def __init__(self, config: StructuralEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.node_type_embedding = nn.Embedding(
            config.num_node_types, config.node_type_embedding_dim
        )
        self.masked_node_embedding = nn.Parameter(
            torch.empty(config.node_type_embedding_dim)
        )
        self.event_type_embedding = nn.Embedding(
            config.num_event_types, config.edge_type_embedding_dim
        )
        self.layer_one = EdgeAwareGATLayer(
            input_dim=config.node_type_embedding_dim,
            edge_dim=config.edge_type_embedding_dim,
            output_dim=config.hidden_dim,
            heads=config.heads,
            dropout=config.dropout,
            add_self_loops=config.add_self_loops,
        )
        self.layer_two = EdgeAwareGATLayer(
            input_dim=config.hidden_dim,
            edge_dim=config.edge_type_embedding_dim,
            output_dim=config.output_dim,
            heads=config.heads,
            dropout=config.dropout,
            add_self_loops=config.add_self_loops,
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(config.dropout)
        self.node_type_decoder = nn.Linear(config.output_dim, config.num_node_types)
        nn.init.normal_(self.masked_node_embedding, std=0.02)

    def forward(
        self,
        node_type: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        masked_node_mask: Optional[Tensor] = None,
    ) -> StructuralEncoderOutput:
        if node_type.ndim != 1 or node_type.dtype != torch.long:
            raise TypeError("node_type must be a torch.long tensor with shape [N]")
        if edge_type.ndim != 1 or edge_type.dtype != torch.long:
            raise TypeError("edge_type must be a torch.long tensor with shape [E]")
        if edge_index.dtype != torch.long:
            raise TypeError("edge_index must be torch.long")
        if int(edge_index.shape[1]) != int(edge_type.shape[0]):
            raise ValueError("edge_index and edge_type sizes differ")
        if masked_node_mask is None:
            masked_node_mask = torch.zeros_like(node_type, dtype=torch.bool)
        if masked_node_mask.shape != node_type.shape or masked_node_mask.dtype != torch.bool:
            raise TypeError("masked_node_mask must be boolean with shape [N]")

        node_features = self.node_type_embedding(node_type)
        if masked_node_mask.any().item():
            node_features = torch.where(
                masked_node_mask.unsqueeze(-1),
                self.masked_node_embedding.view(1, -1),
                node_features,
            )
        edge_features = self.event_type_embedding(edge_type)
        hidden, attention_one = self.layer_one(
            node_features, edge_index, edge_features
        )
        hidden = self.dropout(self.activation(hidden))
        embedding, attention_two = self.layer_two(
            hidden, edge_index, edge_features
        )
        logits = self.node_type_decoder(embedding)
        return StructuralEncoderOutput(
            embedding=embedding,
            node_type_logits=logits,
            attention=(attention_one, attention_two),
        )


def masked_node_type_loss(
    output: StructuralEncoderOutput,
    target_node_type: Tensor,
    masked_node_mask: Tensor,
) -> Tensor:
    """Cross entropy evaluated only on deliberately masked node types."""

    if target_node_type.ndim != 1 or target_node_type.dtype != torch.long:
        raise TypeError("target_node_type must be torch.long with shape [N]")
    if masked_node_mask.shape != target_node_type.shape or masked_node_mask.dtype != torch.bool:
        raise TypeError("masked_node_mask must be boolean with shape [N]")
    if not masked_node_mask.any().item():
        return output.node_type_logits.sum() * 0.0
    return functional.cross_entropy(
        output.node_type_logits[masked_node_mask],
        target_node_type[masked_node_mask],
    )
