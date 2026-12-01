"""Directional relation-routed graph masked autoencoder (DRR-GMAE).

The original structural branch used two purely local GAT layers.  DRR-GMAE
keeps edge types as the only edge input but adds three safeguards for traffic
and provenance graphs: separate incoming/outgoing channels, a relation router
that suppresses noisy relation messages, and a node-wise multi-scale router
over the initial and propagated states.  Joint masked node-role and edge-type
prediction supplies self-supervision without using anomaly labels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as functional
from torch import Tensor, nn
from torch_geometric.utils import softmax


@dataclass(frozen=True)
class DRRGMAEConfig:
    num_node_types: int
    num_event_types: int
    hidden_dim: int = 128
    output_dim: int = 128
    node_type_embedding_dim: int = 64
    edge_type_embedding_dim: int = 48
    heads: int = 4
    layers: int = 3
    dropout: float = 0.1
    bidirectional: bool = True
    relation_router: bool = True
    multiscale_router: bool = True

    def __post_init__(self) -> None:
        values = (
            self.num_node_types,
            self.num_event_types,
            self.hidden_dim,
            self.output_dim,
            self.node_type_embedding_dim,
            self.edge_type_embedding_dim,
            self.heads,
            self.layers,
        )
        if any(value <= 0 for value in values):
            raise ValueError("DRR-GMAE dimensions and vocabulary sizes must be positive")
        if self.hidden_dim % self.heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if self.layers < 2:
            raise ValueError("DRR-GMAE needs at least two propagation scales")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class DRRGMAEOutput:
    embedding: Tensor
    node_type_logits: Tensor
    edge_type_logits: Tensor
    scale_weights: Tensor
    relation_gates: Tuple[Tensor, ...]
    incoming_attention: Tuple[Tensor, ...]
    outgoing_attention: Tuple[Tensor, ...]


class DirectionalRelationRouterLayer(nn.Module):
    """Edge-aware attention with distinct incoming and outgoing semantics."""

    def __init__(
        self,
        dimension: int,
        edge_dim: int,
        heads: int,
        dropout: float,
        bidirectional: bool = True,
        relation_router: bool = True,
    ) -> None:
        super().__init__()
        if dimension % heads:
            raise ValueError("dimension must be divisible by heads")
        self.dimension = int(dimension)
        self.heads = int(heads)
        self.head_dim = self.dimension // self.heads
        self.dropout = float(dropout)
        self.bidirectional = bool(bidirectional)
        self.use_relation_router = bool(relation_router)

        self.in_query = nn.Linear(dimension, dimension, bias=False)
        self.in_key = nn.Linear(dimension, dimension, bias=False)
        self.in_value = nn.Linear(dimension, dimension, bias=False)
        self.out_query = nn.Linear(dimension, dimension, bias=False)
        self.out_key = nn.Linear(dimension, dimension, bias=False)
        self.out_value = nn.Linear(dimension, dimension, bias=False)
        self.in_edge_key = nn.Linear(edge_dim, dimension, bias=False)
        self.in_edge_value = nn.Linear(edge_dim, dimension, bias=False)
        self.out_edge_key = nn.Linear(edge_dim, dimension, bias=False)
        self.out_edge_value = nn.Linear(edge_dim, dimension, bias=False)
        self.relation_router = nn.Sequential(
            nn.Linear(edge_dim, edge_dim),
            nn.GELU(),
            nn.Linear(edge_dim, 2 * heads),
        )
        self.direction_fusion = nn.Linear(2 * dimension, dimension)
        self.residual_gate = nn.Linear(3 * dimension, dimension)
        self.initial_logit = nn.Parameter(torch.full((dimension,), -1.5))
        self.normalization = nn.LayerNorm(dimension)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.normalization.reset_parameters()
        with torch.no_grad():
            self.initial_logit.fill_(-1.5)

    def _aggregate(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        edge_key: Tensor,
        edge_value: Tensor,
        source: Tensor,
        target: Tensor,
        router: Tensor,
        node_count: int,
    ) -> Tuple[Tensor, Tensor]:
        if not source.numel():
            empty_attention = value.new_empty((0, self.heads))
            return value.new_zeros((node_count, self.dimension)), empty_attention
        scores = (
            query[target] * (key[source] + edge_key)
        ).sum(dim=-1) / math.sqrt(self.head_dim)
        # Add log gate before softmax so relation reliability changes the
        # competition between edges rather than merely rescaling its result.
        scores = scores + torch.log(router.clamp_min(1.0e-6))
        attention = softmax(scores, target, num_nodes=node_count)
        attention = functional.dropout(
            attention, p=self.dropout, training=self.training
        )
        attention = attention.to(dtype=value.dtype)
        router = router.to(dtype=value.dtype)
        messages = attention.unsqueeze(-1) * router.unsqueeze(-1) * (
            value[source] + edge_value
        )
        aggregated = value.new_zeros((node_count, self.heads, self.head_dim))
        aggregated.index_add_(0, target, messages)
        return aggregated.reshape(node_count, self.dimension), attention

    def forward(
        self,
        node_state: Tensor,
        initial_state: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        node_count = int(node_state.shape[0])
        source, destination = edge_index[0], edge_index[1]
        shape = (node_count, self.heads, self.head_dim)
        in_query = self.in_query(node_state).view(shape)
        in_key = self.in_key(node_state).view(shape)
        in_value = self.in_value(node_state).view(shape)
        out_query = self.out_query(node_state).view(shape)
        out_key = self.out_key(node_state).view(shape)
        out_value = self.out_value(node_state).view(shape)
        edge_shape = (-1, self.heads, self.head_dim)
        in_edge_key = self.in_edge_key(edge_features).view(edge_shape)
        in_edge_value = self.in_edge_value(edge_features).view(edge_shape)
        out_edge_key = self.out_edge_key(edge_features).view(edge_shape)
        out_edge_value = self.out_edge_value(edge_features).view(edge_shape)
        if self.use_relation_router:
            route = torch.sigmoid(self.relation_router(edge_features)).view(
                -1, 2, self.heads
            )
        else:
            route = edge_features.new_ones(
                (int(edge_features.shape[0]), 2, self.heads)
            )

        incoming, attention_in = self._aggregate(
            in_query,
            in_key,
            in_value,
            in_edge_key,
            in_edge_value,
            source,
            destination,
            route[:, 0],
            node_count,
        )
        if self.bidirectional:
            outgoing, attention_out = self._aggregate(
                out_query,
                out_key,
                out_value,
                out_edge_key,
                out_edge_value,
                destination,
                source,
                route[:, 1],
                node_count,
            )
        else:
            outgoing = node_state.new_zeros((node_count, self.dimension))
            attention_out = node_state.new_zeros((int(source.numel()), self.heads))
        propagated = self.direction_fusion(torch.cat((incoming, outgoing), dim=-1))
        residual_gate = torch.sigmoid(
            self.residual_gate(torch.cat((propagated, node_state, initial_state), dim=-1))
        )
        candidate = residual_gate * propagated + (1.0 - residual_gate) * node_state
        initial_weight = 0.5 * torch.sigmoid(self.initial_logit).view(1, -1)
        output = self.normalization(
            (1.0 - initial_weight) * candidate + initial_weight * initial_state
        )
        return output, route, attention_in, attention_out


class DRRGMAE(nn.Module):
    """Multi-scale structural encoder with dual masked reconstruction heads."""

    def __init__(self, config: DRRGMAEConfig) -> None:
        super().__init__()
        self.config = config
        self.node_type_embedding = nn.Embedding(
            config.num_node_types, config.node_type_embedding_dim
        )
        self.node_projection = nn.Linear(
            config.node_type_embedding_dim, config.hidden_dim
        )
        self.edge_type_embedding = nn.Embedding(
            config.num_event_types, config.edge_type_embedding_dim
        )
        self.masked_node_embedding = nn.Parameter(
            torch.empty(config.node_type_embedding_dim)
        )
        self.masked_edge_embedding = nn.Parameter(
            torch.empty(config.edge_type_embedding_dim)
        )
        self.layers = nn.ModuleList(
            [
                DirectionalRelationRouterLayer(
                    dimension=config.hidden_dim,
                    edge_dim=config.edge_type_embedding_dim,
                    heads=config.heads,
                    dropout=config.dropout,
                    bidirectional=config.bidirectional,
                    relation_router=config.relation_router,
                )
                for _ in range(config.layers)
            ]
        )
        self.scale_score = nn.Sequential(
            nn.Linear(config.hidden_dim + config.edge_type_embedding_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, 1),
        )
        self.output_projection = nn.Sequential(
            nn.Linear(config.hidden_dim, config.output_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.LayerNorm(config.output_dim),
        )
        self.node_type_decoder = nn.Linear(config.output_dim, config.num_node_types)
        self.edge_type_decoder = nn.Sequential(
            nn.Linear(4 * config.output_dim, 2 * config.output_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(2 * config.output_dim, config.num_event_types),
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(config.dropout)
        nn.init.normal_(self.masked_node_embedding, std=0.02)
        nn.init.normal_(self.masked_edge_embedding, std=0.02)

    @staticmethod
    def _validate_mask(mask: Optional[Tensor], size: int, device: torch.device) -> Tensor:
        if mask is None:
            return torch.zeros(size, dtype=torch.bool, device=device)
        if mask.dtype != torch.bool or tuple(mask.shape) != (size,):
            raise TypeError("reconstruction masks must be boolean with shape [size]")
        return mask

    @staticmethod
    def _incident_context(
        edge_index: Tensor, edge_features: Tensor, node_count: int
    ) -> Tensor:
        context = edge_features.new_zeros((node_count, edge_features.shape[-1]))
        count = edge_features.new_zeros((node_count, 1))
        if edge_features.numel():
            endpoints = torch.cat((edge_index[0], edge_index[1]), dim=0)
            doubled = torch.cat((edge_features, edge_features), dim=0)
            context.index_add_(0, endpoints, doubled)
            count.index_add_(
                0, endpoints, edge_features.new_ones((int(endpoints.numel()), 1))
            )
        return context / count.clamp_min(1.0)

    def forward(
        self,
        node_type: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        masked_node_mask: Optional[Tensor] = None,
        masked_edge_mask: Optional[Tensor] = None,
    ) -> DRRGMAEOutput:
        if node_type.ndim != 1 or node_type.dtype != torch.long:
            raise TypeError("node_type must be torch.long with shape [N]")
        if edge_index.ndim != 2 or tuple(edge_index.shape[:1]) != (2,):
            raise ValueError("edge_index must have shape [2, E]")
        if edge_index.dtype != torch.long:
            raise TypeError("edge_index must be torch.long")
        if edge_type.ndim != 1 or edge_type.dtype != torch.long:
            raise TypeError("edge_type must be torch.long with shape [E]")
        if int(edge_index.shape[1]) != int(edge_type.numel()):
            raise ValueError("edge_index and edge_type sizes differ")
        node_mask = self._validate_mask(
            masked_node_mask, int(node_type.numel()), node_type.device
        )
        edge_mask = self._validate_mask(
            masked_edge_mask, int(edge_type.numel()), edge_type.device
        )

        node_features = self.node_type_embedding(node_type)
        if node_mask.any().item():
            node_features = torch.where(
                node_mask.unsqueeze(-1),
                self.masked_node_embedding.view(1, -1),
                node_features,
            )
        initial = self.node_projection(node_features)
        edge_features = self.edge_type_embedding(edge_type)
        if edge_mask.any().item():
            edge_features = torch.where(
                edge_mask.unsqueeze(-1),
                self.masked_edge_embedding.view(1, -1),
                edge_features,
            )
        relation_context = self._incident_context(
            edge_index, edge_features, int(node_type.numel())
        )

        states = [initial]
        relation_gates = []
        incoming_attention = []
        outgoing_attention = []
        hidden = initial
        for layer in self.layers:
            hidden, route, attention_in, attention_out = layer(
                hidden, initial, edge_index, edge_features
            )
            hidden = self.dropout(self.activation(hidden))
            states.append(hidden)
            relation_gates.append(route)
            incoming_attention.append(attention_in)
            outgoing_attention.append(attention_out)

        state_stack = torch.stack(states, dim=1)
        expanded_context = relation_context.unsqueeze(1).expand(
            -1, len(states), -1
        )
        scale_logits = self.scale_score(
            torch.cat((state_stack, expanded_context), dim=-1)
        ).squeeze(-1)
        if self.config.multiscale_router:
            scale_weights = torch.softmax(scale_logits, dim=1)
        else:
            scale_weights = torch.zeros_like(scale_logits)
            scale_weights[:, -1] = 1.0
        mixed = (state_stack * scale_weights.unsqueeze(-1)).sum(dim=1)
        embedding = self.output_projection(mixed)
        node_logits = self.node_type_decoder(embedding)
        source_embedding = embedding.index_select(0, edge_index[0])
        destination_embedding = embedding.index_select(0, edge_index[1])
        edge_readout = torch.cat(
            (
                source_embedding,
                destination_embedding,
                torch.abs(source_embedding - destination_embedding),
                source_embedding * destination_embedding,
            ),
            dim=-1,
        )
        edge_logits = self.edge_type_decoder(edge_readout)
        return DRRGMAEOutput(
            embedding=embedding,
            node_type_logits=node_logits,
            edge_type_logits=edge_logits,
            scale_weights=scale_weights,
            relation_gates=tuple(relation_gates),
            incoming_attention=tuple(incoming_attention),
            outgoing_attention=tuple(outgoing_attention),
        )


def drr_gmae_reconstruction_loss(
    output: DRRGMAEOutput,
    node_type: Tensor,
    edge_type: Tensor,
    masked_node_mask: Tensor,
    masked_edge_mask: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Return masked node-role and masked relation cross-entropy losses."""

    if masked_node_mask.dtype != torch.bool or masked_node_mask.shape != node_type.shape:
        raise TypeError("masked_node_mask must align with node_type")
    if masked_edge_mask.dtype != torch.bool or masked_edge_mask.shape != edge_type.shape:
        raise TypeError("masked_edge_mask must align with edge_type")
    node_loss = output.node_type_logits.sum() * 0.0
    edge_loss = output.edge_type_logits.sum() * 0.0
    if masked_node_mask.any().item():
        node_loss = functional.cross_entropy(
            output.node_type_logits[masked_node_mask], node_type[masked_node_mask]
        )
    if masked_edge_mask.any().item():
        edge_loss = functional.cross_entropy(
            output.edge_type_logits[masked_edge_mask], edge_type[masked_edge_mask]
        )
    return node_loss, edge_loss
