"""Causal-temporal encoder with persistent TGN-style node memory.

For each timestamp group this module first predicts the edge type from the
pre-event state. Only afterwards is the observed edge type embedded into the
messages that update node memory. This ordering prevents target leakage in the
auxiliary edge-type objective.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as functional
from torch import Tensor, nn


@dataclass(frozen=True)
class CausalTGNConfig:
    num_node_types: int
    num_event_types: int
    memory_dim: int = 256
    message_dim: int = 256
    time_dim: int = 64
    event_type_embedding_dim: int = 64
    output_dim: int = 256
    dropout: float = 0.1
    log_time_delta: bool = True
    simultaneous_aggregator: str = "mean"

    def __post_init__(self) -> None:
        positive = (
            self.num_node_types,
            self.num_event_types,
            self.memory_dim,
            self.message_dim,
            self.time_dim,
            self.event_type_embedding_dim,
            self.output_dim,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("all dimensions and vocabulary sizes must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.simultaneous_aggregator != "mean":
            raise ValueError("only permutation-invariant mean aggregation is supported")


@dataclass(frozen=True)
class TGNState:
    """Global temporal memory that can be snapshotted without model mutation."""

    memory: Tensor
    last_update: Tensor

    def __post_init__(self) -> None:
        if self.memory.ndim != 2:
            raise ValueError("memory must have shape [N_global, D]")
        if self.last_update.ndim != 1:
            raise ValueError("last_update must have shape [N_global]")
        if int(self.memory.shape[0]) != int(self.last_update.shape[0]):
            raise ValueError("memory and last_update capacities differ")
        if not self.last_update.is_floating_point():
            raise TypeError("last_update must be floating point")

    @property
    def capacity(self) -> int:
        return int(self.memory.shape[0])

    @property
    def memory_dim(self) -> int:
        return int(self.memory.shape[1])

    def clone(self, detach: bool = False) -> "TGNState":
        memory = self.memory.detach() if detach else self.memory
        last_update = self.last_update.detach() if detach else self.last_update
        return TGNState(memory=memory.clone(), last_update=last_update.clone())

    def detached(self) -> "TGNState":
        return self.clone(detach=True)

    def to(self, device: torch.device) -> "TGNState":
        return TGNState(
            memory=self.memory.to(device=device),
            last_update=self.last_update.to(device=device),
        )


@dataclass(frozen=True)
class CausalTGNOutput:
    embedding: Tensor
    edge_type_logits: Tensor
    state: TGNState
    output_node_ids: Tensor


class TimeEncoder(nn.Module):
    """Learnable cosine encoding of elapsed time."""

    def __init__(self, output_dim: int, log_time_delta: bool = True) -> None:
        super().__init__()
        self.output_dim = int(output_dim)
        self.log_time_delta = bool(log_time_delta)
        self.projection = nn.Linear(1, output_dim)
        frequencies = 1.0 / (10.0 ** torch.linspace(0, 9, output_dim))
        with torch.no_grad():
            self.projection.weight.copy_(frequencies.view(-1, 1))
            self.projection.bias.zero_()

    def forward(self, delta: Tensor) -> Tensor:
        if delta.ndim != 1:
            raise ValueError("time delta must have shape [B]")
        value = delta.to(dtype=self.projection.weight.dtype).clamp_min(0.0)
        if self.log_time_delta:
            value = torch.log1p(value)
        return torch.cos(self.projection(value.unsqueeze(-1)))


class CausalTGN(nn.Module):
    """Event-stream encoder with functional, dynamically growing memory."""

    def __init__(self, config: CausalTGNConfig) -> None:
        super().__init__()
        self.config = config
        self.node_type_embedding = nn.Embedding(
            config.num_node_types, config.memory_dim
        )
        self.event_type_embedding = nn.Embedding(
            config.num_event_types, config.event_type_embedding_dim
        )
        self.state_normalization = nn.LayerNorm(config.memory_dim)
        self.time_encoder = TimeEncoder(config.time_dim, config.log_time_delta)

        message_input_dim = (
            2 * config.memory_dim
            + config.event_type_embedding_dim
            + config.time_dim
        )
        self.source_message = self._make_mlp(
            message_input_dim, config.message_dim, config.message_dim
        )
        self.destination_message = self._make_mlp(
            message_input_dim, config.message_dim, config.message_dim
        )
        self.memory_updater = nn.GRUCell(config.message_dim, config.memory_dim)

        prediction_input_dim = 2 * config.memory_dim + 2 * config.time_dim
        self.edge_type_predictor = self._make_mlp(
            prediction_input_dim, config.memory_dim, config.num_event_types
        )
        self.output_projection = nn.Sequential(
            nn.Linear(config.memory_dim, config.output_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.LayerNorm(config.output_dim),
        )

    def _make_mlp(self, input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def initial_state(
        self,
        capacity: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> TGNState:
        if capacity < 0:
            raise ValueError("capacity cannot be negative")
        reference = next(self.parameters())
        state_device = reference.device if device is None else device
        state_dtype = reference.dtype if dtype is None else dtype
        return TGNState(
            memory=torch.zeros(
                (capacity, self.config.memory_dim),
                device=state_device,
                dtype=state_dtype,
            ),
            last_update=torch.full(
                (capacity,),
                float("nan"),
                device=state_device,
                dtype=torch.float64,
            ),
        )

    def _ensure_capacity(self, state: TGNState, capacity: int) -> TGNState:
        if state.memory_dim != self.config.memory_dim:
            raise ValueError("state memory dimension does not match model config")
        if state.capacity >= capacity:
            return state
        extra = capacity - state.capacity
        memory_padding = state.memory.new_zeros((extra, self.config.memory_dim))
        time_padding = state.last_update.new_full((extra,), float("nan"))
        return TGNState(
            memory=torch.cat((state.memory, memory_padding), dim=0),
            last_update=torch.cat((state.last_update, time_padding), dim=0),
        )

    @staticmethod
    def _time_delta(timestamp: Tensor, last_update: Tensor) -> Tensor:
        delta = timestamp.to(dtype=last_update.dtype) - last_update
        return torch.where(torch.isnan(last_update), torch.zeros_like(delta), delta)

    def _endpoint_embedding(
        self, memory: Tensor, node_ids: Tensor, node_type: Tensor
    ) -> Tensor:
        return self.state_normalization(
            memory.index_select(0, node_ids) + self.node_type_embedding(node_type)
        )

    @staticmethod
    def _validate_event_inputs(
        src: Tensor,
        dst: Tensor,
        src_type: Tensor,
        dst_type: Tensor,
        edge_type: Tensor,
        timestamp: Tensor,
        output_node_ids: Tensor,
    ) -> None:
        tensors = (src, dst, src_type, dst_type, edge_type, timestamp)
        if any(tensor.ndim != 1 for tensor in tensors):
            raise ValueError("all event tensors must have shape [E]")
        event_count = int(src.numel())
        if any(int(tensor.numel()) != event_count for tensor in tensors[1:]):
            raise ValueError("all event tensors must have the same length")
        for name, tensor in (
            ("src", src),
            ("dst", dst),
            ("src_type", src_type),
            ("dst_type", dst_type),
            ("edge_type", edge_type),
            ("output_node_ids", output_node_ids),
        ):
            if tensor.dtype != torch.long:
                raise TypeError("%s must be torch.long" % name)
            if tensor.numel() and torch.any(tensor < 0).item():
                raise ValueError("%s cannot contain negative IDs" % name)
        if not timestamp.is_floating_point():
            raise TypeError("timestamp must be floating point")
        if timestamp.numel() and not torch.isfinite(timestamp).all().item():
            raise ValueError("timestamp must be finite")
        if event_count > 1 and torch.any(timestamp[1:] < timestamp[:-1]).item():
            raise ValueError("events must be sorted chronologically")

    def forward(
        self,
        src: Tensor,
        dst: Tensor,
        src_type: Tensor,
        dst_type: Tensor,
        edge_type: Tensor,
        timestamp: Tensor,
        output_node_ids: Tensor,
        state: Optional[TGNState] = None,
    ) -> CausalTGNOutput:
        self._validate_event_inputs(
            src, dst, src_type, dst_type, edge_type, timestamp, output_node_ids
        )
        all_ids = torch.cat((src, dst, output_node_ids), dim=0)
        required_capacity = int(all_ids.max().item()) + 1 if all_ids.numel() else 0
        if state is None:
            current_state = self.initial_state(
                required_capacity, device=src.device
            )
        else:
            if state.memory.device != src.device or state.last_update.device != src.device:
                raise ValueError("state and event tensors must be on the same device")
            current_state = self._ensure_capacity(state, required_capacity)

        memory = current_state.memory
        last_update = current_state.last_update
        logits_by_group = []
        event_count = int(src.numel())
        boundaries = [0]
        timestamp_values = timestamp.detach().cpu().tolist()
        for index in range(1, event_count):
            if timestamp_values[index] != timestamp_values[index - 1]:
                boundaries.append(index)
        if event_count:
            boundaries.append(event_count)

        for boundary_index in range(len(boundaries) - 1):
            start = boundaries[boundary_index]
            end = boundaries[boundary_index + 1]
            group_src = src[start:end]
            group_dst = dst[start:end]
            group_src_type = src_type[start:end]
            group_dst_type = dst_type[start:end]
            group_edge_type = edge_type[start:end]
            group_timestamp = timestamp[start:end]

            src_last = last_update.index_select(0, group_src)
            dst_last = last_update.index_select(0, group_dst)
            if (
                torch.any((~torch.isnan(src_last)) & (src_last > group_timestamp)).item()
                or torch.any((~torch.isnan(dst_last)) & (dst_last > group_timestamp)).item()
            ):
                raise ValueError("event timestamp precedes stored node memory")

            src_embedding = self._endpoint_embedding(
                memory, group_src, group_src_type
            )
            dst_embedding = self._endpoint_embedding(
                memory, group_dst, group_dst_type
            )
            src_delta = self._time_delta(group_timestamp, src_last)
            dst_delta = self._time_delta(group_timestamp, dst_last)
            src_time = self.time_encoder(src_delta)
            dst_time = self.time_encoder(dst_delta)

            # The true group_edge_type is intentionally absent from this head.
            prediction_input = torch.cat(
                (src_embedding, dst_embedding, src_time, dst_time), dim=-1
            )
            logits_by_group.append(self.edge_type_predictor(prediction_input))

            event_embedding = self.event_type_embedding(group_edge_type)
            source_input = torch.cat(
                (src_embedding, dst_embedding, event_embedding, src_time), dim=-1
            )
            destination_input = torch.cat(
                (dst_embedding, src_embedding, event_embedding, dst_time), dim=-1
            )
            source_messages = self.source_message(source_input)
            destination_messages = self.destination_message(destination_input)
            target_nodes = torch.cat((group_src, group_dst), dim=0)
            messages = torch.cat((source_messages, destination_messages), dim=0)

            unique_nodes, inverse = torch.unique(
                target_nodes, sorted=True, return_inverse=True
            )
            aggregated = messages.new_zeros(
                (int(unique_nodes.numel()), self.config.message_dim)
            )
            aggregated.index_add_(0, inverse, messages)
            counts = messages.new_zeros((int(unique_nodes.numel()), 1))
            counts.index_add_(
                0,
                inverse,
                messages.new_ones((int(messages.shape[0]), 1)),
            )
            aggregated = aggregated / counts.clamp_min(1.0)

            previous_memory = memory.index_select(0, unique_nodes)
            updated_memory = self.memory_updater(aggregated, previous_memory)
            memory = memory.index_copy(0, unique_nodes, updated_memory)
            update_times = last_update.new_full(
                (int(unique_nodes.numel()),), float(group_timestamp[0].item())
            )
            last_update = last_update.index_copy(0, unique_nodes, update_times)

        if logits_by_group:
            edge_type_logits = torch.cat(logits_by_group, dim=0)
        else:
            edge_type_logits = memory.new_empty(
                (0, self.config.num_event_types)
            )
        raw_output = memory.index_select(0, output_node_ids)
        embedding = self.output_projection(raw_output)
        return CausalTGNOutput(
            embedding=embedding,
            edge_type_logits=edge_type_logits,
            state=TGNState(memory=memory, last_update=last_update),
            output_node_ids=output_node_ids,
        )


def inverse_sqrt_class_weights(
    target_edge_type: Tensor,
    num_event_types: int,
    epsilon: float = 1.0e-6,
) -> Tensor:
    """Compute mean-one inverse-sqrt weights from available edge labels."""

    if target_edge_type.ndim != 1 or target_edge_type.dtype != torch.long:
        raise TypeError("target_edge_type must be torch.long with shape [E]")
    valid = target_edge_type >= 0
    if not valid.any().item():
        return torch.ones(
            num_event_types, device=target_edge_type.device, dtype=torch.float32
        )
    counts = torch.bincount(
        target_edge_type[valid], minlength=num_event_types
    ).to(dtype=torch.float32)
    observed = counts > 0
    weights = torch.zeros_like(counts)
    weights[observed] = torch.rsqrt(counts[observed] + epsilon)
    weights[observed] = weights[observed] / weights[observed].mean().clamp_min(epsilon)
    return weights


def weighted_edge_type_loss(
    output: CausalTGNOutput,
    target_edge_type: Tensor,
    class_weights: Optional[Tensor] = None,
) -> Tensor:
    """Weighted cross entropy for pre-update event-type predictions."""

    if target_edge_type.ndim != 1 or target_edge_type.dtype != torch.long:
        raise TypeError("target_edge_type must be torch.long with shape [E]")
    if int(output.edge_type_logits.shape[0]) != int(target_edge_type.shape[0]):
        raise ValueError("edge logits and targets have incompatible shapes")
    valid = target_edge_type >= 0
    if not valid.any().item():
        return output.edge_type_logits.sum() * 0.0
    if class_weights is not None:
        class_weights = class_weights.to(
            device=output.edge_type_logits.device,
            dtype=output.edge_type_logits.dtype,
        )
    return functional.cross_entropy(
        output.edge_type_logits[valid],
        target_edge_type[valid],
        weight=class_weights,
    )
