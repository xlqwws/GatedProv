"""Dual-timescale hazard temporal graph network (DHT-TGN).

DHT-TGN addresses two common weaknesses of single-memory TGN encoders:
short bursts overwrite stable behavior, while fixed time encodings cannot
distinguish inactivity from genuinely surprising interactions.  It maintains
fast and slow memories, applies learned time-to-event decay, and routes each
message using its pre-event relation surprise.  Events are processed in
causal blocks for bounded GPU cost; every event representation is computed
strictly from memory preceding its block.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as functional
from torch import Tensor, nn
from torch_geometric.utils import scatter


@dataclass(frozen=True)
class DHTTGNConfig:
    num_node_types: int
    num_event_types: int
    edge_feature_dim: int
    memory_dim: int = 128
    message_dim: int = 128
    time_dim: int = 32
    event_type_embedding_dim: int = 32
    feature_embedding_dim: int = 64
    output_dim: int = 128
    block_size: int = 256
    bptt_blocks: int = 1
    time_scale: float = 1.0
    dropout: float = 0.1
    use_slow_memory: bool = True
    use_hazard_decay: bool = True
    use_surprise_gate: bool = True

    def __post_init__(self) -> None:
        values = (
            self.num_node_types,
            self.num_event_types,
            self.edge_feature_dim,
            self.memory_dim,
            self.message_dim,
            self.time_dim,
            self.event_type_embedding_dim,
            self.feature_embedding_dim,
            self.output_dim,
            self.block_size,
            self.bptt_blocks,
        )
        if any(value <= 0 for value in values):
            raise ValueError("DHT-TGN dimensions and vocabulary sizes must be positive")
        if self.time_dim % 2:
            raise ValueError("time_dim must be even for sine/cosine encoding")
        if self.bptt_blocks != 1:
            raise ValueError(
                "DHT-TGN currently uses one-step truncated temporal credit assignment"
            )
        if self.time_scale <= 0.0:
            raise ValueError("time_scale must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class DHTTGNState:
    fast_memory: Tensor
    slow_memory: Tensor
    last_update: Tensor

    def __post_init__(self) -> None:
        if self.fast_memory.ndim != 2 or self.slow_memory.ndim != 2:
            raise ValueError("fast and slow memory must have shape [N, D]")
        if self.fast_memory.shape != self.slow_memory.shape:
            raise ValueError("fast and slow memory shapes differ")
        if self.last_update.ndim != 1:
            raise ValueError("last_update must have shape [N]")
        if int(self.fast_memory.shape[0]) != int(self.last_update.numel()):
            raise ValueError("memory capacity and last_update differ")

    @property
    def capacity(self) -> int:
        return int(self.fast_memory.shape[0])

    def detached(self) -> "DHTTGNState":
        return DHTTGNState(
            fast_memory=self.fast_memory.detach(),
            slow_memory=self.slow_memory.detach(),
            last_update=self.last_update.detach(),
        )

    def clone(self, detach: bool = False) -> "DHTTGNState":
        source = self.detached() if detach else self
        return DHTTGNState(
            fast_memory=source.fast_memory.clone(),
            slow_memory=source.slow_memory.clone(),
            last_update=source.last_update.clone(),
        )


@dataclass(frozen=True)
class DHTTGNOutput:
    event_embedding: Tensor
    node_embedding: Tensor
    edge_type_logits: Tensor
    surprise: Tensor
    fast_update_gate: Tensor
    slow_update_gate: Tensor
    state: DHTTGNState
    output_node_ids: Tensor


class MultiScaleTimeEncoder(nn.Module):
    """Fourier features plus a logarithmic elapsed-time bucket."""

    def __init__(self, output_dim: int, time_scale: float) -> None:
        super().__init__()
        self.output_dim = int(output_dim)
        self.time_scale = float(time_scale)
        half = output_dim // 2
        self.register_buffer(
            "frequencies", 1.0 / (10.0 ** torch.linspace(0, 6, half))
        )
        self.bucket_embedding = nn.Embedding(32, output_dim)
        self.projection = nn.Linear(output_dim, output_dim)
        self.normalization = nn.LayerNorm(output_dim)

    def forward(self, delta: Tensor) -> Tensor:
        if delta.ndim != 1:
            raise ValueError("time delta must have shape [B]")
        scaled = delta.to(dtype=self.frequencies.dtype).clamp_min(0.0) / self.time_scale
        logarithmic = torch.log1p(scaled)
        phase = logarithmic.unsqueeze(-1) * self.frequencies.view(1, -1)
        fourier = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)
        bucket = torch.floor(torch.log2(scaled + 1.0)).to(dtype=torch.long)
        bucket = bucket.clamp(min=0, max=31)
        return self.normalization(
            self.projection(fourier) + self.bucket_embedding(bucket)
        )


class DHTTGN(nn.Module):
    """Causal blockwise TGN with fast/slow hazard-decayed memories."""

    def __init__(self, config: DHTTGNConfig) -> None:
        super().__init__()
        self.config = config
        self.node_type_embedding = nn.Embedding(
            config.num_node_types, config.memory_dim
        )
        self.event_type_embedding = nn.Embedding(
            config.num_event_types, config.event_type_embedding_dim
        )
        self.feature_normalization = nn.LayerNorm(config.edge_feature_dim)
        self.feature_encoder = nn.Sequential(
            nn.Linear(2 * config.edge_feature_dim, config.feature_embedding_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.time_encoder = MultiScaleTimeEncoder(config.time_dim, config.time_scale)
        self.memory_normalization = nn.LayerNorm(config.memory_dim)
        self.hazard_predictor = nn.Sequential(
            nn.Linear(3 * config.memory_dim, config.memory_dim),
            nn.GELU(),
            nn.Linear(config.memory_dim, 2),
        )

        prediction_dim = (
            4 * config.memory_dim
            + 2 * config.time_dim
            + config.feature_embedding_dim
        )
        self.edge_type_predictor = self._mlp(
            prediction_dim, 2 * config.memory_dim, config.num_event_types
        )
        event_input_dim = (
            prediction_dim + config.event_type_embedding_dim + 1
        )
        self.event_encoder = self._mlp(
            event_input_dim, 2 * config.memory_dim, config.output_dim
        )
        message_input_dim = (
            2 * config.memory_dim
            + config.event_type_embedding_dim
            + config.feature_embedding_dim
            + config.time_dim
            + 1
        )
        self.source_message = self._mlp(
            message_input_dim, config.message_dim, config.message_dim
        )
        self.destination_message = self._mlp(
            message_input_dim, config.message_dim, config.message_dim
        )
        self.fast_updater = nn.GRUCell(config.message_dim, config.memory_dim)
        self.slow_updater = nn.GRUCell(config.message_dim, config.memory_dim)
        self.fast_gate_bias = nn.Parameter(torch.tensor(-0.5))
        self.slow_gate_bias = nn.Parameter(torch.tensor(-2.0))
        self.node_output = nn.Sequential(
            nn.Linear(2 * config.memory_dim, config.output_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.LayerNorm(config.output_dim),
        )

    def _mlp(self, input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def _encode_features(self, edge_features: Tensor) -> Tensor:
        normalized = self.feature_normalization(edge_features)
        raw = edge_features.clamp(min=-10.0, max=10.0) / 5.0
        return self.feature_encoder(torch.cat((normalized, raw), dim=-1))

    def initial_state(
        self, capacity: int, device: Optional[torch.device] = None
    ) -> DHTTGNState:
        if capacity < 0:
            raise ValueError("capacity cannot be negative")
        reference = next(self.parameters())
        state_device = reference.device if device is None else device
        return DHTTGNState(
            fast_memory=torch.zeros(
                capacity, self.config.memory_dim,
                device=state_device, dtype=reference.dtype,
            ),
            slow_memory=torch.zeros(
                capacity, self.config.memory_dim,
                device=state_device, dtype=reference.dtype,
            ),
            last_update=torch.full(
                (capacity,), float("nan"), device=state_device, dtype=torch.float64
            ),
        )

    def _ensure_capacity(self, state: DHTTGNState, capacity: int) -> DHTTGNState:
        if state.capacity >= capacity:
            return state
        extra = capacity - state.capacity
        return DHTTGNState(
            fast_memory=torch.cat(
                (state.fast_memory, state.fast_memory.new_zeros(extra, self.config.memory_dim)),
                dim=0,
            ),
            slow_memory=torch.cat(
                (state.slow_memory, state.slow_memory.new_zeros(extra, self.config.memory_dim)),
                dim=0,
            ),
            last_update=torch.cat(
                (state.last_update, state.last_update.new_full((extra,), float("nan"))),
                dim=0,
            ),
        )

    @staticmethod
    def _delta(timestamp: Tensor, last_update: Tensor) -> Tensor:
        difference = timestamp.to(dtype=last_update.dtype) - last_update
        if torch.any((~torch.isnan(last_update)) & (difference < 0)).item():
            raise ValueError("event timestamp precedes stored temporal memory")
        return torch.where(torch.isnan(last_update), torch.zeros_like(difference), difference)

    def _decay_endpoint(
        self,
        fast_memory: Tensor,
        slow_memory: Tensor,
        last_update: Tensor,
        node_ids: Tensor,
        node_type: Tensor,
        timestamp: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        fast = fast_memory.index_select(0, node_ids)
        slow = slow_memory.index_select(0, node_ids)
        role = self.node_type_embedding(node_type)
        delta = self._delta(timestamp, last_update.index_select(0, node_ids))
        hazard_input = torch.cat(
            (self.memory_normalization(fast), self.memory_normalization(slow), role),
            dim=-1,
        )
        rates = functional.softplus(self.hazard_predictor(hazard_input)) + 1.0e-4
        if not self.config.use_hazard_decay:
            rates = torch.zeros_like(rates)
        elapsed = torch.log1p(
            delta.to(dtype=fast.dtype).clamp_min(0.0) / self.config.time_scale
        )
        fast = fast * torch.exp(-rates[:, :1] * elapsed.unsqueeze(-1))
        slow = slow * torch.exp(-rates[:, 1:] * elapsed.unsqueeze(-1))
        if not self.config.use_slow_memory:
            slow = torch.zeros_like(slow)
        return fast, slow, delta

    @staticmethod
    def _validate(
        src: Tensor,
        dst: Tensor,
        src_type: Tensor,
        dst_type: Tensor,
        edge_type: Tensor,
        timestamp: Tensor,
        edge_features: Tensor,
        output_node_ids: Tensor,
    ) -> None:
        event_count = int(src.numel())
        for name, value in (
            ("src", src), ("dst", dst), ("src_type", src_type),
            ("dst_type", dst_type), ("edge_type", edge_type),
        ):
            if value.ndim != 1 or value.dtype != torch.long:
                raise TypeError("%s must be torch.long with shape [E]" % name)
            if int(value.numel()) != event_count:
                raise ValueError("event inputs must align")
            if value.numel() and torch.any(value < 0).item():
                raise ValueError("%s cannot contain negative values" % name)
        if timestamp.ndim != 1 or int(timestamp.numel()) != event_count:
            raise ValueError("timestamp must have shape [E]")
        if not timestamp.is_floating_point():
            raise TypeError("timestamp must be floating point")
        if edge_features.ndim != 2 or int(edge_features.shape[0]) != event_count:
            raise ValueError("edge_features must have shape [E, F]")
        if output_node_ids.ndim != 1 or output_node_ids.dtype != torch.long:
            raise TypeError("output_node_ids must be torch.long with shape [N]")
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
        edge_features: Tensor,
        output_node_ids: Tensor,
        state: Optional[DHTTGNState] = None,
    ) -> DHTTGNOutput:
        self._validate(
            src, dst, src_type, dst_type, edge_type, timestamp,
            edge_features, output_node_ids,
        )
        all_ids = torch.cat((src, dst, output_node_ids), dim=0)
        capacity = int(all_ids.max().item()) + 1 if all_ids.numel() else 0
        if state is None:
            current = self.initial_state(capacity, device=src.device)
        else:
            if state.fast_memory.device != src.device:
                raise ValueError("state and events must be on the same device")
            current = self._ensure_capacity(state, capacity)
        fast_memory = current.fast_memory
        slow_memory = current.slow_memory
        last_update = current.last_update

        event_embeddings = []
        prediction_logits = []
        surprises = []
        fast_gates = []
        slow_gates = []
        event_count = int(src.numel())
        for block_index, start in enumerate(
            range(0, event_count, self.config.block_size)
        ):
            end = min(start + self.config.block_size, event_count)
            block_src = src[start:end]
            block_dst = dst[start:end]
            block_src_type = src_type[start:end]
            block_dst_type = dst_type[start:end]
            block_edge_type = edge_type[start:end]
            block_time = timestamp[start:end]
            feature_embedding = self._encode_features(edge_features[start:end])

            src_fast, src_slow, src_delta = self._decay_endpoint(
                fast_memory, slow_memory, last_update,
                block_src, block_src_type, block_time,
            )
            dst_fast, dst_slow, dst_delta = self._decay_endpoint(
                fast_memory, slow_memory, last_update,
                block_dst, block_dst_type, block_time,
            )
            src_time = self.time_encoder(src_delta)
            dst_time = self.time_encoder(dst_delta)
            prediction_input = torch.cat(
                (
                    src_fast, src_slow, dst_fast, dst_slow,
                    src_time, dst_time, feature_embedding,
                ),
                dim=-1,
            )
            edge_logits = self.edge_type_predictor(prediction_input)
            prediction_logits.append(edge_logits)
            observed_probability = torch.softmax(edge_logits.detach(), dim=-1).gather(
                1, block_edge_type.unsqueeze(-1)
            ).squeeze(-1)
            surprise = (1.0 - observed_probability).clamp(0.0, 1.0)
            if not self.config.use_surprise_gate:
                surprise = torch.full_like(surprise, 0.5)
            surprises.append(surprise)
            relation = self.event_type_embedding(block_edge_type)
            event_embeddings.append(
                self.event_encoder(
                    torch.cat(
                        (prediction_input, relation, surprise.unsqueeze(-1)), dim=-1
                    )
                )
            )

            src_state = self.memory_normalization(src_fast + src_slow)
            dst_state = self.memory_normalization(dst_fast + dst_slow)
            # One-step truncated temporal credit assignment: the current
            # event embedding above still trains the preceding block's memory
            # update, while the new update does not retain the entire history
            # of full-capacity index_copy operations.
            src_message_state = src_state.detach()
            dst_message_state = dst_state.detach()
            source_message = self.source_message(
                torch.cat(
                    (
                        src_message_state, dst_message_state, relation, feature_embedding,
                        src_time, surprise.unsqueeze(-1),
                    ),
                    dim=-1,
                )
            )
            destination_message = self.destination_message(
                torch.cat(
                    (
                        dst_message_state, src_message_state, relation, feature_embedding,
                        dst_time, surprise.unsqueeze(-1),
                    ),
                    dim=-1,
                )
            )
            target_nodes = torch.cat((block_src, block_dst), dim=0)
            messages = torch.cat((source_message, destination_message), dim=0)
            endpoint_surprise = torch.cat((surprise, surprise), dim=0)
            endpoint_time = torch.cat((block_time, block_time), dim=0)
            endpoint_type = torch.cat((block_src_type, block_dst_type), dim=0)
            unique_nodes, inverse = torch.unique(
                target_nodes, sorted=True, return_inverse=True
            )
            unique_count = int(unique_nodes.numel())
            aggregated = scatter(
                messages, inverse, dim=0, dim_size=unique_count, reduce="mean"
            )
            mean_surprise = scatter(
                endpoint_surprise, inverse, dim=0,
                dim_size=unique_count, reduce="mean",
            )
            update_time = scatter(
                endpoint_time, inverse, dim=0,
                dim_size=unique_count, reduce="max",
            )
            role_embedding = scatter(
                self.node_type_embedding(endpoint_type), inverse, dim=0,
                dim_size=unique_count, reduce="mean",
            )

            update_fast_base = fast_memory.detach()
            update_slow_base = slow_memory.detach()
            previous_fast = update_fast_base.index_select(0, unique_nodes)
            previous_slow = update_slow_base.index_select(0, unique_nodes)
            update_delta = self._delta(
                update_time, last_update.index_select(0, unique_nodes)
            )
            hazard = functional.softplus(
                self.hazard_predictor(
                    torch.cat(
                        (
                            self.memory_normalization(previous_fast),
                            self.memory_normalization(previous_slow),
                            role_embedding,
                        ),
                        dim=-1,
                    )
                )
            ) + 1.0e-4
            if not self.config.use_hazard_decay:
                hazard = torch.zeros_like(hazard)
            elapsed = torch.log1p(
                update_delta.to(dtype=previous_fast.dtype).clamp_min(0.0)
                / self.config.time_scale
            )
            previous_fast = previous_fast * torch.exp(
                -hazard[:, :1] * elapsed.unsqueeze(-1)
            )
            previous_slow = previous_slow * torch.exp(
                -hazard[:, 1:] * elapsed.unsqueeze(-1)
            )
            if not self.config.use_slow_memory:
                previous_slow = torch.zeros_like(previous_slow)
            fast_candidate = self.fast_updater(aggregated, previous_fast)
            slow_candidate = self.slow_updater(aggregated, previous_slow)
            fast_gate = torch.sigmoid(
                self.fast_gate_bias + 3.0 * (mean_surprise - 0.5)
            )
            slow_gate = torch.sigmoid(
                self.slow_gate_bias + 3.0 * (0.5 - mean_surprise)
            )
            if not self.config.use_surprise_gate:
                fast_gate = torch.sigmoid(self.fast_gate_bias).expand_as(mean_surprise)
                slow_gate = torch.sigmoid(self.slow_gate_bias).expand_as(mean_surprise)
            if not self.config.use_slow_memory:
                slow_gate = torch.zeros_like(slow_gate)
            new_fast = previous_fast + fast_gate.unsqueeze(-1) * (
                fast_candidate - previous_fast
            )
            new_slow = previous_slow + slow_gate.unsqueeze(-1) * (
                slow_candidate - previous_slow
            )
            fast_memory = update_fast_base.index_copy(0, unique_nodes, new_fast)
            slow_memory = update_slow_base.index_copy(0, unique_nodes, new_slow)
            last_update = last_update.index_copy(0, unique_nodes, update_time)
            fast_gates.append(fast_gate)
            slow_gates.append(slow_gate)

        if event_embeddings:
            event_embedding = torch.cat(event_embeddings, dim=0)
            edge_type_logits = torch.cat(prediction_logits, dim=0)
            surprise_output = torch.cat(surprises, dim=0)
            fast_gate_output = torch.cat(fast_gates, dim=0)
            slow_gate_output = torch.cat(slow_gates, dim=0)
        else:
            event_embedding = fast_memory.new_empty((0, self.config.output_dim))
            edge_type_logits = fast_memory.new_empty((0, self.config.num_event_types))
            surprise_output = fast_memory.new_empty((0,))
            fast_gate_output = fast_memory.new_empty((0,))
            slow_gate_output = fast_memory.new_empty((0,))
        node_embedding = self.node_output(
            torch.cat(
                (
                    fast_memory.index_select(0, output_node_ids),
                    slow_memory.index_select(0, output_node_ids),
                ),
                dim=-1,
            )
        )
        return DHTTGNOutput(
            event_embedding=event_embedding,
            node_embedding=node_embedding,
            edge_type_logits=edge_type_logits,
            surprise=surprise_output,
            fast_update_gate=fast_gate_output,
            slow_update_gate=slow_gate_output,
            state=DHTTGNState(fast_memory, slow_memory, last_update),
            output_node_ids=output_node_ids,
        )


def dht_edge_type_loss(
    output: DHTTGNOutput,
    target: Tensor,
    class_weights: Optional[Tensor] = None,
) -> Tensor:
    if target.ndim != 1 or target.dtype != torch.long:
        raise TypeError("target must be torch.long with shape [E]")
    if int(output.edge_type_logits.shape[0]) != int(target.numel()):
        raise ValueError("edge type logits and target differ")
    if not target.numel():
        return output.edge_type_logits.sum() * 0.0
    weight = None
    if class_weights is not None:
        weight = class_weights.to(
            device=output.edge_type_logits.device,
            dtype=output.edge_type_logits.dtype,
        )
    return functional.cross_entropy(output.edge_type_logits, target, weight=weight)
