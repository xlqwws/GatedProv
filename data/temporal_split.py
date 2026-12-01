"""Leakage-resistant chronological phase construction for GatedProv."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .parser import EventTensorBatch


@dataclass(frozen=True)
class TemporalSplitConfig:
    mode: str = "fixed_event_count"
    events_per_phase: Optional[int] = 200000
    time_window_seconds: Optional[float] = None
    adaptation_label_ratio: float = 0.10

    def __post_init__(self) -> None:
        if self.mode not in ("fixed_event_count", "fixed_time_window"):
            raise ValueError("unsupported split mode: %s" % self.mode)
        if not 0.0 <= self.adaptation_label_ratio < 1.0:
            raise ValueError("adaptation_label_ratio must be in [0, 1)")
        if self.mode == "fixed_event_count":
            if self.events_per_phase is None or self.events_per_phase <= 0:
                raise ValueError("events_per_phase must be positive")
        if self.mode == "fixed_time_window":
            if self.time_window_seconds is None or self.time_window_seconds <= 0:
                raise ValueError("time_window_seconds must be positive")


@dataclass(frozen=True)
class PhaseData:
    """One contiguous graph phase in phase-local node coordinates."""

    phase_id: int
    global_node_ids: Tensor
    src: Tensor
    dst: Tensor
    src_type: Tensor
    dst_type: Tensor
    edge_type: Tensor
    timestamp: Tensor
    src_attr_tokens: Tensor
    dst_attr_tokens: Tensor
    src_attr_mask: Tensor
    dst_attr_mask: Tensor
    node_type: Tensor
    node_label: Tensor
    label_mask: Tensor
    adapt_node_label: Tensor
    adapt_label_mask: Tensor
    eval_node_label: Tensor
    eval_label_mask: Tensor
    attack_start_ts: Tensor
    event_label: Tensor
    original_event_id: Tensor
    attack_id: Tuple[Optional[str], ...]
    adapt_event_mask: Tensor
    eval_event_mask: Tensor

    def __post_init__(self) -> None:
        event_count = int(self.src.numel())
        node_count = int(self.global_node_ids.numel())
        if self.dst.shape != self.src.shape:
            raise ValueError("src and dst must have identical shape")
        if self.adapt_event_mask.shape != (event_count,):
            raise ValueError("adapt_event_mask must have shape [E_t]")
        if self.eval_event_mask.shape != (event_count,):
            raise ValueError("eval_event_mask must have shape [E_t]")
        if torch.any(self.adapt_event_mask & self.eval_event_mask).item():
            raise ValueError("adaptation and evaluation events must be disjoint")
        if not torch.all(self.adapt_event_mask | self.eval_event_mask).item():
            raise ValueError("every event must belong to adaptation or evaluation")
        for name in (
            "node_type",
            "node_label",
            "label_mask",
            "adapt_node_label",
            "adapt_label_mask",
            "eval_node_label",
            "eval_label_mask",
            "attack_start_ts",
        ):
            if getattr(self, name).shape != (node_count,):
                raise ValueError("%s must have shape [N_t]" % name)
        if event_count > 1 and torch.any(self.timestamp[1:] < self.timestamp[:-1]).item():
            raise ValueError("phase timestamps are not monotonic")

    @property
    def num_nodes(self) -> int:
        return int(self.global_node_ids.numel())

    @property
    def num_events(self) -> int:
        return int(self.src.numel())

    @property
    def edge_index(self) -> Tensor:
        return torch.stack((self.src, self.dst), dim=0)

    def to(self, device: torch.device) -> "PhaseData":
        values = {}
        for item in fields(self):
            value = getattr(self, item.name)
            values[item.name] = value.to(device=device) if isinstance(value, Tensor) else value
        return PhaseData(**values)


def _chronological_order(batch: EventTensorBatch) -> Tensor:
    """Stable lexicographic order by timestamp and original event ID."""

    order = sorted(
        range(len(batch)),
        key=lambda index: (
            float(batch.timestamp[index].item()),
            int(batch.original_event_id[index].item()),
        ),
    )
    return torch.tensor(order, dtype=torch.long, device=batch.src.device)


def _phase_ranges(batch: EventTensorBatch, config: TemporalSplitConfig) -> List[Tuple[int, int]]:
    event_count = len(batch)
    if event_count == 0:
        return []
    if config.mode == "fixed_event_count":
        size = int(config.events_per_phase or 0)
        return [(start, min(start + size, event_count)) for start in range(0, event_count, size)]

    window = float(config.time_window_seconds or 0.0)
    timestamps = batch.timestamp.detach().cpu().tolist()
    origin = float(timestamps[0])
    groups: List[Tuple[int, int]] = []
    start = 0
    current_bucket = int(math.floor((float(timestamps[0]) - origin) / window))
    for index in range(1, event_count):
        bucket = int(math.floor((float(timestamps[index]) - origin) / window))
        if bucket != current_bucket:
            groups.append((start, index))
            start = index
            current_bucket = bucket
    groups.append((start, event_count))
    return groups


def _adaptation_count(event_count: int, ratio: float) -> int:
    if event_count <= 1 or ratio <= 0.0:
        return 0
    count = int(math.floor(event_count * ratio))
    return min(max(count, 1), event_count - 1)


def _make_phase(
    phase_id: int,
    events: EventTensorBatch,
    adaptation_label_ratio: float,
) -> PhaseData:
    global_to_local: Dict[int, int] = {}
    global_node_ids: List[int] = []
    local_src: List[int] = []
    local_dst: List[int] = []

    global_src = events.src.detach().cpu().tolist()
    global_dst = events.dst.detach().cpu().tolist()
    for source, destination in zip(global_src, global_dst):
        for global_id in (int(source), int(destination)):
            if global_id not in global_to_local:
                global_to_local[global_id] = len(global_node_ids)
                global_node_ids.append(global_id)
        local_src.append(global_to_local[int(source)])
        local_dst.append(global_to_local[int(destination)])

    device = events.src.device
    event_count = len(events)
    node_count = len(global_node_ids)
    node_type = torch.zeros(node_count, dtype=torch.long, device=device)
    node_label = torch.zeros(node_count, dtype=torch.long, device=device)
    label_mask = torch.zeros(node_count, dtype=torch.bool, device=device)
    adapt_node_label = torch.zeros(node_count, dtype=torch.long, device=device)
    adapt_label_mask = torch.zeros(node_count, dtype=torch.bool, device=device)
    eval_node_label = torch.zeros(node_count, dtype=torch.long, device=device)
    eval_label_mask = torch.zeros(node_count, dtype=torch.bool, device=device)
    attack_start_ts = torch.full(
        (node_count,), float("nan"), dtype=torch.float64, device=device
    )

    adapt_count = _adaptation_count(event_count, adaptation_label_ratio)
    adapt_event_mask = torch.zeros(event_count, dtype=torch.bool, device=device)
    adapt_event_mask[:adapt_count] = True
    eval_event_mask = ~adapt_event_mask

    for index in range(event_count):
        source = local_src[index]
        destination = local_dst[index]
        node_type[source] = events.src_type[index]
        node_type[destination] = events.dst_type[index]
        label = int(events.event_label[index].item())
        if label >= 0:
            label_mask[source] = True
            label_mask[destination] = True
            region_labels = adapt_node_label if index < adapt_count else eval_node_label
            region_mask = adapt_label_mask if index < adapt_count else eval_label_mask
            region_mask[source] = True
            region_mask[destination] = True
            if label == 1:
                node_label[source] = 1
                node_label[destination] = 1
                region_labels[source] = 1
                region_labels[destination] = 1
                timestamp = events.timestamp[index]
                for node in (source, destination):
                    if torch.isnan(attack_start_ts[node]).item():
                        attack_start_ts[node] = timestamp

    return PhaseData(
        phase_id=phase_id,
        global_node_ids=torch.tensor(global_node_ids, dtype=torch.long, device=device),
        src=torch.tensor(local_src, dtype=torch.long, device=device),
        dst=torch.tensor(local_dst, dtype=torch.long, device=device),
        src_type=events.src_type,
        dst_type=events.dst_type,
        edge_type=events.edge_type,
        timestamp=events.timestamp,
        src_attr_tokens=events.src_attr_tokens,
        dst_attr_tokens=events.dst_attr_tokens,
        src_attr_mask=events.src_attr_mask,
        dst_attr_mask=events.dst_attr_mask,
        node_type=node_type,
        node_label=node_label,
        label_mask=label_mask,
        adapt_node_label=adapt_node_label,
        adapt_label_mask=adapt_label_mask,
        eval_node_label=eval_node_label,
        eval_label_mask=eval_label_mask,
        attack_start_ts=attack_start_ts,
        event_label=events.event_label,
        original_event_id=events.original_event_id,
        attack_id=events.attack_id,
        adapt_event_mask=adapt_event_mask,
        eval_event_mask=eval_event_mask,
    )


def build_phases(
    batch: EventTensorBatch,
    config: Optional[TemporalSplitConfig] = None,
) -> List[PhaseData]:
    """Sort a stream once and partition it into contiguous graph phases."""

    split_config = config or TemporalSplitConfig()
    order = _chronological_order(batch)
    chronological = batch.index_select(order)
    phases: List[PhaseData] = []
    for phase_id, (start, end) in enumerate(_phase_ranges(chronological, split_config)):
        indices = torch.arange(start, end, dtype=torch.long, device=batch.src.device)
        events = chronological.index_select(indices)
        phases.append(
            _make_phase(
                phase_id=phase_id,
                events=events,
                adaptation_label_ratio=split_config.adaptation_label_ratio,
            )
        )
    return phases


def select_phase_events(
    phase: PhaseData,
    event_mask: Tensor,
    phase_id: Optional[int] = None,
) -> Optional[PhaseData]:
    """Rebuild a phase from selected events without reusing future node labels.

    Returning ``None`` for an empty mask makes the no-adaptation case explicit.
    Node types and node labels are recomputed solely from selected events.
    """

    if event_mask.shape != (phase.num_events,) or event_mask.dtype != torch.bool:
        raise TypeError("event_mask must be boolean with shape [E_t]")
    indices = event_mask.nonzero().flatten()
    if not indices.numel():
        return None
    global_src = phase.global_node_ids.index_select(0, phase.src)
    global_dst = phase.global_node_ids.index_select(0, phase.dst)
    batch = EventTensorBatch(
        src=global_src,
        dst=global_dst,
        src_type=phase.src_type,
        dst_type=phase.dst_type,
        edge_type=phase.edge_type,
        timestamp=phase.timestamp,
        src_attr_tokens=phase.src_attr_tokens,
        dst_attr_tokens=phase.dst_attr_tokens,
        src_attr_mask=phase.src_attr_mask,
        dst_attr_mask=phase.dst_attr_mask,
        event_label=phase.event_label,
        original_event_id=phase.original_event_id,
        attack_id=phase.attack_id,
    ).index_select(indices)
    return _make_phase(
        phase_id=phase.phase_id if phase_id is None else int(phase_id),
        events=batch,
        adaptation_label_ratio=0.0,
    )


def strip_security_labels(phase: PhaseData) -> PhaseData:
    """Return an adaptation view from which all security annotations are absent.

    Keeping this as an explicit data-boundary operation makes it impossible for
    a label-blind learner to accidentally consume post-deployment event labels,
    attack identifiers, or attack start times.  Event and node types remain
    available because they are observed audit fields and reconstruction targets.
    """

    node_labels = torch.zeros_like(phase.node_label)
    node_mask = torch.zeros_like(phase.label_mask)
    return replace(
        phase,
        node_label=node_labels,
        label_mask=node_mask,
        adapt_node_label=torch.zeros_like(phase.adapt_node_label),
        adapt_label_mask=torch.zeros_like(phase.adapt_label_mask),
        eval_node_label=torch.zeros_like(phase.eval_node_label),
        eval_label_mask=torch.zeros_like(phase.eval_label_mask),
        attack_start_ts=torch.full_like(phase.attack_start_ts, float("nan")),
        event_label=torch.full_like(phase.event_label, -1),
        attack_id=tuple(None for _ in phase.attack_id),
    )
