"""Bounded-memory construction of chronological GatedProv graph phases."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Iterable, Iterator, List, Sequence, Tuple

from .parser import AuditEventParser, RawEvent
from .temporal_split import PhaseData, TemporalSplitConfig, build_phases


def iter_raw_event_phases(
    events: Iterable[RawEvent], config: TemporalSplitConfig
) -> Iterator[Tuple[RawEvent, ...]]:
    """Group an already chronological iterator into bounded phase buffers."""

    iterator = iter(events)
    if config.mode == "fixed_event_count":
        size = int(config.events_per_phase or 0)
        buffer: List[RawEvent] = []
        for event in iterator:
            buffer.append(event)
            if len(buffer) == size:
                yield tuple(buffer)
                buffer = []
        if buffer:
            yield tuple(buffer)
        return

    window = float(config.time_window_seconds or 0.0)
    buffer = []
    origin = None
    bucket = None
    for event in iterator:
        if origin is None:
            origin = event.timestamp
            bucket = 0
        event_bucket = int(math.floor((event.timestamp - origin) / window))
        if buffer and event_bucket != bucket:
            yield tuple(buffer)
            buffer = []
            bucket = event_bucket
        buffer.append(event)
    if buffer:
        yield tuple(buffer)


def tensorize_phase(
    parser: AuditEventParser,
    events: Sequence[RawEvent],
    phase_id: int,
    adaptation_label_ratio: float,
) -> PhaseData:
    """Tensorize one raw phase while preserving parser-global node IDs."""

    if not events:
        raise ValueError("cannot tensorize an empty phase")
    batch = parser.collate_events(events)
    phase = build_phases(
        batch,
        TemporalSplitConfig(
            mode="fixed_event_count",
            events_per_phase=len(events),
            adaptation_label_ratio=adaptation_label_ratio,
        ),
    )[0]
    return replace(phase, phase_id=int(phase_id))


def iter_tensor_phases(
    parser: AuditEventParser,
    path: str,
    config: TemporalSplitConfig,
    require_monotonic: bool = True,
) -> Iterator[PhaseData]:
    raw_phases = iter_raw_event_phases(
        parser.iter_jsonl(path, require_monotonic=require_monotonic), config
    )
    for phase_id, raw_events in enumerate(raw_phases):
        phase = tensorize_phase(
            parser,
            raw_events,
            phase_id=phase_id,
            adaptation_label_ratio=config.adaptation_label_ratio,
        )
        del raw_events
        yield phase
