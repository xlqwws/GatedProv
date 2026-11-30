"""Streaming validation for external GatedProv JSONL event streams."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from .parser import AuditEventParser, EventSchema


@dataclass(frozen=True)
class ValidationIssue:
    line_number: int
    message: str


@dataclass(frozen=True)
class ValidationReport:
    path: str
    total_lines: int
    nonempty_lines: int
    valid_records: int
    invalid_records: int
    labeled_records: int
    positive_records: int
    unlabeled_records: int
    timestamp_inversions: int
    equal_timestamp_pairs: int
    min_timestamp: Optional[float]
    max_timestamp: Optional[float]
    unique_nodes: int
    node_types: Tuple[str, ...]
    event_types: Tuple[str, ...]
    issues: Tuple[ValidationIssue, ...]

    @property
    def is_valid(self) -> bool:
        return self.valid_records > 0 and self.invalid_records == 0

    @property
    def label_coverage(self) -> float:
        if self.valid_records == 0:
            return 0.0
        return self.labeled_records / self.valid_records

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["is_valid"] = self.is_valid
        value["label_coverage"] = self.label_coverage
        return value


def event_schema_from_mapping(mapping: Optional[Mapping[str, Any]]) -> EventSchema:
    """Build an external field mapping while rejecting unknown schema keys."""

    values = {} if mapping is None else {key: str(value) for key, value in mapping.items()}
    try:
        return EventSchema(**values)
    except TypeError as error:
        raise ValueError("invalid data.schema configuration: %s" % error) from error


def validate_jsonl(
    path: str,
    schema: Optional[EventSchema] = None,
    max_errors: int = 20,
) -> ValidationReport:
    """Validate a JSONL stream without retaining its raw events in memory.

    Timestamp inversions are reported separately from schema errors. In-memory
    loading can sort them stably, while streaming experiments must reject them.
    """

    if max_errors < 0:
        raise ValueError("max_errors must be non-negative")
    input_path = Path(path)
    parser = AuditEventParser(schema=schema or EventSchema())
    total_lines = 0
    nonempty_lines = 0
    valid_records = 0
    invalid_records = 0
    labeled_records = 0
    positive_records = 0
    timestamp_inversions = 0
    equal_timestamp_pairs = 0
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    previous_timestamp: Optional[float] = None
    nodes: Set[str] = set()
    node_types: Set[str] = set()
    event_types: Set[str] = set()
    issues: List[ValidationIssue] = []

    with input_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            total_lines = line_number
            stripped = line.strip()
            if not stripped:
                continue
            nonempty_lines += 1
            try:
                record = json.loads(stripped)
                if not isinstance(record, Mapping):
                    raise ValueError("record is not a JSON object")
                event = parser.parse_record(record, nonempty_lines - 1)
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                invalid_records += 1
                if len(issues) < max_errors:
                    issues.append(ValidationIssue(line_number, str(error)))
                continue

            valid_records += 1
            nodes.update((event.src, event.dst))
            node_types.update((event.src_type, event.dst_type))
            event_types.add(event.event_type)
            minimum = event.timestamp if minimum is None else min(minimum, event.timestamp)
            maximum = event.timestamp if maximum is None else max(maximum, event.timestamp)
            if previous_timestamp is not None:
                if event.timestamp < previous_timestamp:
                    timestamp_inversions += 1
                elif event.timestamp == previous_timestamp:
                    equal_timestamp_pairs += 1
            previous_timestamp = event.timestamp
            if event.event_label is not None:
                labeled_records += 1
                positive_records += int(event.event_label == 1)

    return ValidationReport(
        path=str(input_path.resolve()),
        total_lines=total_lines,
        nonempty_lines=nonempty_lines,
        valid_records=valid_records,
        invalid_records=invalid_records,
        labeled_records=labeled_records,
        positive_records=positive_records,
        unlabeled_records=valid_records - labeled_records,
        timestamp_inversions=timestamp_inversions,
        equal_timestamp_pairs=equal_timestamp_pairs,
        min_timestamp=minimum,
        max_timestamp=maximum,
        unique_nodes=len(nodes),
        node_types=tuple(sorted(node_types)),
        event_types=tuple(sorted(event_types)),
        issues=tuple(issues),
    )
