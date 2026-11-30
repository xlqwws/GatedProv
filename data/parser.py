"""Parse heterogeneous audit records into a chronological tensor stream.

The parser deliberately keeps global node identity separate from feature
vocabularies. New nodes may appear throughout a stream, while node types,
event types, and attribute tokens can be frozen after phase-0 training so a
future phase cannot leak its vocabulary into the initial model.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+|[/\\.:=@+\-]+")


@dataclass(frozen=True)
class EventSchema:
    """External field names used when reading a mapping or JSONL record."""

    src: str = "src"
    dst: str = "dst"
    src_type: str = "src_type"
    dst_type: str = "dst_type"
    event_type: str = "event_type"
    timestamp: str = "timestamp"
    src_attribute: str = "src_attribute"
    dst_attribute: str = "dst_attribute"
    event_label: str = "event_label"
    src_label: str = "src_label"
    dst_label: str = "dst_label"
    attack_id: str = "attack_id"


@dataclass(frozen=True)
class RawEvent:
    """Canonical, immutable representation of one audit event."""

    src: str
    dst: str
    src_type: str
    dst_type: str
    event_type: str
    timestamp: float
    src_attribute: Mapping[str, Any]
    dst_attribute: Mapping[str, Any]
    original_event_id: int
    event_label: Optional[int] = None
    src_label: Optional[int] = None
    dst_label: Optional[int] = None
    attack_id: Optional[str] = None


@dataclass(frozen=True)
class EventTensorBatch:
    """Tensorized event stream in global-node coordinates."""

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
    event_label: Tensor
    src_label: Tensor
    dst_label: Tensor
    original_event_id: Tensor
    attack_id: Tuple[Optional[str], ...]

    def __post_init__(self) -> None:
        event_count = int(self.src.numel())
        one_dimensional = (
            "dst",
            "src_type",
            "dst_type",
            "edge_type",
            "timestamp",
            "event_label",
            "src_label",
            "dst_label",
            "original_event_id",
        )
        for name in one_dimensional:
            tensor = getattr(self, name)
            if tensor.ndim != 1 or int(tensor.numel()) != event_count:
                raise ValueError("%s must have shape [E]" % name)
        for name in (
            "src_attr_tokens",
            "dst_attr_tokens",
            "src_attr_mask",
            "dst_attr_mask",
        ):
            tensor = getattr(self, name)
            if tensor.ndim != 2 or int(tensor.shape[0]) != event_count:
                raise ValueError("%s must have shape [E, L]" % name)
        if len(self.attack_id) != event_count:
            raise ValueError("attack_id must contain one entry per event")

    def __len__(self) -> int:
        return int(self.src.numel())

    def index_select(self, indices: Tensor) -> "EventTensorBatch":
        """Return an event subset while preserving the requested order."""

        indices = indices.to(dtype=torch.long, device=self.src.device)
        kwargs: Dict[str, Any] = {}
        tensor_fields = {item.name for item in fields(self) if item.name != "attack_id"}
        for name in tensor_fields:
            kwargs[name] = getattr(self, name).index_select(0, indices)
        cpu_indices = indices.detach().cpu().tolist()
        kwargs["attack_id"] = tuple(self.attack_id[index] for index in cpu_indices)
        return EventTensorBatch(**kwargs)


class StableIdMap:
    """Insertion-ordered mapping used for globally stable node IDs."""

    def __init__(self) -> None:
        self._value_to_id: Dict[str, int] = {}
        self._id_to_value: List[str] = []

    def encode(self, value: Any) -> int:
        key = str(value)
        result = self._value_to_id.get(key)
        if result is None:
            result = len(self._id_to_value)
            self._value_to_id[key] = result
            self._id_to_value.append(key)
        return result

    def decode(self, index: int) -> str:
        return self._id_to_value[index]

    def __len__(self) -> int:
        return len(self._id_to_value)


class FeatureVocabulary:
    """Categorical vocabulary with an explicit unknown value."""

    UNK = "[UNK]"

    def __init__(self) -> None:
        self._value_to_id: Dict[str, int] = {self.UNK: 0}
        self._id_to_value: List[str] = [self.UNK]
        self.frozen = False

    def encode(self, value: Any, update: bool = False) -> int:
        key = str(value)
        result = self._value_to_id.get(key)
        if result is not None:
            return result
        if update and not self.frozen:
            result = len(self._id_to_value)
            self._value_to_id[key] = result
            self._id_to_value.append(key)
            return result
        return 0

    def freeze(self) -> None:
        self.frozen = True

    def __len__(self) -> int:
        return len(self._id_to_value)


class AttributeTokenizer:
    """Small deterministic tokenizer suitable for paths and command lines."""

    PAD_ID = 0
    UNK_ID = 1
    MISSING_ID = 2
    MASK_ID = 3
    _SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[MISSING]", "[MASK]")

    def __init__(
        self,
        max_length: int = 64,
        vocab_size: int = 50000,
        min_frequency: int = 2,
        lowercase: bool = True,
    ) -> None:
        if max_length <= 0:
            raise ValueError("max_length must be positive")
        if vocab_size < len(self._SPECIAL_TOKENS):
            raise ValueError("vocab_size is smaller than the special-token set")
        if min_frequency <= 0:
            raise ValueError("min_frequency must be positive")
        self.max_length = int(max_length)
        self.vocab_size = int(vocab_size)
        self.min_frequency = int(min_frequency)
        self.lowercase = bool(lowercase)
        self._token_to_id = {
            token: index for index, token in enumerate(self._SPECIAL_TOKENS)
        }
        self.fitted = False

    @staticmethod
    def _flatten_attribute(attribute: Mapping[str, Any]) -> str:
        parts: List[str] = []
        for key in sorted(attribute):
            value = attribute[key]
            if value is None:
                continue
            if isinstance(value, (list, tuple)):
                rendered = " ".join(str(item) for item in value)
            else:
                rendered = str(value)
            parts.extend((str(key), rendered))
        return " ".join(parts)

    def tokenize(self, attribute: Mapping[str, Any]) -> List[str]:
        text = self._flatten_attribute(attribute)
        if self.lowercase:
            text = text.lower()
        return _TOKEN_PATTERN.findall(text)

    def fit(self, attributes: Iterable[Mapping[str, Any]]) -> None:
        if self.fitted:
            raise RuntimeError("attribute tokenizer is already fitted")
        counts: Counter[str] = Counter()
        for attribute in attributes:
            counts.update(self.tokenize(attribute))
        candidates = [
            (token, count)
            for token, count in counts.items()
            if count >= self.min_frequency
        ]
        candidates.sort(key=lambda item: (-item[1], item[0]))
        available = self.vocab_size - len(self._SPECIAL_TOKENS)
        for token, _ in candidates[:available]:
            self._token_to_id[token] = len(self._token_to_id)
        self.fitted = True

    def encode(self, attribute: Mapping[str, Any]) -> Tuple[List[int], List[bool]]:
        tokens = self.tokenize(attribute)
        if not tokens:
            token_ids = [self.MISSING_ID]
        else:
            token_ids = [self._token_to_id.get(token, self.UNK_ID) for token in tokens]
        token_ids = token_ids[: self.max_length]
        valid_length = len(token_ids)
        token_ids.extend([self.PAD_ID] * (self.max_length - valid_length))
        mask = [True] * valid_length + [False] * (self.max_length - valid_length)
        return token_ids, mask

    def __len__(self) -> int:
        return len(self._token_to_id)


class AuditEventParser:
    """Normalize, sort, vocabulary-map, and tensorize audit events."""

    def __init__(
        self,
        schema: Optional[EventSchema] = None,
        tokenizer: Optional[AttributeTokenizer] = None,
    ) -> None:
        self.schema = schema or EventSchema()
        self.tokenizer = tokenizer or AttributeTokenizer()
        self.node_ids = StableIdMap()
        self.node_types = FeatureVocabulary()
        self.event_types = FeatureVocabulary()

    @staticmethod
    def _attribute_mapping(value: Any) -> Mapping[str, Any]:
        if value is None:
            return {}
        if isinstance(value, Mapping):
            return dict(value)
        return {"text": value}

    def parse_record(self, record: Mapping[str, Any], original_event_id: int) -> RawEvent:
        schema = self.schema
        required = (
            schema.src,
            schema.dst,
            schema.src_type,
            schema.dst_type,
            schema.event_type,
            schema.timestamp,
        )
        missing = [name for name in required if name not in record]
        if missing:
            raise ValueError("record is missing required fields: %s" % ", ".join(missing))
        timestamp = float(record[schema.timestamp])
        if not math.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        def optional_label(field_name: str, description: str) -> Optional[int]:
            raw_value = record.get(field_name)
            value = None if raw_value is None else int(raw_value)
            if value not in (None, 0, 1):
                raise ValueError("%s must be 0, 1, or missing" % description)
            return value

        event_label = optional_label(schema.event_label, "event_label")
        src_label = optional_label(schema.src_label, "src_label")
        dst_label = optional_label(schema.dst_label, "dst_label")
        if src_label is None and dst_label is None and event_label is not None:
            src_label = event_label
            dst_label = event_label
        if event_label is None:
            known_endpoint_labels = [
                label for label in (src_label, dst_label) if label is not None
            ]
            if known_endpoint_labels:
                event_label = max(known_endpoint_labels)
        raw_attack_id = record.get(schema.attack_id)
        return RawEvent(
            src=str(record[schema.src]),
            dst=str(record[schema.dst]),
            src_type=str(record[schema.src_type]),
            dst_type=str(record[schema.dst_type]),
            event_type=str(record[schema.event_type]),
            timestamp=timestamp,
            src_attribute=self._attribute_mapping(record.get(schema.src_attribute)),
            dst_attribute=self._attribute_mapping(record.get(schema.dst_attribute)),
            original_event_id=int(original_event_id),
            event_label=event_label,
            src_label=src_label,
            dst_label=dst_label,
            attack_id=None if raw_attack_id is None else str(raw_attack_id),
        )

    def parse_records(self, records: Iterable[Mapping[str, Any]]) -> List[RawEvent]:
        events = [self.parse_record(record, index) for index, record in enumerate(records)]
        events.sort(key=lambda event: (event.timestamp, event.original_event_id))
        return events

    def parse_jsonl(self, path: str) -> List[RawEvent]:
        events = list(self.iter_jsonl(path, require_monotonic=False))
        events.sort(key=lambda event: (event.timestamp, event.original_event_id))
        return events

    def iter_jsonl(
        self, path: str, require_monotonic: bool = True
    ) -> Iterator[RawEvent]:
        """Yield canonical events without retaining the complete stream."""

        previous_timestamp: Optional[float] = None
        event_id = 0
        with Path(path).open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    value = json.loads(stripped)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        "invalid JSONL at line %d: %s" % (line_number, error)
                    ) from error
                if not isinstance(value, Mapping):
                    raise ValueError("JSONL line %d is not an object" % line_number)
                try:
                    event = self.parse_record(value, event_id)
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        "invalid event at JSONL line %d: %s" % (line_number, error)
                    ) from error
                if (
                    require_monotonic
                    and previous_timestamp is not None
                    and event.timestamp < previous_timestamp
                ):
                    raise ValueError(
                        "streaming input is not chronological at JSONL line %d"
                        % line_number
                    )
                previous_timestamp = event.timestamp
                event_id += 1
                yield event

    def fit_feature_vocabulary(self, events: Sequence[RawEvent]) -> None:
        """Fit feature vocabularies once, normally on phase-0 train only."""

        if self.tokenizer.fitted:
            raise RuntimeError("feature vocabulary is already fitted")
        attributes: List[Mapping[str, Any]] = []
        for event in events:
            self.node_types.encode(event.src_type, update=True)
            self.node_types.encode(event.dst_type, update=True)
            self.event_types.encode(event.event_type, update=True)
            attributes.extend((event.src_attribute, event.dst_attribute))
        self.tokenizer.fit(attributes)
        self.node_types.freeze()
        self.event_types.freeze()

    def collate_events(self, events: Sequence[RawEvent]) -> EventTensorBatch:
        """Tensorize events without changing the order supplied by the caller."""

        src: List[int] = []
        dst: List[int] = []
        src_type: List[int] = []
        dst_type: List[int] = []
        edge_type: List[int] = []
        timestamp: List[float] = []
        src_attr_tokens: List[List[int]] = []
        dst_attr_tokens: List[List[int]] = []
        src_attr_mask: List[List[bool]] = []
        dst_attr_mask: List[List[bool]] = []
        event_label: List[int] = []
        src_label: List[int] = []
        dst_label: List[int] = []
        original_event_id: List[int] = []
        attack_id: List[Optional[str]] = []

        for event in events:
            src.append(self.node_ids.encode(event.src))
            dst.append(self.node_ids.encode(event.dst))
            src_type.append(self.node_types.encode(event.src_type))
            dst_type.append(self.node_types.encode(event.dst_type))
            edge_type.append(self.event_types.encode(event.event_type))
            timestamp.append(event.timestamp)
            src_tokens, src_mask = self.tokenizer.encode(event.src_attribute)
            dst_tokens, dst_mask = self.tokenizer.encode(event.dst_attribute)
            src_attr_tokens.append(src_tokens)
            dst_attr_tokens.append(dst_tokens)
            src_attr_mask.append(src_mask)
            dst_attr_mask.append(dst_mask)
            event_label.append(-1 if event.event_label is None else event.event_label)
            src_label.append(-1 if event.src_label is None else event.src_label)
            dst_label.append(-1 if event.dst_label is None else event.dst_label)
            original_event_id.append(event.original_event_id)
            attack_id.append(event.attack_id)

        event_count = len(events)
        max_length = self.tokenizer.max_length

        def matrix(values: List[List[int]], dtype: torch.dtype) -> Tensor:
            if values:
                return torch.tensor(values, dtype=dtype)
            return torch.empty((0, max_length), dtype=dtype)

        return EventTensorBatch(
            src=torch.tensor(src, dtype=torch.long),
            dst=torch.tensor(dst, dtype=torch.long),
            src_type=torch.tensor(src_type, dtype=torch.long),
            dst_type=torch.tensor(dst_type, dtype=torch.long),
            edge_type=torch.tensor(edge_type, dtype=torch.long),
            timestamp=torch.tensor(timestamp, dtype=torch.float64),
            src_attr_tokens=matrix(src_attr_tokens, torch.long),
            dst_attr_tokens=matrix(dst_attr_tokens, torch.long),
            src_attr_mask=matrix(src_attr_mask, torch.bool),
            dst_attr_mask=matrix(dst_attr_mask, torch.bool),
            event_label=torch.tensor(event_label, dtype=torch.long),
            src_label=torch.tensor(src_label, dtype=torch.long),
            dst_label=torch.tensor(dst_label, dtype=torch.long),
            original_event_id=torch.tensor(original_event_id, dtype=torch.long),
            attack_id=tuple(attack_id),
        )
