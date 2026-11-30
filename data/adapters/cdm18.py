"""Streaming DARPA Transparent Computing CDM18 to GatedProv conversion."""

from __future__ import annotations

import csv
import gzip
import io
import json
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, TextIO, Tuple


_READ_LIKE_PREFIXES = ("EVENT_READ", "EVENT_RECV", "EVENT_LOAD", "EVENT_MMAP")


def _normalise_uuid(value: Any) -> str:
    return str(value).strip().upper()


def _unwrap_scalar(value: Any) -> Any:
    while isinstance(value, Mapping) and len(value) == 1:
        key, nested = next(iter(value.items()))
        if key in ("string", "int", "long", "float", "double", "boolean"):
            value = nested
        else:
            break
    return value


def _uuid_reference(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        for key in ("uuid", "com.bbn.tc.schema.avro.cdm18.UUID"):
            if key in value:
                return _uuid_reference(value[key])
        if len(value) == 1:
            return _uuid_reference(next(iter(value.values())))
    return None


def _properties(payload: Mapping[str, Any]) -> Dict[str, Any]:
    properties = payload.get("properties")
    if not isinstance(properties, Mapping):
        return {}
    mapped = properties.get("map", properties)
    if not isinstance(mapped, Mapping):
        return {}
    return {
        str(key): _unwrap_scalar(value)
        for key, value in mapped.items()
        if value is not None
    }


def _datum(record: Mapping[str, Any]) -> Tuple[Optional[str], Optional[Mapping[str, Any]]]:
    datum = record.get("datum")
    if not isinstance(datum, Mapping) or len(datum) != 1:
        return None, None
    qualified_kind, payload = next(iter(datum.items()))
    if not isinstance(payload, Mapping):
        return None, None
    return str(qualified_kind).rsplit(".", 1)[-1], payload


def _node_attribute(kind: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
    attribute = _properties(payload)
    if kind == "Subject":
        for source, target in (
            ("cmdLine", "command"),
            ("cid", "pid"),
            ("startTimestampNanos", "start_timestamp_nanos"),
        ):
            value = _unwrap_scalar(payload.get(source))
            if value not in (None, ""):
                attribute[target] = value
    elif kind == "NetFlowObject":
        for name in ("localAddress", "localPort", "remoteAddress", "remotePort"):
            value = _unwrap_scalar(payload.get(name))
            if value not in (None, ""):
                attribute[name] = value
    elif kind == "FileObject":
        value = _unwrap_scalar(payload.get("fileDescriptor"))
        if value not in (None, ""):
            attribute["file_descriptor"] = value
    return attribute


def load_ground_truth_nodes(paths: Sequence[str]) -> Dict[str, Tuple[str, ...]]:
    """Load UUID-to-attack membership from headerless DARPA node CSV files."""

    files: List[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            files.extend(sorted(path.rglob("*.csv")))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError("ground-truth path not found: %s" % path)
    memberships: Dict[str, set] = {}
    for path in files:
        attack_id = path.stem
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            for row in csv.reader(stream):
                if not row or not row[0].strip():
                    continue
                identifier = _normalise_uuid(row[0])
                if identifier.lower() in ("uuid", "node_uuid"):
                    continue
                memberships.setdefault(identifier, set()).add(attack_id)
    return {
        identifier: tuple(sorted(attacks))
        for identifier, attacks in memberships.items()
    }


@dataclass(frozen=True)
class CDM18ConversionStats:
    input_records: int
    node_records: int
    event_records: int
    events_written: int
    malicious_events: int
    unknown_endpoint_types: int
    timestamp_inversions: int
    ground_truth_nodes: int

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


class CDM18Adapter:
    """Stateful node registry and event converter for one CDM18 stream."""

    def __init__(
        self,
        ground_truth: Optional[Mapping[str, Sequence[str]]] = None,
        timestamp_scale: float = 1.0e-9,
        normalize_direction: bool = True,
    ) -> None:
        if timestamp_scale <= 0.0:
            raise ValueError("timestamp_scale must be positive")
        self.ground_truth = {
            _normalise_uuid(identifier): tuple(str(item) for item in attacks)
            for identifier, attacks in (ground_truth or {}).items()
        }
        self.timestamp_scale = float(timestamp_scale)
        self.normalize_direction = bool(normalize_direction)
        self.node_type: Dict[str, str] = {}
        self.node_attribute: Dict[str, Dict[str, Any]] = {}
        self.node_records = 0
        self.event_records = 0
        self.unknown_endpoint_types = 0

    def _register_node(self, kind: str, payload: Mapping[str, Any]) -> None:
        identifier = _uuid_reference(payload.get("uuid"))
        if identifier is None:
            return
        identifier = _normalise_uuid(identifier)
        declared_type = _unwrap_scalar(payload.get("type"))
        self.node_type[identifier] = str(declared_type or kind)
        self.node_attribute[identifier] = _node_attribute(kind, payload)
        self.node_records += 1

    def _event_attribute(
        self,
        identifier: str,
        event_properties: Mapping[str, Any],
        path_value: Any,
        is_subject: bool,
    ) -> Dict[str, Any]:
        attribute = dict(self.node_attribute.get(identifier, {}))
        if is_subject:
            for key in ("exec", "command", "cmdLine", "ppid", "host"):
                value = _unwrap_scalar(event_properties.get(key))
                if value not in (None, ""):
                    attribute[key] = value
        else:
            path = _unwrap_scalar(path_value)
            if path not in (None, ""):
                attribute["path"] = path
        return attribute

    def _convert_edge(
        self,
        payload: Mapping[str, Any],
        destination_reference: Any,
        destination_path: Any,
    ) -> Optional[Dict[str, Any]]:
        source = _uuid_reference(payload.get("subject"))
        destination = _uuid_reference(destination_reference)
        if source is None or destination is None:
            return None
        source = _normalise_uuid(source)
        destination = _normalise_uuid(destination)
        event_type = str(_unwrap_scalar(payload.get("type")) or "EVENT_UNKNOWN")
        timestamp_raw = _unwrap_scalar(payload.get("timestampNanos"))
        if timestamp_raw is None:
            return None
        timestamp = float(timestamp_raw) * self.timestamp_scale
        source_type = self.node_type.get(source, "SUBJECT_UNKNOWN")
        destination_type = self.node_type.get(destination, "OBJECT_UNKNOWN")
        self.unknown_endpoint_types += int(source not in self.node_type)
        self.unknown_endpoint_types += int(destination not in self.node_type)
        event_properties = _properties(payload)
        source_attribute = self._event_attribute(
            source, event_properties, None, is_subject=True
        )
        destination_attribute = self._event_attribute(
            destination, event_properties, destination_path, is_subject=False
        )
        if self.normalize_direction and event_type.startswith(_READ_LIKE_PREFIXES):
            source, destination = destination, source
            source_type, destination_type = destination_type, source_type
            source_attribute, destination_attribute = (
                destination_attribute,
                source_attribute,
            )
        source_attacks = set(self.ground_truth.get(source, ()))
        destination_attacks = set(self.ground_truth.get(destination, ()))
        attacks = sorted(source_attacks | destination_attacks)
        return {
            "src": source,
            "dst": destination,
            "src_type": source_type,
            "dst_type": destination_type,
            "event_type": event_type,
            "timestamp": timestamp,
            "src_attribute": source_attribute,
            "dst_attribute": destination_attribute,
            "event_label": int(bool(attacks)),
            "src_label": int(bool(source_attacks)),
            "dst_label": int(bool(destination_attacks)),
            "attack_id": attacks[0] if attacks else None,
        }

    def consume(self, record: Mapping[str, Any]) -> Tuple[Dict[str, Any], ...]:
        kind, payload = _datum(record)
        if kind is None or payload is None:
            return ()
        if kind != "Event":
            if "uuid" in payload:
                self._register_node(kind, payload)
            return ()
        self.event_records += 1
        converted: List[Dict[str, Any]] = []
        for reference_name, path_name in (
            ("predicateObject", "predicateObjectPath"),
            ("predicateObject2", "predicateObject2Path"),
        ):
            event = self._convert_edge(
                payload, payload.get(reference_name), payload.get(path_name)
            )
            if event is not None:
                converted.append(event)
        return tuple(converted)


def _iter_text_streams(path: Path) -> Iterator[Tuple[str, TextIO]]:
    lower_name = path.name.lower()
    if lower_name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(str(path), mode="r:gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                extracted = archive.extractfile(member)
                if extracted is None:
                    continue
                with extracted:
                    with io.TextIOWrapper(extracted, encoding="utf-8") as stream:
                        yield "%s:%s" % (path, member.name), stream
        return
    if lower_name.endswith(".gz"):
        with gzip.open(str(path), mode="rt", encoding="utf-8") as stream:
            yield str(path), stream
        return
    with path.open("r", encoding="utf-8") as stream:
        yield str(path), stream


def _iter_records(paths: Sequence[str]) -> Iterator[Tuple[str, int, Mapping[str, Any]]]:
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError("CDM18 input not found: %s" % path)
        for source_name, stream in _iter_text_streams(path):
            for line_number, line in enumerate(stream, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        "invalid JSON in %s line %d: %s"
                        % (source_name, line_number, error)
                    ) from error
                if not isinstance(record, Mapping):
                    raise ValueError(
                        "%s line %d is not a JSON object"
                        % (source_name, line_number)
                    )
                yield source_name, line_number, record


def convert_cdm18(
    input_paths: Sequence[str],
    output_path: str,
    ground_truth_paths: Sequence[str] = (),
    max_events: Optional[int] = None,
    timestamp_scale: float = 1.0e-9,
    normalize_direction: bool = True,
    overwrite: bool = False,
) -> CDM18ConversionStats:
    """Convert archives/files to canonical JSONL while retaining no raw events."""

    if not input_paths:
        raise ValueError("at least one CDM18 input path is required")
    if max_events is not None and max_events <= 0:
        raise ValueError("max_events must be positive when provided")
    destination = Path(output_path)
    if destination.exists() and not overwrite:
        raise FileExistsError("output already exists: %s" % destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ground_truth = load_ground_truth_nodes(ground_truth_paths)
    adapter = CDM18Adapter(
        ground_truth=ground_truth,
        timestamp_scale=timestamp_scale,
        normalize_direction=normalize_direction,
    )
    input_records = 0
    written = 0
    malicious = 0
    inversions = 0
    previous_timestamp: Optional[float] = None
    stop = False
    with destination.open("w", encoding="utf-8") as output:
        for _, _, record in _iter_records(input_paths):
            input_records += 1
            for event in adapter.consume(record):
                if max_events is not None and written >= max_events:
                    stop = True
                    break
                timestamp = float(event["timestamp"])
                if previous_timestamp is not None and timestamp < previous_timestamp:
                    inversions += 1
                previous_timestamp = timestamp
                output.write(json.dumps(event, ensure_ascii=False) + "\n")
                written += 1
                malicious += int(event["event_label"] == 1)
            if stop:
                break
    return CDM18ConversionStats(
        input_records=input_records,
        node_records=adapter.node_records,
        event_records=adapter.event_records,
        events_written=written,
        malicious_events=malicious,
        unknown_endpoint_types=adapter.unknown_endpoint_types,
        timestamp_inversions=inversions,
        ground_truth_nodes=len(ground_truth),
    )
