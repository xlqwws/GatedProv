"""Convert bounded chronological E5 CDM20 attack windows to canonical JSONL."""

from __future__ import annotations

import argparse
import csv
import json
import uuid
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from data.cdm20_avro import iter_ocf_records


def uuid_text(value: object) -> str:
    if isinstance(value, bytes) and len(value) == 16:
        return str(uuid.UUID(bytes=value)).upper()
    if isinstance(value, str):
        try:
            return str(uuid.UUID(value)).upper()
        except ValueError:
            return ""
    return ""


def load_ground_truth(paths: Iterable[Path]) -> Tuple[Set[str], List[int]]:
    identifiers: Set[str] = set()
    positions: List[int] = []
    for path in paths:
        with path.open("r", encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream):
                if not row:
                    continue
                identifier = uuid_text(row[0].strip())
                if identifier:
                    identifiers.add(identifier)
                if len(row) >= 3:
                    try:
                        positions.append(int(row[2]))
                    except ValueError:
                        pass
    if not identifiers or not positions:
        raise ValueError("ground truth contains no UUIDs or record positions")
    return identifiers, sorted(set(positions))


def merge_windows(positions: Sequence[int], radius: int) -> List[Tuple[int, int]]:
    windows = sorted((max(0, position - radius), position + radius) for position in positions)
    merged: List[Tuple[int, int]] = []
    for start, end in windows:
        if not merged or start > merged[-1][1] + 1:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def _selected(index: int, windows: Sequence[Tuple[int, int]], cursor: int) -> Tuple[bool, int]:
    while cursor < len(windows) and index > windows[cursor][1]:
        cursor += 1
    return (
        cursor < len(windows) and windows[cursor][0] <= index <= windows[cursor][1],
        cursor,
    )


def _semantic_values(record: Mapping[str, object], limit: int = 24) -> List[str]:
    values: List[str] = []

    def visit(value: object) -> None:
        if len(values) >= limit or value is None:
            return
        if isinstance(value, str):
            cleaned = value.strip()
            if cleaned and cleaned not in values:
                values.append(cleaned[:256])
        elif isinstance(value, Mapping):
            for nested in value.values():
                visit(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                visit(nested)

    for key in (
        "path", "name", "names", "cmdLine", "commandLine", "properties",
        "predicateObjectPath", "predicateObject2Path",
    ):
        visit(record.get(key))
    return values


def _entity_type(kind: str) -> str:
    lowered = kind.lower()
    if "subject" in lowered:
        return "process"
    if "file" in lowered:
        return "file"
    if "netflow" in lowered or "network" in lowered:
        return "netflow"
    if "ipc" in lowered or "pipe" in lowered:
        return "ipc"
    if "memory" in lowered:
        return "memory"
    return lowered.replace("object", "") or "object"


def _numbered_gzip_files(directory: Path) -> List[Path]:
    paths = list(directory.glob("*.bin.*.gz"))

    def suffix(path: Path) -> int:
        try:
            return int(path.name.split(".bin.", 1)[1].split(".gz", 1)[0])
        except (IndexError, ValueError):
            return 10**9

    return sorted(paths, key=suffix)


def convert(
    input_directory: Path,
    ground_truth_paths: Sequence[Path],
    output_path: Path,
    window_records: int,
    max_source_records: int = 0,
) -> Dict[str, object]:
    malicious, positions = load_ground_truth(ground_truth_paths)
    windows = merge_windows(positions, window_records)
    gzip_files = _numbered_gzip_files(input_directory)
    if not gzip_files:
        raise FileNotFoundError("no E5 .bin.N.gz files found")
    maximum_record = windows[-1][1]
    if max_source_records > 0:
        maximum_record = min(maximum_record, max_source_records - 1)
    entity_types: Dict[str, str] = {}
    entity_attributes: Dict[str, List[str]] = {}
    records_scanned = 0
    selected_records = 0
    events_written = 0
    positive_events = 0
    timestamp_inversions = 0
    previous_timestamp: Optional[float] = None
    cursor = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        stop = False
        for gzip_path in gzip_files:
            for top_record in iter_ocf_records(gzip_path):
                index = records_scanned
                records_scanned += 1
                if index > maximum_record:
                    stop = True
                    break
                is_selected, cursor = _selected(index, windows, cursor)
                if not is_selected:
                    continue
                selected_records += 1
                record = top_record.get("datum")
                if not isinstance(record, dict):
                    continue
                kind = str(record.get("__record_name", ""))
                if kind != "Event":
                    identifier = uuid_text(record.get("uuid"))
                    if identifier:
                        entity_types[identifier] = _entity_type(kind)
                        attributes = _semantic_values(record)
                        if attributes:
                            entity_attributes[identifier] = attributes
                    continue
                source = uuid_text(record.get("subject"))
                if not source:
                    continue
                event_identifier = uuid_text(record.get("uuid"))
                event_type = str(record.get("type") or "EVENT")
                timestamp_nanos = record.get("timestampNanos")
                timestamp = (
                    float(timestamp_nanos) / 1_000_000_000.0
                    if timestamp_nanos is not None
                    else float(record.get("sequence") or index)
                )
                if previous_timestamp is not None and timestamp < previous_timestamp:
                    timestamp_inversions += 1
                previous_timestamp = timestamp
                event_attributes = _semantic_values(record)
                source_attributes = entity_attributes.get(source, []) + event_attributes
                source_type = entity_types.get(source, "process")
                for object_key, path_key in (
                    ("predicateObject", "predicateObjectPath"),
                    ("predicateObject2", "predicateObject2Path"),
                ):
                    destination = uuid_text(record.get(object_key))
                    if not destination or destination == source:
                        continue
                    destination_attributes = list(entity_attributes.get(destination, []))
                    path_value = record.get(path_key)
                    if isinstance(path_value, str) and path_value:
                        destination_attributes.append(path_value)
                    destination_attributes.extend(event_attributes)
                    destination_type = entity_types.get(destination, "object")
                    edge_source, edge_destination = source, destination
                    edge_source_type, edge_destination_type = source_type, destination_type
                    edge_source_attributes = source_attributes
                    edge_destination_attributes = destination_attributes
                    if any(token in event_type for token in ("READ", "RECV", "LOAD")):
                        edge_source, edge_destination = destination, source
                        edge_source_type, edge_destination_type = destination_type, source_type
                        edge_source_attributes, edge_destination_attributes = (
                            destination_attributes,
                            source_attributes,
                        )
                    evidence = {event_identifier, source, destination} - {""}
                    event_label = int(bool(evidence & malicious))
                    row = {
                        "src": edge_source,
                        "dst": edge_destination,
                        "src_type": edge_source_type,
                        "dst_type": edge_destination_type,
                        "event_type": event_type,
                        "timestamp": timestamp,
                        "src_attribute": " ".join(dict.fromkeys(edge_source_attributes)),
                        "dst_attribute": " ".join(dict.fromkeys(edge_destination_attributes)),
                        "event_label": event_label,
                        "src_label": int(edge_source in malicious),
                        "dst_label": int(edge_destination in malicious),
                        "attack_id": "E5_CADETS_APT" if event_label else None,
                        "source_record_index": index,
                        "source_file": gzip_path.name,
                    }
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    events_written += 1
                    positive_events += event_label
            if stop:
                break
    return {
        "input_directory": str(input_directory.resolve()),
        "ground_truth": [str(path.resolve()) for path in ground_truth_paths],
        "gzip_files_seen": [path.name for path in gzip_files],
        "ground_truth_uuid_count": len(malicious),
        "ground_truth_positions": positions,
        "window_records": window_records,
        "max_source_records": max_source_records,
        "merged_windows": windows,
        "records_scanned": records_scanned,
        "selected_records": selected_records,
        "events_written": events_written,
        "positive_events": positive_events,
        "timestamp_inversions": timestamp_inversions,
        "timestamp_unit": "seconds",
        "timestamp_source": "timestampNanos / 1e9; sequence/index fallback",
        "sampling_protocol": "merged symmetric record-index windows; source order retained; no shuffle",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--ground-truth", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--window-records", type=int, default=10000)
    parser.add_argument(
        "--max-source-records",
        type=int,
        default=0,
        help="optional smoke-test cap; zero scans through the last selected window",
    )
    args = parser.parse_args(argv)
    if args.window_records <= 0:
        parser.error("--window-records must be positive")
    if args.max_source_records < 0:
        parser.error("--max-source-records cannot be negative")
    output = Path(args.output)
    manifest = convert(
        Path(args.input_dir),
        [Path(path) for path in args.ground_truth],
        output,
        args.window_records,
        args.max_source_records,
    )
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
