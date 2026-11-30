"""Convert a label-independent source-record prefix from an E5 shard."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from data.cdm20_avro import iter_ocf_records
from experiments.convert_cdm20_e5 import (
    _entity_type,
    _numbered_gzip_files,
    _semantic_values,
    load_ground_truth,
    uuid_text,
)


def file_number(path: Path) -> int:
    """Return the integer N in ``*.bin.N.gz``."""

    try:
        return int(path.name.split(".bin.", 1)[1].split(".gz", 1)[0])
    except (IndexError, ValueError) as error:
        raise ValueError("not a numbered CDM shard: %s" % path) from error


def _event_rows(
    record: Mapping[str, object],
    entity_types: Mapping[str, str],
    entity_attributes: Mapping[str, List[str]],
    source_file: str,
    source_record_index: int,
) -> Iterator[Tuple[Dict[str, object], str]]:
    """Yield unlabeled canonical-edge candidates for one source record."""

    source = uuid_text(record.get("subject"))
    if not source:
        return
    event_identifier = uuid_text(record.get("uuid"))
    event_type = str(record.get("type") or "EVENT")
    timestamp_nanos = record.get("timestampNanos")
    timestamp = (
        float(timestamp_nanos) / 1_000_000_000.0
        if timestamp_nanos is not None
        else float(record.get("sequence") or source_record_index)
    )
    event_attributes = _semantic_values(record)
    source_attributes = list(entity_attributes.get(source, [])) + event_attributes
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
        yield {
            "src": edge_source,
            "dst": edge_destination,
            "src_type": edge_source_type,
            "dst_type": edge_destination_type,
            "event_type": event_type,
            "timestamp": timestamp,
            "src_attribute": " ".join(dict.fromkeys(edge_source_attributes)),
            "dst_attribute": " ".join(dict.fromkeys(edge_destination_attributes)),
            "source_record_index": source_record_index,
            "source_file": source_file,
        }, event_identifier


def _attach_labels(
    row: Mapping[str, object], event_identifier: str, malicious: Set[str]
) -> Dict[str, object]:
    """Attach ground-truth fields after a candidate edge has been included."""

    labelled = dict(row)
    source = str(labelled["src"])
    destination = str(labelled["dst"])
    evidence = {event_identifier, source, destination} - {""}
    event_label = int(bool(evidence & malicious))
    labelled.update(
        {
            "event_label": event_label,
            "src_label": int(source in malicious),
            "dst_label": int(destination in malicious),
            "attack_id": "E5_CADETS_APT" if event_label else None,
        }
    )
    return labelled


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert_locked_prefix(
    input_directory: Path,
    ground_truth_paths: Sequence[Path],
    output_path: Path,
    start_file_number: int = 2,
    max_events: int = 166_776,
    warmup_entity_state: bool = True,
) -> Dict[str, object]:
    """Write the first canonical edges from a predeclared source shard.

    Selection depends only on source-record order and the canonical-edge
    budget. Ground-truth fields are attached only after an edge is included.
    Earlier shards may be scanned for entity metadata, but never emit rows.
    """

    if start_file_number <= 1:
        raise ValueError("start_file_number must be greater than one")
    if max_events <= 0:
        raise ValueError("max_events must be positive")
    gzip_files = sorted(_numbered_gzip_files(input_directory), key=file_number)
    numbered_files: Dict[int, Path] = {}
    for path in gzip_files:
        number = file_number(path)
        if number in numbered_files:
            raise ValueError(
                "duplicate CDM shard number %d: %s and %s"
                % (number, numbered_files[number], path)
            )
        numbered_files[number] = path
    if start_file_number not in numbered_files:
        raise FileNotFoundError(
            "requested E5 start shard is absent: %d" % start_file_number
        )
    selected_files = [
        path for path in gzip_files if file_number(path) >= start_file_number
    ]
    files_to_scan = (
        [path for path in gzip_files if file_number(path) < start_file_number]
        + selected_files
        if warmup_entity_state
        else selected_files
    )
    malicious, _ = load_ground_truth(ground_truth_paths)

    entity_types: Dict[str, str] = {}
    entity_attributes: Dict[str, List[str]] = {}
    records_scanned = 0
    selected_source_records = 0
    events_written = 0
    positive_events = 0
    positive_nodes: Set[str] = set()
    timestamp_inversions = 0
    selected_source_record_index_min: Optional[int] = None
    selected_source_record_index_max: Optional[int] = None
    truncated_source_record = False
    truncated_dual_predicate_record = False
    truncated_source_record_index: Optional[int] = None
    truncated_edges_omitted = 0
    first_timestamp: Optional[float] = None
    last_timestamp: Optional[float] = None
    previous_timestamp: Optional[float] = None
    scanned_files: List[str] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as output:
        stop = False
        for gzip_path in files_to_scan:
            shard_number = file_number(gzip_path)
            emit = shard_number >= start_file_number
            scanned_files.append(gzip_path.name)
            for top_record in iter_ocf_records(gzip_path):
                source_record_index = records_scanned
                records_scanned += 1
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
                if not emit:
                    continue
                selected_source_records += 1
                candidates = list(_event_rows(
                    record,
                    entity_types,
                    entity_attributes,
                    gzip_path.name,
                    source_record_index,
                ))
                remaining = max_events - events_written
                included = candidates[:remaining]
                if len(included) < len(candidates):
                    truncated_source_record = True
                    truncated_dual_predicate_record = len(candidates) > 1
                    truncated_source_record_index = source_record_index
                    truncated_edges_omitted = len(candidates) - len(included)
                for candidate, event_identifier in included:
                    row = _attach_labels(candidate, event_identifier, malicious)
                    timestamp = float(row["timestamp"])
                    if first_timestamp is None:
                        first_timestamp = timestamp
                    if (
                        previous_timestamp is not None
                        and timestamp < previous_timestamp
                    ):
                        timestamp_inversions += 1
                    previous_timestamp = timestamp
                    last_timestamp = timestamp
                    if selected_source_record_index_min is None:
                        selected_source_record_index_min = source_record_index
                    selected_source_record_index_max = source_record_index
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    events_written += 1
                    if int(row["event_label"]) == 1:
                        positive_events += 1
                        if int(row["src_label"]) == 1:
                            positive_nodes.add(str(row["src"]))
                        if int(row["dst_label"]) == 1:
                            positive_nodes.add(str(row["dst"]))
                if events_written >= max_events:
                    stop = True
                    break
            if stop:
                break
    if events_written != max_events:
        raise RuntimeError(
            "untouched shard prefix ended after %d/%d canonical edges"
            % (events_written, max_events)
        )
    output_sha256 = _sha256_file(output_path)
    return {
        "input_directory": str(input_directory.resolve()),
        "ground_truth": [str(path.resolve()) for path in ground_truth_paths],
        "ground_truth_uuid_count": len(malicious),
        "start_file_number": start_file_number,
        "max_events": max_events,
        "warmup_entity_state": warmup_entity_state,
        "files_scanned": scanned_files,
        "records_scanned": records_scanned,
        "selected_source_records": selected_source_records,
        "selected_source_record_index_min": selected_source_record_index_min,
        "selected_source_record_index_max": selected_source_record_index_max,
        "truncated_source_record": truncated_source_record,
        "truncated_dual_predicate_record": truncated_dual_predicate_record,
        "truncated_source_record_index": truncated_source_record_index,
        "truncated_edges_omitted": truncated_edges_omitted,
        "events_written": events_written,
        "positive_events": positive_events,
        "positive_nodes": len(positive_nodes),
        "first_timestamp": first_timestamp,
        "last_timestamp": last_timestamp,
        "timestamp_inversions": timestamp_inversions,
        "timestamp_unit": "seconds",
        "output_sha256": output_sha256,
        "output_sha256_algorithm": "sha256",
        "sampling_protocol": (
            "label-independent source-record-order canonical-edge prefix; "
            "ground-truth fields attached only after edge inclusion"
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--ground-truth", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--start-file-number", type=int, default=2)
    parser.add_argument("--max-events", type=int, default=166_776)
    parser.add_argument(
        "--no-warmup-entity-state", action="store_true"
    )
    args = parser.parse_args(argv)
    output = Path(args.output)
    manifest = convert_locked_prefix(
        Path(args.input_dir),
        [Path(path) for path in args.ground_truth],
        output,
        start_file_number=args.start_file_number,
        max_events=args.max_events,
        warmup_entity_state=not args.no_warmup_entity_state,
    )
    with output.with_suffix(output.suffix + ".manifest.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(manifest, stream, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
