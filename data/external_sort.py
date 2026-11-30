"""Bounded-memory stable timestamp sorting for canonical JSONL events."""

from __future__ import annotations

import heapq
import json
import math
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, TextIO, Tuple


@dataclass(frozen=True)
class ExternalSortStats:
    records: int
    chunks: int
    input_timestamp_inversions: int
    output_timestamp_inversions: int
    min_timestamp: Optional[float]
    max_timestamp: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _read_chunk_entry(stream: TextIO) -> Optional[Tuple[float, int, str]]:
    line = stream.readline()
    if not line:
        return None
    parts = line.rstrip("\n").split("\t", 2)
    if len(parts) != 3:
        raise ValueError("corrupt external-sort chunk")
    return float(parts[0]), int(parts[1]), parts[2]


def stable_sort_jsonl(
    input_path: str,
    output_path: str,
    timestamp_field: str = "timestamp",
    chunk_events: int = 250000,
    overwrite: bool = False,
) -> ExternalSortStats:
    """Stably sort JSONL by timestamp using sorted chunks and a k-way merge."""

    if chunk_events <= 0:
        raise ValueError("chunk_events must be positive")
    source = Path(input_path).resolve()
    destination = Path(output_path).resolve()
    if source == destination:
        raise ValueError("input and output paths must differ")
    if not source.is_file():
        raise FileNotFoundError("input JSONL not found: %s" % source)
    if destination.exists() and not overwrite:
        raise FileExistsError("output already exists: %s" % destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    final_temporary = destination.with_name(
        ".%s.%s.tmp" % (destination.name, uuid.uuid4().hex)
    )
    records = 0
    inversions = 0
    previous: Optional[float] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None

    try:
        with tempfile.TemporaryDirectory(
            prefix=".%s.sort." % destination.name,
            dir=str(destination.parent),
        ) as temporary_directory:
            chunk_paths: List[Path] = []
            chunk: List[Tuple[float, int, str]] = []
            with source.open("r", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        value = json.loads(stripped)
                        if not isinstance(value, Mapping):
                            raise ValueError("record is not a JSON object")
                        timestamp = float(value[timestamp_field])
                    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                        raise ValueError(
                            "invalid record at line %d: %s" % (line_number, error)
                        ) from error
                    if not math.isfinite(timestamp):
                        raise ValueError(
                            "non-finite timestamp at line %d" % line_number
                        )
                    if previous is not None and timestamp < previous:
                        inversions += 1
                    previous = timestamp
                    minimum = timestamp if minimum is None else min(minimum, timestamp)
                    maximum = timestamp if maximum is None else max(maximum, timestamp)
                    chunk.append((timestamp, records, stripped))
                    records += 1
                    if len(chunk) >= chunk_events:
                        chunk_paths.append(
                            _write_sorted_chunk(
                                chunk, Path(temporary_directory), len(chunk_paths)
                            )
                        )
                        chunk = []
            if chunk:
                chunk_paths.append(
                    _write_sorted_chunk(
                        chunk, Path(temporary_directory), len(chunk_paths)
                    )
                )
            if not chunk_paths:
                raise ValueError("input JSONL contains no records")

            streams = [path.open("r", encoding="utf-8") for path in chunk_paths]
            output_inversions = 0
            output_previous: Optional[float] = None
            try:
                heap: List[Tuple[float, int, int, str]] = []
                for chunk_index, stream in enumerate(streams):
                    entry = _read_chunk_entry(stream)
                    if entry is not None:
                        timestamp, sequence, raw = entry
                        heapq.heappush(
                            heap, (timestamp, sequence, chunk_index, raw)
                        )
                with final_temporary.open(
                    "x", encoding="utf-8", newline="\n"
                ) as output:
                    while heap:
                        timestamp, sequence, chunk_index, raw = heapq.heappop(heap)
                        if output_previous is not None and timestamp < output_previous:
                            output_inversions += 1
                        output_previous = timestamp
                        output.write(raw + "\n")
                        entry = _read_chunk_entry(streams[chunk_index])
                        if entry is not None:
                            next_timestamp, next_sequence, next_raw = entry
                            heapq.heappush(
                                heap,
                                (
                                    next_timestamp,
                                    next_sequence,
                                    chunk_index,
                                    next_raw,
                                ),
                            )
                    output.flush()
                    os.fsync(output.fileno())
            finally:
                for stream in streams:
                    stream.close()
            if output_inversions:
                raise RuntimeError("external merge produced timestamp inversions")
            os.replace(str(final_temporary), str(destination))
        return ExternalSortStats(
            records=records,
            chunks=len(chunk_paths),
            input_timestamp_inversions=inversions,
            output_timestamp_inversions=0,
            min_timestamp=minimum,
            max_timestamp=maximum,
        )
    finally:
        if final_temporary.exists():
            final_temporary.unlink()


def _write_sorted_chunk(
    entries: List[Tuple[float, int, str]], directory: Path, index: int
) -> Path:
    entries.sort(key=lambda item: (item[0], item[1]))
    path = directory / ("chunk_%06d.tsv" % index)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for timestamp, sequence, raw in entries:
            stream.write("%r\t%d\t%s\n" % (timestamp, sequence, raw))
    return path
