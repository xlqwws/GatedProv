"""CICIDS2017-improved connection-aware graph adapter.

The compact weekday CSV files retain endpoint, protocol and timestamp fields
that are absent from ``improved.csv``.  This adapter preserves every valid
flow, reconstructs monotone within-day clocks, and creates a deterministic
blocked-static split without random shuffling or label-dependent sampling.

Feature normalization is fitted on the training blocks only.  Endpoint IDs
are label-independent dense IDs, while graph statistics are computed inside
each split/day so that validation and test edges do not contribute to the
training representation.
"""

from __future__ import annotations

import ipaddress
import math
import re
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .traffic_graph_adapter import TrafficDatasetSplit, TrafficWindow


DAY_FILES: Tuple[str, ...] = (
    "monday.csv",
    "tuesday.csv",
    "wednesday.csv",
    "thursday.csv",
    "friday.csv",
)

_EXCLUDED_FEATURES = {
    "label",
    "attempted category",
    "id",
    "flow id",
    "src ip",
    "dst ip",
    "timestamp",
    "_day_index",
    "_day_name",
    "_absolute_time",
    "_split",
}

_TOPOLOGY_FEATURES: Tuple[str, ...] = (
    "graph_src_frequency",
    "graph_dst_frequency",
    "graph_pair_frequency",
    "graph_src_unique_dst",
    "graph_src_unique_dport",
    "graph_dst_unique_src",
    "graph_dst_unique_sport",
    "causal_src_seen",
    "causal_dst_seen",
    "causal_pair_seen",
    "causal_src_unique_dst_seen",
    "causal_src_unique_dport_seen",
)

_OTHER_ATTACK = "__OTHER_ATTACK__"


def _clock_seconds(value: object) -> float:
    text = str(value).strip()
    match = re.fullmatch(r"(\d+):(\d+(?:\.\d+)?)", text)
    if match is None:
        raise ValueError("unsupported CICIDS timestamp: %r" % text)
    return 60.0 * float(match.group(1)) + float(match.group(2))


def _reconstruct_day_time(values: Sequence[object], day_index: int) -> np.ndarray:
    """Recover hour rollovers from the retained minute:second clock.

    The improved weekday exports lost the hour field but retained row order.
    A backward jump larger than 30 minutes is therefore treated as an hour
    rollover.  Small capture-order jitter is resolved by a later stable sort.
    """

    raw = np.asarray([_clock_seconds(value) for value in values], dtype=np.float64)
    result = np.empty_like(raw)
    hour_offset = 0.0
    previous = raw[0] if raw.size else 0.0
    for index, current in enumerate(raw):
        if index and current < previous - 1800.0:
            hour_offset += 3600.0
        result[index] = day_index * 86400.0 + hour_offset + current
        previous = current
    return result


def _read_days(root: Path) -> List[pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    for day_index, filename in enumerate(DAY_FILES):
        path = root / filename
        if not path.is_file():
            raise FileNotFoundError("missing CICIDS weekday file: %s" % path)
        frame = pd.read_csv(path, low_memory=False)
        frame.columns = frame.columns.astype(str).str.strip()
        required = {
            "Src IP", "Dst IP", "Src Port", "Dst Port", "Protocol",
            "Timestamp", "Label",
        }
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError("%s is missing columns: %s" % (path, ", ".join(missing)))
        # Thursday contains a large blank tail in this distribution.
        frame = frame.dropna(subset=["Src IP", "Dst IP", "Timestamp", "Label"])
        frame = frame.reset_index(drop=True)
        if frame.empty:
            continue
        frame["_day_index"] = day_index
        frame["_day_name"] = path.stem.lower()
        frame["_absolute_time"] = _reconstruct_day_time(
            frame["Timestamp"].tolist(), day_index
        )
        frame = frame.sort_values("_absolute_time", kind="stable").reset_index(drop=True)
        frames.append(frame)
    if not frames:
        raise ValueError("CICIDS weekday files contain no valid flows")
    return frames


def _assign_blocks(
    frame: pd.DataFrame,
    block_size: int,
    fit_blocks: int,
    validation_blocks: int,
    test_blocks: int,
) -> pd.DataFrame:
    cycle = fit_blocks + validation_blocks + test_blocks
    block_position = (np.arange(len(frame), dtype=np.int64) // block_size) % cycle
    split = np.full(len(frame), 2, dtype=np.int64)
    split[block_position < fit_blocks] = 0
    split[
        (block_position >= fit_blocks)
        & (block_position < fit_blocks + validation_blocks)
    ] = 1
    result = frame.copy()
    result["_split"] = split
    return result


def _add_graph_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add label-free static topology and causal-prefix statistics."""

    result = frame.copy()
    day_src = [result["_day_index"], result["Src IP"]]
    day_dst = [result["_day_index"], result["Dst IP"]]
    day_pair = [result["_day_index"], result["Src IP"], result["Dst IP"]]
    result["graph_src_frequency"] = result.groupby(
        ["_day_index", "Src IP"], sort=False
    )["Src IP"].transform("size")
    result["graph_dst_frequency"] = result.groupby(
        ["_day_index", "Dst IP"], sort=False
    )["Dst IP"].transform("size")
    result["graph_pair_frequency"] = result.groupby(
        ["_day_index", "Src IP", "Dst IP"], sort=False
    )["Src IP"].transform("size")
    result["graph_src_unique_dst"] = result.groupby(
        ["_day_index", "Src IP"], sort=False
    )["Dst IP"].transform("nunique")
    result["graph_src_unique_dport"] = result.groupby(
        ["_day_index", "Src IP"], sort=False
    )["Dst Port"].transform("nunique")
    result["graph_dst_unique_src"] = result.groupby(
        ["_day_index", "Dst IP"], sort=False
    )["Src IP"].transform("nunique")
    result["graph_dst_unique_sport"] = result.groupby(
        ["_day_index", "Dst IP"], sort=False
    )["Src Port"].transform("nunique")

    result["causal_src_seen"] = result.groupby(
        ["_day_index", "Src IP"], sort=False
    ).cumcount() + 1
    result["causal_dst_seen"] = result.groupby(
        ["_day_index", "Dst IP"], sort=False
    ).cumcount() + 1
    result["causal_pair_seen"] = result.groupby(
        ["_day_index", "Src IP", "Dst IP"], sort=False
    ).cumcount() + 1
    first_dst = ~result.duplicated(["_day_index", "Src IP", "Dst IP"])
    first_port = ~result.duplicated(["_day_index", "Src IP", "Dst Port"])
    result["causal_src_unique_dst_seen"] = first_dst.astype(np.int64).groupby(
        day_src, sort=False
    ).cumsum()
    result["causal_src_unique_dport_seen"] = first_port.astype(np.int64).groupby(
        day_src, sort=False
    ).cumsum()
    return result


def _numeric_feature_columns(frame: pd.DataFrame) -> List[str]:
    columns: List[str] = []
    for column in frame.columns:
        if str(column).strip().lower() in _EXCLUDED_FEATURES:
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        if numeric.notna().any():
            columns.append(str(column))
    for column in _TOPOLOGY_FEATURES:
        if column not in columns:
            columns.append(column)
    return columns


def _raw_feature_matrix(frame: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    numeric = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    values = numeric.to_numpy(dtype=np.float32, copy=True)
    return np.sign(values) * np.log1p(np.abs(values))


def _service_bucket(port_value: object) -> int:
    port = int(float(port_value)) if pd.notna(port_value) else 0
    if port <= 0:
        return 0
    if port == 53:
        return 1
    if port in {80, 443, 8000, 8080, 8443}:
        return 2
    if port in {20, 21, 22, 23, 25, 110, 143, 389, 445, 3389}:
        return 3
    if port in {67, 68, 123, 137, 138, 139, 5353}:
        return 4
    if port < 1024:
        return 5
    if port < 49152:
        return 6
    return 7


def _protocol_bucket(protocol_value: object) -> int:
    text = str(protocol_value).strip().upper()
    if text in {"6", "6.0", "TCP"}:
        return 0
    if text in {"17", "17.0", "UDP"}:
        return 1
    if text in {"1", "1.0", "ICMP"}:
        return 2
    return 3


def _is_internal(address: str) -> bool:
    try:
        parsed = ipaddress.ip_address(str(address).strip())
        return parsed.is_private
    except ValueError:
        return False


def _class_mapping(fit_frames: Sequence[pd.DataFrame]) -> Dict[str, int]:
    labels = sorted(
        {
            str(value).strip()
            for frame in fit_frames
            for value in frame["Label"].tolist()
        },
        key=lambda value: (value.upper() != "BENIGN", value.lower()),
    )
    if not labels or labels[0].upper() != "BENIGN":
        raise ValueError("training blocks must contain BENIGN flows")
    mapping = {label: index for index, label in enumerate(labels)}
    mapping[_OTHER_ATTACK] = len(mapping)
    return mapping


def _make_window(
    frame: pd.DataFrame,
    split_name: str,
    feature_columns: Sequence[str],
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    node_mapping: Mapping[str, int],
    node_types: np.ndarray,
    class_mapping: Mapping[str, int],
) -> TrafficWindow:
    frame = frame.sort_values("_absolute_time", kind="stable").reset_index(drop=True)
    source_global = np.asarray(
        [node_mapping[str(value).strip()] for value in frame["Src IP"]],
        dtype=np.int64,
    )
    destination_global = np.asarray(
        [node_mapping[str(value).strip()] for value in frame["Dst IP"]],
        dtype=np.int64,
    )
    global_ids, inverse = np.unique(
        np.concatenate((source_global, destination_global)), return_inverse=True
    )
    edge_count = len(frame)
    local_source = inverse[:edge_count]
    local_destination = inverse[edge_count:]

    raw_features = _raw_feature_matrix(frame, feature_columns)
    normalized = np.clip(
        (raw_features - feature_mean) / feature_std, -5.0, 5.0
    ).astype(np.float32, copy=False)
    edge_type = np.asarray(
        [
            8 * _protocol_bucket(protocol) + _service_bucket(port)
            for protocol, port in zip(frame["Protocol"], frame["Dst Port"])
        ],
        dtype=np.int64,
    )
    labels = frame["Label"].astype(str).str.strip()
    target = (labels.str.upper() != "BENIGN").to_numpy(dtype=np.float32)
    class_counts = np.zeros((edge_count, len(class_mapping)), dtype=np.float32)
    for index, label in enumerate(labels):
        class_index = class_mapping.get(label)
        if class_index is None:
            if label.upper() == "BENIGN":
                raise ValueError("BENIGN must occupy the known normal class")
            class_index = class_mapping[_OTHER_ATTACK]
        class_counts[index, class_index] = 1.0

    day_name = str(frame["_day_name"].iloc[0])
    return TrafficWindow(
        dataset="cicids2017",
        window_id="%s_%s" % (day_name, split_name),
        src=torch.from_numpy(local_source).long(),
        dst=torch.from_numpy(local_destination).long(),
        global_src=torch.from_numpy(source_global).long(),
        global_dst=torch.from_numpy(destination_global).long(),
        timestamp=torch.from_numpy(
            frame["_absolute_time"].to_numpy(dtype=np.float64, copy=True)
        ),
        edge_type=torch.from_numpy(edge_type).long(),
        flow_features=torch.from_numpy(normalized).float(),
        target=torch.from_numpy(target).float(),
        normal_count=torch.from_numpy(1.0 - target).float(),
        attack_count=torch.from_numpy(target).float(),
        node_type=torch.from_numpy(node_types[global_ids]).long(),
        global_node_ids=torch.from_numpy(global_ids).long(),
        class_counts=torch.from_numpy(class_counts).float(),
    )


def load_cicids_improved_split(
    root: str,
    block_size: int = 20,
    fit_blocks: int = 3,
    validation_blocks: int = 1,
    test_blocks: int = 1,
) -> TrafficDatasetSplit:
    """Build the deterministic connection-aware blocked-static split."""

    if min(block_size, fit_blocks, validation_blocks, test_blocks) <= 0:
        raise ValueError("block sizes and split allocations must be positive")
    day_frames = [
        _assign_blocks(
            frame, block_size, fit_blocks, validation_blocks, test_blocks
        )
        for frame in _read_days(Path(root))
    ]
    split_frames: List[List[pd.DataFrame]] = [[], [], []]
    for frame in day_frames:
        for split_index in range(3):
            selected = frame.loc[frame["_split"] == split_index].copy()
            if not selected.empty:
                split_frames[split_index].append(_add_graph_features(selected))
    if any(not values for values in split_frames):
        raise ValueError("blocked protocol produced an empty split")

    feature_columns = _numeric_feature_columns(split_frames[0][0])
    fit_values = np.concatenate(
        [_raw_feature_matrix(frame, feature_columns) for frame in split_frames[0]],
        axis=0,
    )
    feature_mean = fit_values.mean(axis=0, keepdims=True).astype(np.float32)
    feature_std = fit_values.std(axis=0, keepdims=True).astype(np.float32)
    feature_std[feature_std < 1.0e-6] = 1.0

    endpoints = sorted(
        {
            str(value).strip()
            for frame in day_frames
            for column in ("Src IP", "Dst IP")
            for value in frame[column].tolist()
        }
    )
    node_mapping = {address: index for index, address in enumerate(endpoints)}
    node_types = np.asarray(
        [0 if _is_internal(address) else 1 for address in endpoints],
        dtype=np.int64,
    )
    class_mapping = _class_mapping(split_frames[0])
    names = ("fit", "validation", "test")
    windows: List[Tuple[TrafficWindow, ...]] = []
    for split_name, frames in zip(names, split_frames):
        windows.append(
            tuple(
                _make_window(
                    frame,
                    split_name,
                    feature_columns,
                    feature_mean,
                    feature_std,
                    node_mapping,
                    node_types,
                    class_mapping,
                )
                for frame in frames
            )
        )
    return TrafficDatasetSplit(
        dataset="cicids2017",
        fit=windows[0],
        validation=windows[1],
        test=windows[2],
        feature_dim=len(feature_columns),
        num_edge_types=32,
    )
