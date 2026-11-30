"""Adapters for the six chronological traffic-graph datasets from design paper9.

The serialized files contain edge/flow labels rather than node labels.  This
module deliberately keeps that distinction explicit: it remaps the endpoints
of one window to a compact local graph for structural message passing while
retaining the original IDs for temporal memory carried between windows.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import torch
from torch import Tensor


TRAFFIC_DATASETS: Tuple[str, ...] = (
    "cicids2017",
    "cic_unsw_nb15",
    "bccc_darknet",
    "cic_encrypted",
    "hikari",
    "mendeley_encrypted",
)


@dataclass(frozen=True)
class TrafficWindow:
    """One chronological graph window with edge-level binary targets."""

    dataset: str
    window_id: str
    src: Tensor
    dst: Tensor
    global_src: Tensor
    global_dst: Tensor
    timestamp: Tensor
    edge_type: Tensor
    flow_features: Tensor
    target: Tensor
    normal_count: Tensor
    attack_count: Tensor
    node_type: Tensor
    global_node_ids: Tensor
    class_counts: Optional[Tensor] = None

    def __post_init__(self) -> None:
        edge_count = int(self.src.numel())
        one_dimensional = (
            self.src,
            self.dst,
            self.global_src,
            self.global_dst,
            self.timestamp,
            self.edge_type,
            self.target,
            self.normal_count,
            self.attack_count,
        )
        if any(value.ndim != 1 for value in one_dimensional):
            raise ValueError("traffic event fields must have shape [E]")
        if any(int(value.numel()) != edge_count for value in one_dimensional[1:]):
            raise ValueError("traffic event fields must contain the same number of edges")
        if self.flow_features.ndim != 2 or int(self.flow_features.shape[0]) != edge_count:
            raise ValueError("flow_features must have shape [E, F]")
        if self.class_counts is not None:
            if self.class_counts.ndim != 2 or int(self.class_counts.shape[0]) != edge_count:
                raise ValueError("class_counts must have shape [E, C]")
        if self.node_type.ndim != 1 or self.global_node_ids.ndim != 1:
            raise ValueError("node fields must have shape [N]")
        if int(self.node_type.numel()) != int(self.global_node_ids.numel()):
            raise ValueError("node_type and global_node_ids must align")
        if edge_count:
            node_count = int(self.node_type.numel())
            if int(self.src.max()) >= node_count or int(self.dst.max()) >= node_count:
                raise ValueError("local endpoints exceed the compact node range")
            if torch.any(self.timestamp[1:] < self.timestamp[:-1]).item():
                raise ValueError("events inside each window must be chronological")

    @property
    def num_edges(self) -> int:
        return int(self.src.numel())

    @property
    def num_nodes(self) -> int:
        return int(self.node_type.numel())

    @property
    def feature_dim(self) -> int:
        return int(self.flow_features.shape[1])

    @property
    def edge_index(self) -> Tensor:
        return torch.stack((self.src, self.dst), dim=0)

    def to(self, device: torch.device) -> "TrafficWindow":
        return TrafficWindow(
            dataset=self.dataset,
            window_id=self.window_id,
            src=self.src.to(device),
            dst=self.dst.to(device),
            global_src=self.global_src.to(device),
            global_dst=self.global_dst.to(device),
            timestamp=self.timestamp.to(device),
            edge_type=self.edge_type.to(device),
            flow_features=self.flow_features.to(device),
            target=self.target.to(device),
            normal_count=self.normal_count.to(device),
            attack_count=self.attack_count.to(device),
            node_type=self.node_type.to(device),
            global_node_ids=self.global_node_ids.to(device),
            class_counts=(
                None if self.class_counts is None else self.class_counts.to(device)
            ),
        )


@dataclass(frozen=True)
class TrafficDatasetSplit:
    dataset: str
    fit: Tuple[TrafficWindow, ...]
    validation: Tuple[TrafficWindow, ...]
    test: Tuple[TrafficWindow, ...]
    feature_dim: int
    num_edge_types: int


def _natural_key(path: Path) -> Tuple[object, ...]:
    return tuple(
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    )


def _as_edge_type(value: Tensor) -> Tensor:
    if value.ndim == 2:
        if not int(value.shape[1]):
            raise ValueError("one-hot edge_type has no classes")
        return value.argmax(dim=1).to(dtype=torch.long)
    if value.ndim == 1:
        return value.to(dtype=torch.long)
    raise ValueError("edge_type must have shape [E] or [E, R]")


def _compact_endpoints(src: Tensor, dst: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return local endpoints, sorted global IDs, and two-role node types."""

    endpoints = torch.cat((src, dst), dim=0).to(dtype=torch.long)
    global_ids, inverse = torch.unique(endpoints, sorted=True, return_inverse=True)
    edge_count = int(src.numel())
    local_src = inverse[:edge_count]
    local_dst = inverse[edge_count:]
    node_type = torch.full((int(global_ids.numel()),), -1, dtype=torch.long)
    if edge_count:
        node_type[local_src] = 0
        destination_only = node_type[local_dst] < 0
        if destination_only.any().item():
            node_type[local_dst[destination_only]] = 1
        # The paper9 construction is bipartite within a window.  Keeping this
        # guard prevents silently assigning an ambiguous role if new graphs do
        # not satisfy that invariant.
        if torch.any(torch.isin(local_dst, local_src)).item():
            raise ValueError("source/destination node partitions overlap in a window")
    if torch.any(node_type < 0).item():
        raise RuntimeError("failed to assign a structural node role")
    return local_src, local_dst, global_ids, node_type


def load_traffic_window(path: Path, dataset: str) -> TrafficWindow:
    """Load and validate one paper9 ``TemporalData`` pickle on CPU."""

    data = torch.load(str(path), map_location="cpu")
    required = (
        "src", "dst", "t", "edge_type", "y", "flow_feats",
        "normal_count", "attack_count",
    )
    missing = [name for name in required if not hasattr(data, name)]
    if missing:
        raise ValueError("%s is missing fields: %s" % (path, ", ".join(missing)))

    global_src = data.src.detach().reshape(-1).to(dtype=torch.long, device="cpu")
    global_dst = data.dst.detach().reshape(-1).to(dtype=torch.long, device="cpu")
    timestamp = data.t.detach().reshape(-1).to(dtype=torch.float64, device="cpu")
    edge_type = _as_edge_type(data.edge_type.detach().to(device="cpu"))
    target = data.y.detach().reshape(-1).to(dtype=torch.float32, device="cpu")
    normal_count = data.normal_count.detach().reshape(-1).to(
        dtype=torch.float32, device="cpu"
    )
    attack_count = data.attack_count.detach().reshape(-1).to(
        dtype=torch.float32, device="cpu"
    )
    flow_features = data.flow_feats.detach().to(dtype=torch.float32, device="cpu")
    flow_features = torch.nan_to_num(flow_features, nan=0.0, posinf=0.0, neginf=0.0)
    class_counts = (
        data.class_counts.detach().to(dtype=torch.float32, device="cpu")
        if hasattr(data, "class_counts") else None
    )

    if torch.any((target != 0) & (target != 1)).item():
        raise ValueError("traffic targets must be binary")
    if torch.any(normal_count < 0).item() or torch.any(attack_count < 0).item():
        raise ValueError("flow counts cannot be negative")
    if torch.any(normal_count + attack_count <= 0).item():
        raise ValueError("each aggregated edge must represent at least one flow")
    if edge_type.numel() and torch.any(edge_type < 0).item():
        raise ValueError("edge types cannot be negative")
    if timestamp.numel() and not torch.isfinite(timestamp).all().item():
        raise ValueError("timestamps must be finite")
    local_src, local_dst, global_ids, node_type = _compact_endpoints(
        global_src, global_dst
    )
    return TrafficWindow(
        dataset=dataset,
        window_id=path.stem,
        src=local_src,
        dst=local_dst,
        global_src=global_src,
        global_dst=global_dst,
        timestamp=timestamp,
        edge_type=edge_type,
        flow_features=flow_features,
        target=target,
        normal_count=normal_count,
        attack_count=attack_count,
        node_type=node_type,
        global_node_ids=global_ids,
        class_counts=class_counts,
    )


def load_traffic_directory(path: Path, dataset: str) -> Tuple[TrafficWindow, ...]:
    files = sorted(path.glob("*.pkl"), key=_natural_key)
    return tuple(load_traffic_window(item, dataset) for item in files)


def load_paper9_split(
    graph_root: str,
    dataset: str,
    validation_fraction: float = 0.2,
) -> TrafficDatasetSplit:
    """Use paper9's fixed train/test directories and tail validation split."""

    if dataset not in TRAFFIC_DATASETS:
        raise ValueError("unsupported traffic dataset: %s" % dataset)
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    root = Path(graph_root) / dataset
    train = load_traffic_directory(root / "train", dataset)
    test = load_traffic_directory(root / "test", dataset)
    if not train:
        raise FileNotFoundError("no training windows found under %s" % (root / "train"))
    if not test:
        raise FileNotFoundError("no test windows found under %s" % (root / "test"))

    split_index = max(1, int(len(train) * (1.0 - validation_fraction)))
    if split_index >= len(train):
        # Match the original paper9 behavior for very small collections while
        # still exposing a validation window for threshold selection.
        split_index = max(1, len(train) - 1)
    fit = train[:split_index]
    validation = train[split_index:]
    if not validation:
        validation = train[-1:]

    dimensions = {window.feature_dim for window in train + test}
    if len(dimensions) != 1:
        raise ValueError("feature dimensions differ across graph windows")
    maximum_edge_type = max(
        int(window.edge_type.max().item())
        for window in train + test
        if window.edge_type.numel()
    )
    return TrafficDatasetSplit(
        dataset=dataset,
        fit=tuple(fit),
        validation=tuple(validation),
        test=tuple(test),
        feature_dim=dimensions.pop(),
        num_edge_types=maximum_edge_type + 1,
    )


def class_balance(windows: Sequence[TrafficWindow]) -> Tuple[int, int]:
    normal = sum(int(window.normal_count.sum().item()) for window in windows)
    attack = sum(int(window.attack_count.sum().item()) for window in windows)
    return normal, attack
