"""Shared data flow and metrics for static traffic baseline reproduction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data, TemporalData

from data.traffic_graph_adapter import TrafficWindow


@dataclass(frozen=True)
class TrafficPhase:
    """A chronological collection of windows in one compact entity graph."""

    phase_id: int
    global_node_ids: Tensor
    src: Tensor
    dst: Tensor
    src_type: Tensor
    dst_type: Tensor
    edge_type: Tensor
    timestamp: Tensor
    node_type: Tensor
    event_label: Tensor
    flow_features: Tensor
    normal_count: Tensor
    attack_count: Tensor
    window_ranges: Tuple[Tuple[str, int, int], ...]

    @property
    def num_nodes(self) -> int:
        return int(self.global_node_ids.numel())

    @property
    def num_events(self) -> int:
        return int(self.src.numel())

    @property
    def edge_index(self) -> Tensor:
        return torch.stack((self.src, self.dst), dim=0)


def merge_windows(windows: Sequence[TrafficWindow], phase_id: int) -> TrafficPhase:
    if not windows:
        raise ValueError("at least one traffic window is required")
    global_src = torch.cat([window.global_src for window in windows]).long()
    global_dst = torch.cat([window.global_dst for window in windows]).long()
    global_ids, inverse = torch.unique(
        torch.cat((global_src, global_dst)), sorted=True, return_inverse=True
    )
    edge_count = int(global_src.numel())
    src, dst = inverse[:edge_count], inverse[edge_count:]
    node_type = torch.full((global_ids.numel(),), -1, dtype=torch.long)
    source_nodes, destination_nodes = torch.unique(src), torch.unique(dst)
    node_type[source_nodes] = 0
    node_type[destination_nodes] = 1
    overlap = source_nodes[torch.isin(source_nodes, destination_nodes)]
    node_type[overlap] = 2
    if torch.any(node_type < 0).item():
        raise RuntimeError("failed to assign endpoint roles")
    ranges: List[Tuple[str, int, int]] = []
    offset = 0
    for window in windows:
        ranges.append((window.window_id, offset, offset + window.num_edges))
        offset += window.num_edges
    return TrafficPhase(
        phase_id=int(phase_id),
        global_node_ids=global_ids,
        src=src,
        dst=dst,
        src_type=node_type[src],
        dst_type=node_type[dst],
        edge_type=torch.cat([window.edge_type for window in windows]).long(),
        timestamp=torch.cat([window.timestamp for window in windows]).double(),
        node_type=node_type,
        event_label=torch.cat([window.target for window in windows]).long(),
        flow_features=torch.cat([window.flow_features for window in windows]).float(),
        normal_count=torch.cat([window.normal_count for window in windows]).double(),
        attack_count=torch.cat([window.attack_count for window in windows]).double(),
        window_ranges=tuple(ranges),
    )


class TrafficFeatureBuilder:
    """Expose raw flow, entity, temporal, and two-node views to native models."""

    def __init__(self, phases: Sequence[TrafficPhase]):
        if not phases:
            raise ValueError("phases cannot be empty")
        dimensions = {int(phase.flow_features.shape[1]) for phase in phases}
        if len(dimensions) != 1:
            raise ValueError("flow feature dimensions differ")
        self.flow_dim = dimensions.pop()
        self.num_node_types = 1 + max(int(phase.node_type.max()) for phase in phases)
        self.num_endpoint_types = self.num_node_types
        self.num_edge_types = 1 + max(int(phase.edge_type.max()) for phase in phases)
        self.max_global_nodes = 1 + max(int(phase.global_node_ids.max()) for phase in phases)
        self.event_dim = (
            self.flow_dim + 2 * self.num_endpoint_types + self.num_edge_types + 2
        )
        self.entity_dim = self.num_node_types + self.flow_dim + 2

    def event_features(self, phase: TrafficPhase) -> Tensor:
        timestamp = phase.timestamp.float()
        if timestamp.numel() > 1:
            position = (timestamp - timestamp.min()) / (
                timestamp.max() - timestamp.min()
            ).clamp_min(1.0)
            gap = torch.cat((torch.zeros(1), timestamp[1:] - timestamp[:-1]))
            gap = torch.log1p(gap.clamp_min(0.0))
            gap = gap / gap.max().clamp_min(1.0)
        else:
            position, gap = torch.zeros_like(timestamp), torch.zeros_like(timestamp)
        return torch.cat(
            (
                phase.flow_features,
                F.one_hot(phase.src_type, self.num_endpoint_types).float(),
                F.one_hot(phase.dst_type, self.num_endpoint_types).float(),
                F.one_hot(phase.edge_type, self.num_edge_types).float(),
                position.unsqueeze(1),
                gap.unsqueeze(1),
            ),
            dim=1,
        )

    def entity_features(self, phase: TrafficPhase) -> Tensor:
        aggregate = torch.zeros((phase.num_nodes, self.flow_dim), dtype=torch.float32)
        degree = torch.zeros((phase.num_nodes, 2), dtype=torch.float32)
        aggregate.index_add_(0, phase.src, phase.flow_features)
        aggregate.index_add_(0, phase.dst, phase.flow_features)
        degree[:, 0].index_add_(0, phase.src, torch.ones(phase.num_events))
        degree[:, 1].index_add_(0, phase.dst, torch.ones(phase.num_events))
        aggregate = aggregate / degree.sum(dim=1, keepdim=True).clamp_min(1.0)
        degree = torch.log1p(degree)
        degree = degree / degree.max(dim=0, keepdim=True).values.clamp_min(1.0)
        return torch.cat(
            (
                F.one_hot(phase.node_type, self.num_node_types).float(),
                aggregate,
                degree,
            ),
            dim=1,
        )

    def event_graph(self, phase: TrafficPhase) -> Tuple[Tensor, Tensor]:
        adjacency: List[Tuple[int, int]] = []
        last_by_node: Dict[int, int] = {}
        for index, endpoints in enumerate(zip(phase.src.tolist(), phase.dst.tolist())):
            if index:
                adjacency.extend(((index - 1, index), (index, index - 1)))
            for node in set(endpoints):
                previous = last_by_node.get(int(node))
                if previous is not None and previous != index - 1:
                    adjacency.extend(((previous, index), (index, previous)))
                last_by_node[int(node)] = index
        if not adjacency:
            adjacency = [(0, 0)]
        return (
            self.event_features(phase),
            torch.tensor(adjacency, dtype=torch.long).t().contiguous(),
        )

    def entity_graph(self, phase: TrafficPhase) -> Tuple[Tensor, Tensor, Tensor]:
        forward = phase.edge_index.long()
        edge_onehot = F.one_hot(phase.edge_type, self.num_edge_types).float()
        return (
            self.entity_features(phase),
            torch.cat((forward, forward.flip(0)), dim=1),
            torch.cat((edge_onehot, edge_onehot), dim=0),
        )

    def provx_samples(self, phase: TrafficPhase) -> List[Data]:
        entities = self.entity_features(phase)
        relations = F.one_hot(phase.edge_type, self.num_edge_types).float()
        samples: List[Data] = []
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        for index in range(phase.num_events):
            source, destination = int(phase.src[index]), int(phase.dst[index])
            relation = relations[index]
            source_x = torch.cat((entities[source], relation, torch.tensor([1.0, 0.0])))
            destination_x = torch.cat((entities[destination], relation, torch.tensor([0.0, 1.0])))
            samples.append(
                Data(
                    x=torch.stack((source_x, destination_x)),
                    edge_index=edge_index,
                    y=phase.event_label[index].reshape(1),
                )
            )
        return samples

    def temporal_data(self, phase: TrafficPhase, benign_only: bool = False) -> TemporalData:
        mask = torch.ones(phase.num_events, dtype=torch.bool)
        if benign_only:
            mask = phase.event_label == 0
        return TemporalData(
            src=phase.global_node_ids[phase.src][mask].long(),
            dst=phase.global_node_ids[phase.dst][mask].long(),
            t=phase.timestamp[mask].long(),
            msg=self.event_features(phase)[mask],
            y=phase.event_label[mask],
        )


def flow_metrics(
    normal_count: Tensor,
    attack_count: Tensor,
    score: Tensor,
    threshold: float,
) -> Dict[str, float]:
    """Compute weighted metrics at original-flow granularity."""

    normal = normal_count.detach().cpu().double().reshape(-1)
    attack = attack_count.detach().cpu().double().reshape(-1)
    score = score.detach().cpu().double().reshape(-1)
    if not (normal.shape == attack.shape == score.shape):
        raise ValueError("counts and scores must align")
    predicted = score >= float(threshold)
    tp, fn = float(attack[predicted].sum()), float(attack[~predicted].sum())
    fp, tn = float(normal[predicted].sum()), float(normal[~predicted].sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    far = fp / (fp + tn) if fp + tn else 0.0
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0

    order = torch.argsort(score, descending=True, stable=True)
    ordered_score, ordered_attack, ordered_normal = score[order], attack[order], normal[order]
    group_end = torch.ones_like(ordered_score, dtype=torch.bool)
    if ordered_score.numel() > 1:
        group_end[:-1] = ordered_score[:-1] != ordered_score[1:]
    indices = group_end.nonzero(as_tuple=False).reshape(-1)
    cumulative_attack = ordered_attack.cumsum(0).index_select(0, indices)
    cumulative_normal = ordered_normal.cumsum(0).index_select(0, indices)
    recall_curve = cumulative_attack / max(float(attack.sum()), 1.0)
    precision_curve = cumulative_attack / (cumulative_attack + cumulative_normal).clamp_min(1.0)
    previous_recall = torch.cat((recall_curve.new_zeros(1), recall_curve[:-1]))
    auprc = float(((recall_curve - previous_recall) * precision_curve).sum())
    tpr = torch.cat((recall_curve.new_zeros(1), recall_curve))
    fpr = torch.cat(
        (cumulative_normal.new_zeros(1), cumulative_normal / max(float(normal.sum()), 1.0))
    )
    auroc = float(torch.trapz(tpr, fpr))

    probability = score.clamp(0.0, 1.0)
    total = normal + attack
    support = float(total.sum())
    brier = float(
        (attack * (1.0 - probability).square() + normal * probability.square()).sum()
        / max(support, 1.0)
    )
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "mcc": mcc, "far": far, "auprc": auprc, "auroc": auroc,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "threshold": float(threshold), "support": support, "brier": brier,
    }


def select_threshold(normal_count: Tensor, attack_count: Tensor, score: Tensor) -> Tuple[float, Dict[str, float]]:
    """Select weighted max-F1 threshold using validation data only."""

    normal, attack = normal_count.cpu().double(), attack_count.cpu().double()
    score = score.cpu().double()
    order = torch.argsort(score, descending=True, stable=True)
    ordered_score, ordered_normal, ordered_attack = score[order], normal[order], attack[order]
    group_end = torch.ones_like(ordered_score, dtype=torch.bool)
    if ordered_score.numel() > 1:
        group_end[:-1] = ordered_score[:-1] != ordered_score[1:]
    indices = group_end.nonzero(as_tuple=False).reshape(-1)
    tp = ordered_attack.cumsum(0).index_select(0, indices)
    fp = ordered_normal.cumsum(0).index_select(0, indices)
    precision = tp / (tp + fp).clamp_min(1.0)
    recall = tp / max(float(attack.sum()), 1.0)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1.0e-12)
    best = int(torch.argmax(f1))
    end = int(indices[best])
    if end + 1 < score.numel():
        threshold = float(0.5 * (ordered_score[end] + ordered_score[end + 1]))
    else:
        threshold = float(ordered_score[end])
    return threshold, flow_metrics(normal, attack, score, threshold)


class EmpiricalCDF:
    """Label-free monotonic calibration for unbounded anomaly scores."""

    def __init__(self, reference: Tensor, maximum: int = 50000):
        values = reference.detach().cpu().float().reshape(-1)
        if values.numel() > maximum:
            indices = torch.linspace(0, values.numel() - 1, maximum).long()
            values = values.sort().values.index_select(0, indices)
        else:
            values = values.sort().values
        self.reference = values

    def __call__(self, score: Tensor) -> Tensor:
        values = score.detach().cpu().float().reshape(-1).contiguous()
        return torch.searchsorted(self.reference, values, right=True).float() / max(
            1, self.reference.numel()
        )

