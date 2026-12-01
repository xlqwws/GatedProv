"""Paper9-category post-hoc experiments for one trained TrafficGatedProv model.

The script deliberately reuses the validation-selected checkpoint and threshold.
It never optimizes a perturbation, threshold, or explanation on the fixed test
labels.  The implemented categories mirror design paper9: multiclass reporting,
semantic-evasion robustness, efficiency, calibration, counterfactual view
interventions, and endpoint/time-based attack tracing.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import yaml
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.traffic_graph_adapter import TrafficWindow, load_paper9_split
from experiments.run_traffic_six import (
    build_model,
    evaluate,
    flow_classification_metrics,
    set_seed,
)
from models.dual_timescale_tgn import DHTTGNState


ATTACKS = (
    "feature_mimicry",
    "topology_churn",
    "timing_spread",
    "edge_type_camouflage",
    "adaptive_multimodal",
)


def _save_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _weighted_ap(positive: Tensor, negative: Tensor, score: Tensor) -> float:
    positive = positive.double().cpu().reshape(-1)
    negative = negative.double().cpu().reshape(-1)
    score = score.double().cpu().reshape(-1)
    total_positive = float(positive.sum().item())
    if total_positive <= 0:
        return float("nan")
    order = torch.argsort(score, descending=True, stable=True)
    positive = positive[order]
    negative = negative[order]
    score = score[order]
    group_end = torch.ones_like(score, dtype=torch.bool)
    if score.numel() > 1:
        group_end[:-1] = score[:-1] != score[1:]
    indices = group_end.nonzero(as_tuple=False).reshape(-1)
    tp = positive.cumsum(0).index_select(0, indices)
    fp = negative.cumsum(0).index_select(0, indices)
    recall = tp / total_positive
    precision = tp / (tp + fp).clamp_min(1.0)
    previous = torch.cat((recall.new_zeros(1), recall[:-1]))
    return float(((recall - previous) * precision).sum().item())


def _load_model(
    dataset: str,
    variant: str,
    config: Mapping[str, object],
    checkpoint: Path,
    device: torch.device,
):
    split = load_paper9_split(
        str(config["data"]["graph_root"]),
        dataset,
        float(config["data"]["validation_fraction"]),
    )
    model = build_model(split, config, variant).to(device)
    state = torch.load(str(checkpoint), map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return split, model


@torch.no_grad()
def _collect_outputs(model, windows: Sequence[TrafficWindow], device: torch.device):
    state: Optional[DHTTGNState] = None
    records = []
    all_multiclass_logits = []
    all_class_counts = []
    for window in windows:
        item = window.to(device)
        output = model(item, temporal_state=state)
        state = None if output.temporal_state is None else output.temporal_state.detached()
        record = {
            "window": window,
            "score": output.probability.detach().cpu(),
            "contribution": (
                None if output.view_contribution is None
                else output.view_contribution.detach().cpu()
            ),
            "attention": (
                None if output.attention is None else output.attention.detach().cpu()
            ),
            "input_gate": (
                None if output.input_gate is None else output.input_gate.detach().cpu()
            ),
            "memory_gate": (
                None if output.memory_gate is None else output.memory_gate.detach().cpu()
            ),
            "output_gate": (
                None if output.output_gate is None else output.output_gate.detach().cpu()
            ),
            "reliability": (
                None if output.dynamic_consistency is None
                else output.dynamic_consistency.reliability.detach().cpu()
            ),
        }
        records.append(record)
        if output.raw_multiclass_logits is not None and window.class_counts is not None:
            all_multiclass_logits.append(output.raw_multiclass_logits.detach().cpu())
            all_class_counts.append(window.class_counts.detach().cpu())
    return records, all_multiclass_logits, all_class_counts


def _multiclass_rows(logits: Sequence[Tensor], counts: Sequence[Tensor]):
    if not logits or not counts:
        return [], {"status": "unavailable"}
    logits_tensor = torch.cat(tuple(logits), dim=0)
    count_tensor = torch.cat(tuple(counts), dim=0).double()
    probabilities = torch.softmax(logits_tensor.double(), dim=-1)
    predicted = probabilities.argmax(dim=1)
    classes = int(count_tensor.shape[1])
    confusion = torch.zeros((classes, classes), dtype=torch.float64)
    for predicted_class in range(classes):
        selected = predicted == predicted_class
        if selected.any():
            confusion[:, predicted_class] += count_tensor[selected].sum(dim=0)
    rows = []
    per_class_f1 = []
    support_total = float(confusion.sum().item())
    weighted_f1 = 0.0
    for class_index in range(classes):
        tp = float(confusion[class_index, class_index].item())
        fp = float(confusion[:, class_index].sum().item() - tp)
        fn = float(confusion[class_index, :].sum().item() - tp)
        support = float(confusion[class_index, :].sum().item())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        positive = count_tensor[:, class_index]
        negative = count_tensor.sum(dim=1) - positive
        auprc = _weighted_ap(positive, negative, probabilities[:, class_index])
        rows.append({
            "class_id": class_index,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auprc_ovr": auprc,
            "support": support,
        })
        if support > 0:
            per_class_f1.append(f1)
            weighted_f1 += support * f1
    summary = {
        "status": "ok",
        "num_classes": classes,
        "accuracy": float(confusion.diag().sum().item()) / max(support_total, 1.0),
        "macro_f1": sum(per_class_f1) / max(len(per_class_f1), 1),
        "weighted_f1": weighted_f1 / max(support_total, 1.0),
        "support": support_total,
    }
    return rows, summary


def _calibration_rows(records, bins: int = 15):
    score = torch.cat([item["score"] for item in records]).double()
    windows = [item["window"] for item in records]
    normal = torch.cat([item.normal_count for item in windows]).double()
    attack = torch.cat([item.attack_count for item in windows]).double()
    total = normal + attack
    total_weight = float(total.sum().item())
    rows = []
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        selected = (score >= lower) & (score <= upper if index == bins - 1 else score < upper)
        weight = float(total[selected].sum().item())
        rows.append({
            "bin": index,
            "lower": lower,
            "upper": upper,
            "flow_weight": weight,
            "fraction": weight / max(total_weight, 1.0),
            "mean_confidence": (
                float((score[selected] * total[selected]).sum().item()) / weight
                if weight else float("nan")
            ),
            "attack_rate": (
                float(attack[selected].sum().item()) / weight
                if weight else float("nan")
            ),
        })
    return rows


def _benign_profile(windows: Sequence[TrafficWindow]):
    feature_rows = []
    edge_types = []
    for window in windows:
        benign = window.attack_count <= 0
        if not benign.any():
            benign = window.normal_count > window.attack_count
        if benign.any():
            feature_rows.append(window.flow_features[benign].float())
            edge_types.append(window.edge_type[benign].long())
    features = torch.cat(feature_rows, dim=0)
    relations = torch.cat(edge_types, dim=0)
    return {
        "feature_median": features.median(dim=0).values,
        "common_edge_type": int(torch.bincount(relations).argmax().item()),
    }


def _reorder_window(window: TrafficWindow, order: Tensor) -> TrafficWindow:
    class_counts = None if window.class_counts is None else window.class_counts[order]
    return replace(
        window,
        src=window.src[order], dst=window.dst[order],
        global_src=window.global_src[order], global_dst=window.global_dst[order],
        timestamp=window.timestamp[order], edge_type=window.edge_type[order],
        flow_features=window.flow_features[order], target=window.target[order],
        normal_count=window.normal_count[order], attack_count=window.attack_count[order],
        class_counts=class_counts,
    )


def _attack_window(
    window: TrafficWindow,
    clean_score: Tensor,
    attack: str,
    budget: float,
    severity: float,
    profile: Mapping[str, object],
) -> Tuple[TrafficWindow, Tensor]:
    candidates = torch.where(window.attack_count > 0)[0]
    selected = torch.zeros(window.num_edges, dtype=torch.bool)
    if candidates.numel() == 0:
        return window, selected
    count = min(candidates.numel(), max(1, int(math.ceil(budget * candidates.numel()))))
    ranked = candidates[torch.argsort(clean_score[candidates], descending=True)]
    selected[ranked[:count]] = True
    indices = torch.where(selected)[0]
    features = window.flow_features.clone()
    edge_type = window.edge_type.clone()
    src, dst = window.src.clone(), window.dst.clone()
    global_src, global_dst = window.global_src.clone(), window.global_dst.clone()
    timestamp = window.timestamp.clone()
    if attack in {"feature_mimicry", "adaptive_multimodal"}:
        median = profile["feature_median"].to(features)
        features[indices] = (1.0 - severity) * features[indices] + severity * median
    if attack in {"edge_type_camouflage", "adaptive_multimodal"}:
        edge_type[indices] = int(profile["common_edge_type"])
    if attack in {"topology_churn", "adaptive_multimodal"}:
        benign = torch.where(window.attack_count <= 0)[0]
        if benign.numel():
            donor = benign[torch.arange(indices.numel()) % benign.numel()]
            alternate = torch.arange(indices.numel()) % 2 == 0
            if alternate.any():
                src[indices[alternate]] = window.src[donor[alternate]]
                global_src[indices[alternate]] = window.global_src[donor[alternate]]
            if (~alternate).any():
                dst[indices[~alternate]] = window.dst[donor[~alternate]]
                global_dst[indices[~alternate]] = window.global_dst[donor[~alternate]]
    if attack in {"timing_spread", "adaptive_multimodal"} and indices.numel() > 1:
        low, high = float(timestamp.min()), float(timestamp.max())
        timestamp[indices] = torch.linspace(low, high, indices.numel(), dtype=timestamp.dtype)
    if attack in {"timing_spread", "adaptive_multimodal"}:
        order = torch.argsort(timestamp, stable=True)
    else:
        order = torch.arange(window.num_edges)
    attacked = replace(
        window,
        src=src[order], dst=dst[order],
        global_src=global_src[order], global_dst=global_dst[order],
        timestamp=timestamp[order], edge_type=edge_type[order],
        flow_features=features[order], target=window.target[order],
        normal_count=window.normal_count[order],
        attack_count=window.attack_count[order],
        class_counts=(
            None if window.class_counts is None else window.class_counts[order]
        ),
    )
    selected = selected[order]
    return attacked, selected


def _robustness_rows(
    model,
    split,
    records,
    device,
    threshold: float,
    budgets: Sequence[float],
    severity: float,
):
    clean_scores = [item["score"] for item in records]
    clean_all = torch.cat(clean_scores)
    clean_metrics = flow_classification_metrics(
        torch.cat([w.normal_count for w in split.test]),
        torch.cat([w.attack_count for w in split.test]),
        clean_all,
        threshold,
    )
    rows = [{
        "attack": "clean", "budget": 0.0, "severity": 0.0,
        **clean_metrics, "f1_retention": 1.0,
        "auprc_retention": 1.0, "targeted_evasion_rate": 0.0,
    }]
    profile = _benign_profile(split.fit)
    for attack in ATTACKS:
        for budget in budgets:
            attacked_windows = []
            selected_parts = []
            for window, score in zip(split.test, clean_scores):
                attacked, selected = _attack_window(
                    window, score, attack, budget, severity, profile
                )
                attacked_windows.append(attacked)
                selected_parts.append(selected)
            adv_score, _, adv_normal, adv_attack, _, _ = evaluate(
                model, attacked_windows, device
            )
            metrics = flow_classification_metrics(
                adv_normal, adv_attack, adv_score, threshold
            )
            selected = torch.cat(selected_parts)
            detected_clean = selected & (clean_all >= threshold)
            evaded = detected_clean & (adv_score < threshold)
            attack_weight = torch.cat([w.attack_count for w in attacked_windows]).double()
            denominator = float(attack_weight[detected_clean].sum().item())
            numerator = float(attack_weight[evaded].sum().item())
            rows.append({
                "attack": attack, "budget": budget, "severity": severity,
                **metrics,
                "f1_retention": metrics["f1"] / max(clean_metrics["f1"], 1.0e-12),
                "auprc_retention": metrics["auprc"] / max(clean_metrics["auprc"], 1.0e-12),
                "selected_edges": int(selected.sum().item()),
                "targeted_evasion_rate": numerator / max(denominator, 1.0e-12),
            })
    return rows


def _reduce_edge_tensor(value: Optional[Tensor], edges: int) -> Optional[Tensor]:
    if value is None or value.numel() == 0:
        return None
    value = value.float()
    if value.shape[0] != edges:
        return None
    while value.ndim > 1:
        value = value.mean(dim=-1)
    return value


def _explanation_rows(records, threshold: float, top_k: int = 64):
    rows = []
    for record in records:
        window = record["window"]
        score = record["score"]
        order = torch.argsort(score, descending=True)[: min(top_k, window.num_edges)]
        contribution = record["contribution"]
        reliability = record["reliability"]
        gate_values = {
            name: _reduce_edge_tensor(record[name], window.num_edges)
            for name in ("input_gate", "memory_gate", "output_gate")
        }
        for edge_index in order.tolist():
            row = {
                "window": window.window_id,
                "edge_index": edge_index,
                "src": int(window.global_src[edge_index]),
                "dst": int(window.global_dst[edge_index]),
                "timestamp": float(window.timestamp[edge_index]),
                "edge_type": int(window.edge_type[edge_index]),
                "score": float(score[edge_index]),
                "predicted": int(score[edge_index] >= threshold),
                "target": int(window.target[edge_index]),
                "normal_count": float(window.normal_count[edge_index]),
                "attack_count": float(window.attack_count[edge_index]),
            }
            if contribution is not None:
                row.update({
                    "contribution_attribute": float(contribution[edge_index, 0]),
                    "contribution_structure": float(contribution[edge_index, 1]),
                    "contribution_causal": float(contribution[edge_index, 2]),
                })
            if reliability is not None:
                row.update({
                    "reliability_attribute": float(reliability[edge_index, 0]),
                    "reliability_structure": float(reliability[edge_index, 1]),
                    "reliability_causal": float(reliability[edge_index, 2]),
                })
            for name, values in gate_values.items():
                if values is not None:
                    row[name] = float(values[edge_index])
            rows.append(row)
    rows.sort(key=lambda item: item["score"], reverse=True)
    return rows


@torch.no_grad()
def _view_counterfactual_rows(model, windows, device, clean_records):
    clean = torch.cat([item["score"] for item in clean_records])
    rows = []
    edge_rows = []
    names = ("attribute", "structure", "causal")
    for removed_index, name in enumerate(names):
        state: Optional[DHTTGNState] = None
        scores = []
        for window, clean_record in zip(windows, clean_records):
            item = window.to(device)
            view_mask = torch.ones((item.num_edges, 3), dtype=torch.bool, device=device)
            view_mask[:, removed_index] = False
            output = model(item, temporal_state=state, view_mask=view_mask)
            state = None if output.temporal_state is None else output.temporal_state.detached()
            counterfactual_part = output.probability.detach().cpu()
            scores.append(counterfactual_part)
            clean_part = clean_record["score"]
            top = torch.argsort(clean_part, descending=True)[: min(64, window.num_edges)]
            for edge_index in top.tolist():
                edge_rows.append({
                    "window": window.window_id,
                    "edge_index": edge_index,
                    "intervention": "remove_" + name,
                    "clean_probability": float(clean_part[edge_index]),
                    "counterfactual_probability": float(counterfactual_part[edge_index]),
                    "probability_drop": float(
                        clean_part[edge_index] - counterfactual_part[edge_index]
                    ),
                    "src": int(window.global_src[edge_index]),
                    "dst": int(window.global_dst[edge_index]),
                    "timestamp": float(window.timestamp[edge_index]),
                })
        counterfactual = torch.cat(scores)
        delta = clean - counterfactual
        rows.append({
            "intervention": "remove_" + name,
            "mean_probability_drop": float(delta.mean().item()),
            "mean_absolute_change": float(delta.abs().mean().item()),
            "p95_absolute_change": float(torch.quantile(delta.abs(), 0.95).item()),
            "positive_drop_fraction": float((delta > 0).float().mean().item()),
        })
    return rows, edge_rows


def _node_importance_rows(explanations: Sequence[Mapping[str, object]]):
    nodes: Dict[int, Dict[str, float]] = {}
    for edge in explanations:
        for endpoint, role in ((int(edge["src"]), "source"), (int(edge["dst"]), "destination")):
            item = nodes.setdefault(endpoint, {
                "node_id": endpoint,
                "incident_top_edges": 0.0,
                "source_occurrences": 0.0,
                "destination_occurrences": 0.0,
                "score_sum": 0.0,
                "max_score": 0.0,
                "attribute_contribution_sum": 0.0,
                "structure_contribution_sum": 0.0,
                "causal_contribution_sum": 0.0,
            })
            item["incident_top_edges"] += 1.0
            item[role + "_occurrences"] += 1.0
            item["score_sum"] += float(edge["score"])
            item["max_score"] = max(item["max_score"], float(edge["score"]))
            for view in ("attribute", "structure", "causal"):
                key = "contribution_" + view
                if key in edge:
                    item[view + "_contribution_sum"] += float(edge[key])
    rows = []
    for item in nodes.values():
        count = max(item["incident_top_edges"], 1.0)
        item["mean_score"] = item["score_sum"] / count
        item["importance"] = item["max_score"] + math.log1p(count) * item["mean_score"]
        for view in ("attribute", "structure", "causal"):
            item["mean_" + view + "_contribution"] = (
                item[view + "_contribution_sum"] / count
            )
        rows.append(item)
    rows.sort(key=lambda item: item["importance"], reverse=True)
    for rank, item in enumerate(rows, start=1):
        item["rank"] = rank
    return rows


def _feature_gradient_rows(model, windows, fit_windows, device):
    """Label-free local gradient attribution over the highest-scoring edges."""

    profile = _benign_profile(fit_windows)
    baseline = profile["feature_median"].to(device)
    importance = None
    signed = None
    selected_total = 0
    state: Optional[DHTTGNState] = None
    model.eval()
    for window in windows:
        model.zero_grad(set_to_none=True)
        item = window.to(device)
        features = item.flow_features.detach().clone().requires_grad_(True)
        attributed = replace(item, flow_features=features)
        output = model(attributed, temporal_state=state)
        state = None if output.temporal_state is None else output.temporal_state.detached()
        selected_count = min(128, item.num_edges)
        selected = torch.argsort(output.probability.detach(), descending=True)[:selected_count]
        objective = output.logits.index_select(0, selected).mean()
        objective.backward()
        gradient = features.grad
        if gradient is None:
            continue
        local_signed = gradient.index_select(0, selected) * (
            features.detach().index_select(0, selected) - baseline.view(1, -1)
        )
        local_importance = local_signed.abs().sum(dim=0)
        local_signed_sum = local_signed.sum(dim=0)
        importance = local_importance if importance is None else importance + local_importance
        signed = local_signed_sum if signed is None else signed + local_signed_sum
        selected_total += selected_count
    model.zero_grad(set_to_none=True)
    if importance is None or signed is None:
        return []
    importance = importance.detach().cpu() / max(selected_total, 1)
    signed = signed.detach().cpu() / max(selected_total, 1)
    rows = []
    for index in range(int(importance.numel())):
        rows.append({
            "feature_index": index,
            "mean_abs_gradient_x_baseline": float(importance[index]),
            "mean_signed_gradient_x_baseline": float(signed[index]),
            "selected_high_score_edges": selected_total,
        })
    rows.sort(key=lambda item: item["mean_abs_gradient_x_baseline"], reverse=True)
    for rank, item in enumerate(rows, start=1):
        item["rank"] = rank
    return rows


def _trace_rows(explanations: Sequence[Mapping[str, object]], windows, top_poi: int = 32):
    window_map = {window.window_id: window for window in windows}
    rows = []
    for poi_rank, poi in enumerate(explanations[:top_poi], start=1):
        window = window_map[str(poi["window"])]
        edge_index = int(poi["edge_index"])
        src = window.global_src[edge_index]
        dst = window.global_dst[edge_index]
        timestamp = window.timestamp[edge_index]
        shared = (
            (window.global_src == src) | (window.global_dst == src)
            | (window.global_src == dst) | (window.global_dst == dst)
        )
        temporal = window.timestamp <= timestamp
        candidate = torch.where(shared & temporal)[0]
        if candidate.numel() > 24:
            candidate = candidate[-24:]
        for context_index in candidate.tolist():
            if context_index == edge_index:
                role = "poi"
            elif window.global_src[context_index] == src or window.global_dst[context_index] == src:
                role = "source_context"
            else:
                role = "destination_context"
            rows.append({
                "poi_rank": poi_rank,
                "window": window.window_id,
                "poi_edge_index": edge_index,
                "context_edge_index": context_index,
                "role": role,
                "src": int(window.global_src[context_index]),
                "dst": int(window.global_dst[context_index]),
                "timestamp": float(window.timestamp[context_index]),
                "time_to_poi": float(timestamp - window.timestamp[context_index]),
                "edge_type": int(window.edge_type[context_index]),
            })
    return rows


@torch.no_grad()
def _efficiency(model, windows, device, checkpoint: Path):
    model.eval()
    state: Optional[DHTTGNState] = None
    latencies = []
    edge_total = 0
    flow_total = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for window in windows:
        item = window.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        output = model(item, temporal_state=state)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latencies.append((time.perf_counter() - start) * 1000.0)
        state = None if output.temporal_state is None else output.temporal_state.detached()
        edge_total += window.num_edges
        flow_total += float((window.normal_count + window.attack_count).sum().item())
    latency = torch.tensor(latencies, dtype=torch.float64)
    elapsed = float(latency.sum().item()) / 1000.0
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "trainable_parameters": trainable,
        "total_parameters": total,
        "checkpoint_mb": checkpoint.stat().st_size / (1024.0 ** 2),
        "test_windows": len(windows),
        "test_edges": edge_total,
        "test_flows": flow_total,
        "mean_window_latency_ms": float(latency.mean().item()),
        "p95_window_latency_ms": float(torch.quantile(latency, 0.95).item()),
        "events_per_second": edge_total / max(elapsed, 1.0e-12),
        "flows_per_second": flow_total / max(elapsed, 1.0e-12),
        "gpu_peak_mb": (
            torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            if device.type == "cuda" else float("nan")
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--variant", default="paper9_full")
    parser.add_argument("--config", default=str(ROOT / "configs" / "gatedprov_traffic_six.yaml"))
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--budgets", nargs="*", type=float, default=(0.05, 0.10, 0.20))
    parser.add_argument("--severity", type=float, default=0.65)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    training = dict(config["training"])
    training.update(config.get("dataset_overrides", {}).get(args.dataset, {}))
    set_seed(int(training["seed"]))
    run_root = Path(args.run_root)
    model_root = run_root / args.dataset / args.variant
    checkpoint = model_root / "best_model.pt"
    result_path = model_root / "result.json"
    if not checkpoint.is_file() or not result_path.is_file():
        raise FileNotFoundError("trained checkpoint/result not found under %s" % model_root)
    trained_result = json.loads(result_path.read_text(encoding="utf-8"))
    threshold = float(trained_result["validation_threshold"])
    split, model = _load_model(args.dataset, args.variant, config, checkpoint, device)
    output_root = run_root / args.dataset / "paper9_posthoc"
    output_root.mkdir(parents=True, exist_ok=True)

    records, logits, class_counts = _collect_outputs(model, split.test, device)
    class_rows, class_summary = _multiclass_rows(logits, class_counts)
    _save_csv(output_root / "multiclass_per_class.csv", class_rows)
    (output_root / "multiclass_summary.json").write_text(
        json.dumps(class_summary, indent=2), encoding="utf-8"
    )
    _save_csv(output_root / "calibration_bins.csv", _calibration_rows(records))

    robustness = _robustness_rows(
        model, split, records, device, threshold, args.budgets, args.severity
    )
    _save_csv(output_root / "semantic_evasion_robustness.csv", robustness)

    explanations = _explanation_rows(records, threshold)
    _save_csv(output_root / "top_anomalous_edges.csv", explanations)
    counterfactual, edge_counterfactual = _view_counterfactual_rows(
        model, split.test, device, records
    )
    _save_csv(output_root / "view_counterfactuals.csv", counterfactual)
    _save_csv(output_root / "top_edge_view_counterfactuals.csv", edge_counterfactual)
    _save_csv(output_root / "node_importance.csv", _node_importance_rows(explanations))
    feature_importance = _feature_gradient_rows(
        model, split.test, split.fit, device
    )
    _save_csv(output_root / "feature_gradient_importance.csv", feature_importance)
    traces = _trace_rows(explanations, split.test)
    _save_csv(output_root / "attack_trace_edges.csv", traces)

    efficiency = _efficiency(model, split.test, device, checkpoint)
    efficiency.update({
        "dataset": args.dataset,
        "variant": args.variant,
        "training_seconds": trained_result.get("training_seconds"),
        "training_gpu_peak_mb": trained_result.get("gpu_peak_mb"),
    })
    (output_root / "efficiency.json").write_text(
        json.dumps(efficiency, indent=2), encoding="utf-8"
    )
    summary = {
        "dataset": args.dataset,
        "variant": args.variant,
        "checkpoint": str(checkpoint),
        "threshold_source": "validation_only",
        "validation_threshold": threshold,
        "test_f1": trained_result["test_f1"],
        "test_auprc": trained_result["test_auprc"],
        "multiclass": class_summary,
        "robustness_conditions": len(robustness),
        "explanation_edges": len(explanations),
        "counterfactuals": len(counterfactual),
        "edge_counterfactuals": len(edge_counterfactual),
        "feature_importance_rows": len(feature_importance),
        "trace_edges": len(traces),
        "efficiency": efficiency,
    }
    (output_root / "posthoc_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
