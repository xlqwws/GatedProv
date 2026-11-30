"""Detection, continual-learning, and experiment reporting metrics."""

from __future__ import annotations

import csv
import math
import statistics
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class BinaryMetrics:
    precision: float
    recall: float
    f1: float
    mcc: float
    far: float
    tp: int
    fp: int
    tn: int
    fn: int
    threshold: float
    support: int
    auprc: float = float("nan")
    ece: float = float("nan")
    brier: float = float("nan")
    nll: float = float("nan")


@dataclass(frozen=True)
class DetectionDelayMetrics:
    mean_delay: float
    median_delay: float
    p95_delay: float
    restricted_mean_delay: float
    detected_attacks: int
    missed_attacks: int
    detection_rate: float
    per_attack_delay: Mapping[str, Optional[float]]


@dataclass(frozen=True)
class ContinualSummary:
    average_continual_f1: float
    worst_phase_f1: float
    final_forgetting: float
    average_forgetting: float
    average_adaptation_gain: float
    num_phases: int
    average_continual_auprc: float = float("nan")
    worst_phase_auprc: float = float("nan")
    average_ece: float = float("nan")
    average_brier: float = float("nan")
    average_nll: float = float("nan")


@dataclass(frozen=True)
class PhaseMetrics:
    seed: int
    method: str
    strategy: str
    ablation: str
    phase: int
    split: str
    pre_or_post: str
    precision: float
    recall: float
    f1: float
    mcc: float
    far: float
    auprc: float = float("nan")
    ece: float = float("nan")
    brier: float = float("nan")
    nll: float = float("nan")
    detection_delay: float = float("nan")
    detection_miss_rate: float = float("nan")
    adaptation_gain: float = float("nan")
    forgetting: float = float("nan")
    gpu_peak_mb: float = float("nan")
    events_per_second: float = float("nan")
    end_to_end_events_per_second: float = float("nan")
    adaptation_seconds: float = float("nan")
    attention_entropy: float = float("nan")
    attention_to_attribute: float = float("nan")
    attention_to_structure: float = float("nan")
    attention_to_causal: float = float("nan")
    input_gate_mean: float = float("nan")
    memory_gate_mean: float = float("nan")
    output_gate_mean: float = float("nan")
    ffn_input_gate_mean: float = float("nan")
    ffn_memory_gate_mean: float = float("nan")
    ffn_output_gate_mean: float = float("nan")
    temperature: float = 1.0
    calibration_bias: float = 0.0
    model_update_accepted: float = float("nan")
    model_update_scale: float = float("nan")
    guard_f1_before: float = float("nan")
    guard_f1_after: float = float("nan")
    guard_loss_before: float = float("nan")
    guard_loss_after: float = float("nan")
    threshold_before: float = float("nan")
    threshold_candidate: float = float("nan")
    threshold_after: float = float("nan")
    threshold_update_accepted: float = float("nan")
    prototype_adapter_weight_before: float = float("nan")
    prototype_adapter_weight_candidate: float = float("nan")
    prototype_adapter_weight_after: float = float("nan")
    prototype_adapter_attribute_weight_before: float = float("nan")
    prototype_adapter_structure_weight_before: float = float("nan")
    prototype_adapter_causal_weight_before: float = float("nan")
    prototype_adapter_attribute_weight_candidate: float = float("nan")
    prototype_adapter_structure_weight_candidate: float = float("nan")
    prototype_adapter_causal_weight_candidate: float = float("nan")
    prototype_adapter_attribute_weight_after: float = float("nan")
    prototype_adapter_structure_weight_after: float = float("nan")
    prototype_adapter_causal_weight_after: float = float("nan")
    prototype_adapter_update_accepted: float = float("nan")
    prototype_adapter_shrink: float = float("nan")
    prototype_adapter_guard_f1_before: float = float("nan")
    prototype_adapter_guard_f1_after: float = float("nan")
    prototype_adapter_guard_auprc_before: float = float("nan")
    prototype_adapter_guard_auprc_after: float = float("nan")
    prototype_adapter_guard_loss_before: float = float("nan")
    prototype_adapter_guard_loss_after: float = float("nan")
    prototype_adapter_anchor_f1_before: float = float("nan")
    prototype_adapter_anchor_f1_after: float = float("nan")
    trainable_parameters: int = 0
    total_parameters: int = 0

    def __post_init__(self) -> None:
        if self.pre_or_post not in ("pre_update", "post_update", "anchor"):
            raise ValueError("pre_or_post must be pre_update, post_update, or anchor")
        if self.phase < 0:
            raise ValueError("phase cannot be negative")


METRIC_COLUMNS = (
    "precision",
    "recall",
    "f1",
    "mcc",
    "far",
    "auprc",
    "ece",
    "brier",
    "nll",
    "detection_delay",
    "detection_miss_rate",
    "adaptation_gain",
    "forgetting",
    "gpu_peak_mb",
    "events_per_second",
    "end_to_end_events_per_second",
    "adaptation_seconds",
    "attention_entropy",
    "attention_to_attribute",
    "attention_to_structure",
    "attention_to_causal",
    "input_gate_mean",
    "memory_gate_mean",
    "output_gate_mean",
    "ffn_input_gate_mean",
    "ffn_memory_gate_mean",
    "ffn_output_gate_mean",
    "temperature",
    "calibration_bias",
    "model_update_accepted",
    "model_update_scale",
    "guard_f1_before",
    "guard_f1_after",
    "guard_loss_before",
    "guard_loss_after",
    "threshold_before",
    "threshold_candidate",
    "threshold_after",
    "threshold_update_accepted",
    "prototype_adapter_weight_before",
    "prototype_adapter_weight_candidate",
    "prototype_adapter_weight_after",
    "prototype_adapter_attribute_weight_before",
    "prototype_adapter_structure_weight_before",
    "prototype_adapter_causal_weight_before",
    "prototype_adapter_attribute_weight_candidate",
    "prototype_adapter_structure_weight_candidate",
    "prototype_adapter_causal_weight_candidate",
    "prototype_adapter_attribute_weight_after",
    "prototype_adapter_structure_weight_after",
    "prototype_adapter_causal_weight_after",
    "prototype_adapter_update_accepted",
    "prototype_adapter_shrink",
    "prototype_adapter_guard_f1_before",
    "prototype_adapter_guard_f1_after",
    "prototype_adapter_guard_auprc_before",
    "prototype_adapter_guard_auprc_after",
    "prototype_adapter_guard_loss_before",
    "prototype_adapter_guard_loss_after",
    "prototype_adapter_anchor_f1_before",
    "prototype_adapter_anchor_f1_after",
    "trainable_parameters",
    "total_parameters",
)

GROUP_COLUMNS = (
    "method",
    "strategy",
    "ablation",
    "phase",
    "split",
    "pre_or_post",
)


def _as_cpu_tensor(value: Tensor, dtype: torch.dtype) -> Tensor:
    if not isinstance(value, Tensor):
        value = torch.as_tensor(value)
    return value.detach().to(device="cpu", dtype=dtype).reshape(-1)


def _classification_equivalent_midpoint(
    scores: Tensor,
    threshold: float,
    margin_mode: str,
) -> float:
    """Move a selected cut inside its adjacent score gap without changing labels."""

    if margin_mode == "none":
        return float(threshold)
    predicted = scores >= float(threshold)
    if not predicted.any().item() or predicted.all().item():
        return float(threshold)

    # With prediction = score >= threshold, these are the two adjacent
    # distinct score levels on either side of the already-selected cut.
    highest_excluded = float(scores[~predicted].max().item())
    lowest_included = float(scores[predicted].min().item())
    if not highest_excluded < lowest_included:
        return float(threshold)

    if (
        margin_mode == "logit_midpoint"
        and 0.0 < highest_excluded < lowest_included < 1.0
    ):
        lower_logit = math.log(highest_excluded) - math.log1p(
            -highest_excluded
        )
        upper_logit = math.log(lowest_included) - math.log1p(
            -lowest_included
        )
        midpoint = float(
            torch.sigmoid(
                torch.tensor(
                    0.5 * (lower_logit + upper_logit), dtype=torch.float64
                )
            ).item()
        )
    else:
        # Probability space is also the well-defined fallback when a boundary
        # is exactly zero or one and its logit is infinite.
        midpoint = 0.5 * (highest_excluded + lowest_included)

    # Adjacent representable floats need not have a representable interior.
    # Falling back to the included level preserves the original predictions.
    if not highest_excluded < midpoint <= lowest_included:
        return lowest_included
    return midpoint


def binary_classification_metrics(
    target: Tensor,
    score: Tensor,
    threshold: float,
    mask: Optional[Tensor] = None,
) -> BinaryMetrics:
    """Compute binary metrics with FAR = FP / (FP + TN)."""

    target_cpu = _as_cpu_tensor(target, torch.long)
    score_cpu = _as_cpu_tensor(score, torch.float64)
    if target_cpu.shape != score_cpu.shape:
        raise ValueError("target and score must have identical shape")
    if mask is not None:
        mask_cpu = _as_cpu_tensor(mask, torch.bool)
        if mask_cpu.shape != target_cpu.shape:
            raise ValueError("mask and target must have identical shape")
        target_cpu = target_cpu[mask_cpu]
        score_cpu = score_cpu[mask_cpu]
    if not target_cpu.numel():
        raise ValueError("cannot compute metrics on an empty selection")
    if torch.any((target_cpu != 0) & (target_cpu != 1)).item():
        raise ValueError("target must contain only 0 and 1")
    if not torch.isfinite(score_cpu).all().item() or not math.isfinite(threshold):
        raise ValueError("scores and threshold must be finite")

    if torch.any((score_cpu < 0.0) | (score_cpu > 1.0)).item():
        raise ValueError("scores must be probabilities in [0, 1]")

    prediction = score_cpu >= float(threshold)
    positive = target_cpu == 1
    negative = ~positive
    tp = int((prediction & positive).sum().item())
    fp = int((prediction & negative).sum().item())
    tn = int((~prediction & negative).sum().item())
    fn = int((~prediction & positive).sum().item())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    far = fp / (fp + tn) if fp + tn else 0.0
    denominator = math.sqrt(
        float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    )
    mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0

    # Non-interpolated average precision.  Equal-score samples are consumed as
    # one threshold group, making the result deterministic and independent of
    # their input order.
    positives = int(positive.sum().item())
    auprc = 0.0
    if positives:
        order = torch.argsort(score_cpu, descending=True, stable=True)
        ordered_score = score_cpu[order]
        ordered_target = target_cpu[order].to(dtype=torch.float64)
        cumulative_tp = ordered_target.cumsum(dim=0)
        group_end = torch.ones_like(ordered_score, dtype=torch.bool)
        if ordered_score.numel() > 1:
            group_end[:-1] = ordered_score[:-1] != ordered_score[1:]
        end_indices = group_end.nonzero(as_tuple=False).reshape(-1)
        tp_at_threshold = cumulative_tp.index_select(0, end_indices)
        predicted_at_threshold = end_indices.to(dtype=torch.float64) + 1.0
        recall_at_threshold = tp_at_threshold / float(positives)
        precision_at_threshold = tp_at_threshold / predicted_at_threshold
        previous_recall = torch.cat(
            (recall_at_threshold.new_zeros(1), recall_at_threshold[:-1])
        )
        auprc = float(
            ((recall_at_threshold - previous_recall) * precision_at_threshold)
            .sum()
            .item()
        )

    target_probability = target_cpu.to(dtype=torch.float64)
    brier = float(torch.mean((score_cpu - target_probability).square()).item())
    epsilon = torch.finfo(torch.float64).eps
    clipped = score_cpu.clamp(min=epsilon, max=1.0 - epsilon)
    nll = float(
        torch.mean(
            -(target_probability * clipped.log())
            - ((1.0 - target_probability) * (1.0 - clipped).log())
        ).item()
    )
    ece = 0.0
    num_bins = 15
    for bin_index in range(num_bins):
        lower = bin_index / num_bins
        upper = (bin_index + 1) / num_bins
        if bin_index + 1 == num_bins:
            in_bin = (score_cpu >= lower) & (score_cpu <= upper)
        else:
            in_bin = (score_cpu >= lower) & (score_cpu < upper)
        count = int(in_bin.sum().item())
        if count:
            confidence = float(score_cpu[in_bin].mean().item())
            accuracy = float(target_probability[in_bin].mean().item())
            ece += (count / int(score_cpu.numel())) * abs(confidence - accuracy)
    return BinaryMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        mcc=mcc,
        far=far,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        threshold=float(threshold),
        support=int(target_cpu.numel()),
        auprc=auprc,
        ece=ece,
        brier=brier,
        nll=nll,
    )


def select_validation_threshold(
    validation_target: Tensor,
    validation_score: Tensor,
    criterion: str = "max_f1",
    target_far: Optional[float] = None,
    margin_mode: str = "none",
) -> Tuple[float, BinaryMetrics]:
    """Select a threshold from a validation set; test labels are not accepted.

    An optional midpoint is applied only after selecting the best classification
    cut, so it cannot change validation predictions or criterion tie-breaking.
    """

    if criterion not in ("max_f1", "target_far"):
        raise ValueError("criterion must be max_f1 or target_far")
    if margin_mode not in (
        "none",
        "probability_midpoint",
        "logit_midpoint",
    ):
        raise ValueError(
            "margin_mode must be none, probability_midpoint, or logit_midpoint"
        )
    if criterion == "target_far":
        if target_far is None or not 0.0 <= target_far <= 1.0:
            raise ValueError("target_far must be in [0, 1]")
    scores = _as_cpu_tensor(validation_score, torch.float64)
    if not scores.numel():
        raise ValueError("validation scores cannot be empty")
    if not torch.isfinite(scores).all().item():
        raise ValueError("validation scores must be finite")
    unique_scores = sorted(set(float(value) for value in scores.tolist()), reverse=True)
    maximum = torch.tensor(unique_scores[0], dtype=torch.float64)
    above_max = float(
        torch.nextafter(maximum, torch.tensor(math.inf, dtype=torch.float64)).item()
    )
    candidates = [above_max] + unique_scores
    evaluated = [
        binary_classification_metrics(
            validation_target, validation_score, threshold
        )
        for threshold in candidates
    ]
    if criterion == "max_f1":
        best = max(
            evaluated,
            key=lambda item: (item.f1, item.mcc, item.precision, item.threshold),
        )
    else:
        eligible = [item for item in evaluated if item.far <= float(target_far)]
        best = max(
            eligible,
            key=lambda item: (item.recall, item.precision, item.threshold),
        )
    threshold = _classification_equivalent_midpoint(
        scores, best.threshold, margin_mode
    )
    if threshold != best.threshold:
        best = binary_classification_metrics(
            validation_target, validation_score, threshold
        )
    return threshold, best


def _percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def detection_delay_metrics(
    attack_id: Sequence[Optional[str]],
    timestamp: Tensor,
    target: Tensor,
    score: Tensor,
    threshold: float,
) -> DetectionDelayMetrics:
    """Measure first-alert delay per attack and report misses separately."""

    timestamps = _as_cpu_tensor(timestamp, torch.float64)
    targets = _as_cpu_tensor(target, torch.long)
    scores = _as_cpu_tensor(score, torch.float64)
    if not (len(attack_id) == timestamps.numel() == targets.numel() == scores.numel()):
        raise ValueError("attack IDs, timestamps, targets, and scores must align")
    if timestamps.numel() and (
        not torch.isfinite(timestamps).all().item()
        or not torch.isfinite(scores).all().item()
    ):
        raise ValueError("timestamps and scores must be finite")
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if torch.any((targets != 0) & (targets != 1)).item():
        raise ValueError("target must contain only 0 and 1")

    grouped: Dict[str, List[int]] = {}
    for index, value in enumerate(attack_id):
        if value is None:
            continue
        grouped.setdefault(str(value), []).append(index)

    per_attack: Dict[str, Optional[float]] = {}
    detected_delays: List[float] = []
    restricted_delays: List[float] = []
    for identifier, indices in grouped.items():
        attack_indices = [index for index in indices if int(targets[index].item()) == 1]
        if not attack_indices:
            continue
        start = min(float(timestamps[index].item()) for index in attack_indices)
        end = max(float(timestamps[index].item()) for index in indices)
        alert_times = [
            float(timestamps[index].item())
            for index in indices
            if float(timestamps[index].item()) >= start
            and float(scores[index].item()) >= threshold
        ]
        if alert_times:
            delay = max(0.0, min(alert_times) - start)
            per_attack[identifier] = delay
            detected_delays.append(delay)
            restricted_delays.append(delay)
        else:
            per_attack[identifier] = None
            restricted_delays.append(max(0.0, end - start))

    detected = len(detected_delays)
    missed = len(per_attack) - detected
    total = detected + missed
    return DetectionDelayMetrics(
        mean_delay=(statistics.fmean(detected_delays) if detected else float("nan")),
        median_delay=(statistics.median(detected_delays) if detected else float("nan")),
        p95_delay=_percentile(detected_delays, 0.95),
        restricted_mean_delay=(
            statistics.fmean(restricted_delays) if restricted_delays else float("nan")
        ),
        detected_attacks=detected,
        missed_attacks=missed,
        detection_rate=detected / total if total else 0.0,
        per_attack_delay=per_attack,
    )


def adaptation_gain(pre_update_f1: float, post_update_f1: float) -> float:
    return float(post_update_f1) - float(pre_update_f1)


def forgetting(initial_anchor_f1: float, current_anchor_f1: float) -> float:
    return float(initial_anchor_f1) - float(current_anchor_f1)


def continual_summary(
    post_update_f1: Sequence[float],
    forgetting_values: Sequence[float],
    adaptation_gains: Sequence[float],
    post_update_auprc: Sequence[float] = (),
    post_update_ece: Sequence[float] = (),
    post_update_brier: Sequence[float] = (),
    post_update_nll: Sequence[float] = (),
) -> ContinualSummary:
    if not post_update_f1:
        raise ValueError("post_update_f1 cannot be empty")
    if forgetting_values and len(forgetting_values) != len(post_update_f1):
        raise ValueError("forgetting values must align with phases")
    if adaptation_gains and len(adaptation_gains) != len(post_update_f1):
        raise ValueError("adaptation gains must align with phases")
    for name, values in (
        ("AUPRC", post_update_auprc),
        ("ECE", post_update_ece),
        ("Brier", post_update_brier),
        ("NLL", post_update_nll),
    ):
        if values and len(values) != len(post_update_f1):
            raise ValueError("%s values must align with phases" % name)
    return ContinualSummary(
        average_continual_f1=statistics.fmean(post_update_f1),
        worst_phase_f1=min(post_update_f1),
        final_forgetting=(forgetting_values[-1] if forgetting_values else float("nan")),
        average_forgetting=(
            statistics.fmean(forgetting_values)
            if forgetting_values
            else float("nan")
        ),
        average_adaptation_gain=(
            statistics.fmean(adaptation_gains)
            if adaptation_gains
            else float("nan")
        ),
        num_phases=len(post_update_f1),
        average_continual_auprc=(
            statistics.fmean(post_update_auprc)
            if post_update_auprc
            else float("nan")
        ),
        worst_phase_auprc=(
            min(post_update_auprc) if post_update_auprc else float("nan")
        ),
        average_ece=(
            statistics.fmean(post_update_ece)
            if post_update_ece
            else float("nan")
        ),
        average_brier=(
            statistics.fmean(post_update_brier)
            if post_update_brier
            else float("nan")
        ),
        average_nll=(
            statistics.fmean(post_update_nll)
            if post_update_nll
            else float("nan")
        ),
    )


def save_phase_metrics_csv(records: Iterable[PhaseMetrics], path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    field_names = [field.name for field in fields(PhaseMetrics)]
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=field_names)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def _finite_values(records: Sequence[PhaseMetrics], metric: str) -> List[float]:
    values = [float(getattr(record, metric)) for record in records]
    return [value for value in values if math.isfinite(value)]


def aggregate_seed_metrics(
    records: Iterable[PhaseMetrics],
) -> List[Dict[str, object]]:
    """Aggregate phase records over seeds using sample std (ddof=1)."""

    groups: Dict[Tuple[object, ...], List[PhaseMetrics]] = {}
    for record in records:
        key = tuple(getattr(record, column) for column in GROUP_COLUMNS)
        groups.setdefault(key, []).append(record)
    rows: List[Dict[str, object]] = []
    for key in sorted(groups, key=lambda value: tuple(str(item) for item in value)):
        group_records = groups[key]
        row: Dict[str, object] = dict(zip(GROUP_COLUMNS, key))
        row["num_seeds"] = len({record.seed for record in group_records})
        for metric in METRIC_COLUMNS:
            values = _finite_values(group_records, metric)
            mean = statistics.fmean(values) if values else float("nan")
            std = statistics.stdev(values) if len(values) > 1 else 0.0 if values else float("nan")
            row[metric + "_mean"] = mean
            row[metric + "_std"] = std
            row[metric + "_mean_std"] = format_mean_std(mean, std)
        rows.append(row)
    return rows


def format_mean_std(mean: float, std: float, digits: int = 4) -> str:
    if not math.isfinite(mean) or not math.isfinite(std):
        return "nan"
    template = "{:.%df} ± {:.%df}" % (digits, digits)
    return template.format(mean, std)


CONTINUAL_SUMMARY_METRICS = (
    "average_continual_f1",
    "worst_phase_f1",
    "final_forgetting",
    "average_forgetting",
    "average_adaptation_gain",
    "num_phases",
    "average_continual_auprc",
    "worst_phase_auprc",
    "average_ece",
    "average_brier",
    "average_nll",
)


def aggregate_continual_summaries(
    summaries: Iterable[Mapping[str, object]],
) -> List[Dict[str, object]]:
    """Aggregate per-seed continual summaries with sample standard deviation."""

    group_columns = ("method", "strategy", "ablation")
    groups: Dict[Tuple[object, ...], List[Mapping[str, object]]] = {}
    for summary in summaries:
        key = tuple(summary[column] for column in group_columns)
        groups.setdefault(key, []).append(summary)
    rows: List[Dict[str, object]] = []
    for key in sorted(groups, key=lambda value: tuple(str(item) for item in value)):
        group = groups[key]
        row: Dict[str, object] = dict(zip(group_columns, key))
        row["num_seeds"] = len({int(summary["seed"]) for summary in group})
        for metric in CONTINUAL_SUMMARY_METRICS:
            values = [float(summary[metric]) for summary in group]
            values = [value for value in values if math.isfinite(value)]
            mean = statistics.fmean(values) if values else float("nan")
            std = (
                statistics.stdev(values)
                if len(values) > 1
                else 0.0 if values else float("nan")
            )
            row[metric + "_mean"] = mean
            row[metric + "_std"] = std
            row[metric + "_mean_std"] = format_mean_std(mean, std)
        rows.append(row)
    return rows


def save_aggregate_metrics_csv(rows: Iterable[Mapping[str, object]], path: str) -> None:
    materialized = list(rows)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not materialized:
        with output_path.open("w", encoding="utf-8"):
            return
    field_names = list(materialized[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(materialized)


def model_parameter_counts(model: nn.Module) -> Tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return int(trainable), int(total)
