"""Run fast post-training interventions on one shared chronological encoder cache.

This protocol is intentionally distinct from independently retrained ablations.
It freezes the Phase-0 provenance encoders and all parametric weights, then
replays the guarded prototype residual adapter on cached attribute, structure,
and causal-temporal embeddings.  This matches the final E3 run in which every
gradient update was rejected by the safety guard, while avoiding redundant
encoder forwards for each intervention.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from continual import (
    PrototypeMemory,
    PrototypeMemoryConfig,
    binary_classification_metrics,
)
from data.temporal_split import PhaseData, select_phase_events
from experiments.common import (
    apply_ablation,
    build_model,
    load_config,
    load_experiment_data,
    resolve_device,
    set_seed,
)
from models import GatedProv
from models.causal_tgn import TGNState


@dataclass(frozen=True)
class CachedPhase:
    phase_id: int
    views: Tensor
    node_label: Tensor
    label_mask: Tensor
    eval_node_label: Tensor
    eval_label_mask: Tensor

    @property
    def num_nodes(self) -> int:
        return int(self.views.shape[0])


@dataclass(frozen=True)
class EncoderCache:
    train: CachedPhase
    validation: CachedPhase
    anchor: CachedPhase
    continual: Tuple[Tuple[CachedPhase, Optional[CachedPhase]], ...]
    encoding_seconds: float
    gpu_peak_mb: float


def _clone_state(state: Optional[TGNState]) -> Optional[TGNState]:
    if state is None:
        return None
    return TGNState(memory=state.memory.detach().clone(), last_update=state.last_update.detach().clone())


def _cache_phase(model: GatedProv, phase: PhaseData, state: Optional[TGNState], device: torch.device) -> Tuple[CachedPhase, Optional[TGNState]]:
    phase_device = phase.to(device)
    with torch.no_grad():
        output = model(phase_device, temporal_state=_clone_state(state))
    cached = CachedPhase(
        phase_id=phase.phase_id,
        views=output.view_embeddings.detach().cpu(),
        node_label=phase.node_label.detach().cpu(),
        label_mask=phase.label_mask.detach().cpu(),
        eval_node_label=phase.eval_node_label.detach().cpu(),
        eval_label_mask=phase.eval_label_mask.detach().cpu(),
    )
    return cached, _clone_state(output.temporal_state)


def build_encoder_cache(
    model: GatedProv,
    data,
    device: torch.device,
    max_phases: int,
) -> EncoderCache:
    model.eval().to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    train, train_state = _cache_phase(model, data.phase0_train, None, device)
    validation, validation_state = _cache_phase(
        model, data.phase0_validation, train_state, device
    )
    anchor, online_state = _cache_phase(
        model, data.phase0_anchor, validation_state, device
    )
    continual = []
    for phase in data.iter_continual_phases():
        if len(continual) >= max_phases:
            break
        phase_start = _clone_state(online_state)
        full, online_state = _cache_phase(model, phase, phase_start, device)
        adaptation_phase = select_phase_events(phase, phase.adapt_event_mask)
        adaptation = None
        if adaptation_phase is not None:
            adaptation, _ = _cache_phase(model, adaptation_phase, phase_start, device)
        continual.append((full, adaptation))
    if len(continual) != max_phases:
        raise RuntimeError("requested %d continual phases but found %d" % (max_phases, len(continual)))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    else:
        peak = 0.0
    return EncoderCache(
        train=train,
        validation=validation,
        anchor=anchor,
        continual=tuple(continual),
        encoding_seconds=time.perf_counter() - start,
        gpu_peak_mb=peak,
    )


def _enabled_mask(model: GatedProv, count: int, device: torch.device) -> Tensor:
    enabled = torch.tensor(
        [model.config.use_attribute, model.config.use_structure, model.config.use_causal],
        dtype=torch.bool,
        device=device,
    )
    return enabled.view(1, 3).expand(count, -1)


def _head_logits(model: GatedProv, cached: CachedPhase, device: torch.device) -> Tuple[Tensor, Tensor, Tensor]:
    views = cached.views.to(device=device)
    mask = _enabled_mask(model, cached.num_nodes, device)
    with torch.no_grad():
        fusion = model.fusion(views, mask)
        logits = model.classifier(fusion.fused).squeeze(-1)
    return logits, views, mask


def _probability(
    logits: Tensor,
    views: Tensor,
    view_mask: Tensor,
    memory: Optional[PrototypeMemory],
    weight: float,
) -> Tensor:
    if memory is not None and weight != 0.0:
        logits = logits + float(weight) * memory.class_margin(views, view_mask)
    return torch.sigmoid(logits)


def _split_guard(
    target: Tensor,
    label_mask: Tensor,
    ratio: float,
    minimum: int,
) -> Tuple[Optional[Tensor], Optional[Tensor]]:
    train = label_mask.clone()
    guard = torch.zeros_like(label_mask)
    for class_id in range(2):
        indices = (label_mask & (target == class_id)).nonzero().flatten()
        if int(indices.numel()) < 2 * minimum:
            return None, None
        count = max(minimum, int(math.floor(indices.numel() * ratio)))
        count = min(count, int(indices.numel()) - minimum)
        selected = indices[-count:]
        train[selected] = False
        guard[selected] = True
    return train, guard


def _choose_weight(
    logits: Tensor,
    views: Tensor,
    view_mask: Tensor,
    memory: PrototypeMemory,
    target: Tensor,
    train_mask: Tensor,
    threshold: float,
    grid: Iterable[float],
    previous_weight: float,
) -> float:
    margin = memory.class_margin(views, view_mask)
    candidates = []
    for raw_weight in grid:
        weight = float(raw_weight)
        metrics = binary_classification_metrics(
            target, torch.sigmoid(logits + weight * margin), threshold, train_mask
        )
        candidates.append(
            (
                metrics.f1,
                metrics.mcc,
                metrics.precision,
                -metrics.far,
                -abs(weight - previous_weight),
                -weight,
                weight,
            )
        )
    return max(candidates)[-1]


def _load_target_from_source(target: GatedProv, source_state: Mapping[str, Tensor]) -> None:
    target_state = target.state_dict()
    missing = [key for key in target_state if key not in source_state]
    mismatched = [
        key
        for key in target_state
        if key in source_state and tuple(target_state[key].shape) != tuple(source_state[key].shape)
    ]
    if missing or mismatched:
        raise ValueError("source does not cover intervention target: missing=%s mismatched=%s" % (missing, mismatched))
    target.load_state_dict({key: source_state[key] for key in target_state}, strict=True)


def run_intervention(
    name: str,
    base_config: Mapping[str, object],
    data,
    cache: EncoderCache,
    source_state: Mapping[str, Tensor],
    device: torch.device,
    fixed_threshold: float,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    variant = apply_ablation(base_config, name)
    model = build_model(variant, data)
    _load_target_from_source(model, source_state)
    model.eval()
    model.fusion.to(device)
    model.classifier.to(device)
    if model.view_classifiers is not None:
        model.view_classifiers.to(device)

    prototype_enabled = name != "no_prototype_distillation"
    memory = None
    if prototype_enabled:
        memory_cfg = variant["continual"]["prototype_memory"]
        memory = PrototypeMemory(
            PrototypeMemoryConfig(
                embedding_dim=int(variant["model"]["hidden_dim"]),
                capacity_per_view=int(memory_cfg["capacity_per_view"]),
                num_classes=int(memory_cfg["num_classes"]),
                class_balanced=bool(memory_cfg["class_balanced"]),
                contrastive_margin=float(memory_cfg.get("contrastive_margin", 0.0)),
            )
        ).to(device)

    train_logits, train_views, train_view_mask = _head_logits(model, cache.train, device)
    if memory is not None:
        memory.update(
            train_views,
            cache.train.node_label.to(device),
            cache.train.label_mask.to(device),
            phase_id=0,
            source="phase0_train",
            view_mask=train_view_mask,
        )
    threshold = float(fixed_threshold)
    anchor_logits, anchor_views, anchor_view_mask = _head_logits(model, cache.anchor, device)
    anchor_target = cache.anchor.node_label.to(device)
    anchor_label_mask = cache.anchor.label_mask.to(device)
    initial_anchor = binary_classification_metrics(
        anchor_target,
        _probability(anchor_logits, anchor_views, anchor_view_mask, memory, 0.0),
        threshold,
        anchor_label_mask,
    )

    training = variant["training"]
    grid = tuple(float(value) for value in training["prototype_adapter_weight_grid"])
    guard_ratio = float(training["adaptation_guard_ratio"])
    guard_minimum = int(training["adaptation_guard_min_per_class"])
    min_gain = float(training["adaptation_guard_min_f1_gain"])
    max_far = float(training["adaptation_guard_max_far_increase"])
    allow_saturated = bool(training["prototype_adapter_allow_saturated_guard"])
    weight = 0.0
    rows: List[Dict[str, object]] = []
    start = time.perf_counter()

    for full, adaptation in cache.continual:
        logits, views, view_mask = _head_logits(model, full, device)
        eval_target = full.eval_node_label.to(device)
        eval_mask = full.eval_label_mask.to(device)
        pre_probability = _probability(logits, views, view_mask, memory, weight)
        pre = binary_classification_metrics(
            eval_target, pre_probability, threshold, eval_mask
        )
        accepted = 0.0
        candidate_weight = weight
        if memory is not None and adaptation is not None:
            adapt_logits, adapt_views, adapt_view_mask = _head_logits(
                model, adaptation, device
            )
            adapt_target = adaptation.node_label.to(device)
            adapt_labels = adaptation.label_mask.to(device)
            train_mask, guard_mask = _split_guard(
                adapt_target, adapt_labels, guard_ratio, guard_minimum
            )
            if train_mask is not None and guard_mask is not None:
                guard_before = binary_classification_metrics(
                    adapt_target,
                    _probability(
                        adapt_logits, adapt_views, adapt_view_mask, memory, weight
                    ),
                    threshold,
                    guard_mask,
                )
                anchor_before = binary_classification_metrics(
                    anchor_target,
                    _probability(
                        anchor_logits, anchor_views, anchor_view_mask, memory, weight
                    ),
                    threshold,
                    anchor_label_mask,
                )
                memory_snapshot = copy.deepcopy(memory.state_dict())
                previous_weight = weight
                memory.update(
                    adapt_views,
                    adapt_target,
                    train_mask,
                    phase_id=full.phase_id,
                    source="adaptation",
                    view_mask=adapt_view_mask,
                )
                candidate_weight = _choose_weight(
                    adapt_logits,
                    adapt_views,
                    adapt_view_mask,
                    memory,
                    adapt_target,
                    train_mask,
                    threshold,
                    grid,
                    previous_weight,
                )
                weight = candidate_weight
                guard_after = binary_classification_metrics(
                    adapt_target,
                    _probability(
                        adapt_logits, adapt_views, adapt_view_mask, memory, weight
                    ),
                    threshold,
                    guard_mask,
                )
                anchor_after = binary_classification_metrics(
                    anchor_target,
                    _probability(
                        anchor_logits, anchor_views, anchor_view_mask, memory, weight
                    ),
                    threshold,
                    anchor_label_mask,
                )
                improved = guard_after.f1 + 1.0e-12 >= guard_before.f1 + max(min_gain, 1.0e-12)
                saturated = (
                    allow_saturated
                    and guard_before.f1 >= 1.0 - 1.0e-12
                    and guard_after.f1 >= 1.0 - 1.0e-12
                )
                accepted_bool = (
                    (improved or saturated)
                    and guard_after.far <= guard_before.far + max_far + 1.0e-12
                    and anchor_after.f1 + 1.0e-12 >= anchor_before.f1
                    and anchor_after.f1 + 1.0e-12 >= initial_anchor.f1
                )
                accepted = float(accepted_bool)
                if not accepted_bool:
                    memory.load_state_dict(memory_snapshot)
                    weight = previous_weight

        post_probability = _probability(logits, views, view_mask, memory, weight)
        post = binary_classification_metrics(
            eval_target, post_probability, threshold, eval_mask
        )
        anchor = binary_classification_metrics(
            anchor_target,
            _probability(anchor_logits, anchor_views, anchor_view_mask, memory, weight),
            threshold,
            anchor_label_mask,
        )
        for stage, metrics in (("pre_update", pre), ("post_update", post)):
            rows.append(
                {
                    "seed": int(variant["project"]["seeds"][0]),
                    "method": "gatedprov_cached_intervention",
                    "strategy": "guarded_prototype_adapter" if prototype_enabled else "frozen_no_prototype",
                    "ablation": name,
                    "phase": full.phase_id,
                    "split": "evaluation",
                    "pre_or_post": stage,
                    "precision": metrics.precision,
                    "recall": metrics.recall,
                    "f1": metrics.f1,
                    "mcc": metrics.mcc,
                    "far": metrics.far,
                    "auprc": metrics.auprc,
                    "ece": metrics.ece,
                    "brier": metrics.brier,
                    "nll": metrics.nll,
                    "adaptation_gain": post.f1 - pre.f1 if stage == "post_update" else float("nan"),
                    "forgetting": initial_anchor.f1 - anchor.f1 if stage == "post_update" else float("nan"),
                    "prototype_adapter_weight_candidate": candidate_weight if stage == "post_update" else float("nan"),
                    "prototype_adapter_weight_after": weight if stage == "post_update" else float("nan"),
                    "prototype_adapter_update_accepted": accepted if stage == "post_update" else float("nan"),
                }
            )

    post_rows = [row for row in rows if row["pre_or_post"] == "post_update"]
    summary = {
        "seed": int(variant["project"]["seeds"][0]),
        "method": "gatedprov_cached_intervention",
        "strategy": "guarded_prototype_adapter" if prototype_enabled else "frozen_no_prototype",
        "ablation": name,
        "average_continual_f1": statistics.fmean(float(row["f1"]) for row in post_rows),
        "worst_phase_f1": min(float(row["f1"]) for row in post_rows),
        "average_continual_auprc": statistics.fmean(float(row["auprc"]) for row in post_rows),
        "worst_phase_auprc": min(float(row["auprc"]) for row in post_rows),
        "average_ece": statistics.fmean(float(row["ece"]) for row in post_rows),
        "average_brier": statistics.fmean(float(row["brier"]) for row in post_rows),
        "average_nll": statistics.fmean(float(row["nll"]) for row in post_rows),
        "final_forgetting": float(post_rows[-1]["forgetting"]),
        "average_adaptation_gain": statistics.fmean(float(row["adaptation_gain"]) for row in post_rows),
        "num_phases": len(post_rows),
        "intervention_seconds": time.perf_counter() - start,
        "encoder_cache_seconds_shared": cache.encoding_seconds,
        "encoder_cache_gpu_peak_mb": cache.gpu_peak_mb,
        "protocol": "post_training_component_intervention_frozen_encoders",
    }
    return rows, summary


def _write_csv(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-phases", type=int, default=4)
    parser.add_argument("--ablation", action="append", default=None)
    args = parser.parse_args(argv)
    if args.max_phases <= 0:
        parser.error("--max-phases must be positive")
    config = load_config(args.config)
    config["data"]["input_path"] = args.input
    config["data"]["synthetic"]["enabled"] = False
    seed = int(config["project"]["seeds"][0])
    set_seed(seed, bool(config["project"].get("deterministic", True)))
    data = load_experiment_data(config)
    device = resolve_device(config)
    source = build_model(config, data)
    payload = torch.load(args.source_checkpoint, map_location="cpu")
    source_state = payload["model"]
    source.load_state_dict(source_state, strict=True)
    source_threshold = float(
        payload.get("initial_threshold", payload.get("threshold"))
    )
    cache = build_encoder_cache(source, data, device, args.max_phases)
    source.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    selected = args.ablation or list(config["ablations"])
    unknown = set(selected) - set(config["ablations"])
    if unknown:
        parser.error("unknown ablations: %s" % sorted(unknown))
    all_rows: List[Dict[str, object]] = []
    summaries: List[Dict[str, object]] = []
    for name in selected:
        rows, summary = run_intervention(
            name, config, data, cache, source_state, device, source_threshold
        )
        all_rows.extend(rows)
        summaries.append(summary)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(all_rows, output / "phase_metrics.csv")
    _write_csv(summaries, output / "continual_summary.csv")
    manifest = {
        "protocol": "post_training_component_intervention_frozen_encoders",
        "source_checkpoint": str(Path(args.source_checkpoint).resolve()),
        "max_phases": args.max_phases,
        "ablations": selected,
        "encoder_cache_seconds": cache.encoding_seconds,
        "encoder_cache_gpu_peak_mb": cache.gpu_peak_mb,
        "gradient_updates": "disabled_by_protocol",
        "raw_event_replay": False,
        "threshold_policy": "fixed_source_phase0_validation_threshold",
        "fixed_threshold": source_threshold,
    }
    with (output / "manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
