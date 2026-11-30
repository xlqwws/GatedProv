"""Evaluate fusion gates under deterministic asynchronous view corruption.

Encoders come from one checkpoint. When ``--fusion-train-epochs`` is positive,
each fusion ablation is independently retrained on Phase-0 train embeddings
with validation-only early stopping; otherwise this is a post-training
intervention. For each chronological phase, one
view is selected in round-robin order and a fixed fraction of node embeddings
is permuted across nodes. The permutation preserves the marginal embedding
distribution while breaking node-view alignment.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import statistics
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import torch
from torch import Tensor

from continual import binary_classification_metrics, select_validation_threshold
from experiments.common import apply_ablation, build_model, load_config, load_experiment_data, resolve_device, set_seed
from experiments.run_cached_interventions import build_encoder_cache, _enabled_mask, _load_target_from_source


VIEW_NAMES = ("attribute", "structure", "causal")
DEFAULT_VARIANTS = ("full", "no_input_gate", "no_memory_gate", "output_gate_one")


def _corrupt_view(views: Tensor, view_index: int, fraction: float, seed: int) -> Tensor:
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("corruption fraction must be in [0, 1]")
    result = views.clone()
    node_count = int(result.shape[0])
    count = int(round(node_count * fraction))
    if count < 2:
        return result
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    selected = torch.randperm(node_count, generator=generator)[:count]
    permutation = selected[torch.randperm(count, generator=generator)]
    result[selected, view_index] = views[permutation, view_index]
    return result


def _corrupted_indices(node_count: int, fraction: float, seed: int) -> Tensor:
    count = int(round(node_count * fraction))
    if count < 2:
        return torch.empty(0, dtype=torch.long)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randperm(node_count, generator=generator)[:count]


def _write_csv(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _train_fusion_head(
    model,
    cache,
    device: torch.device,
    seed: int,
    epochs: int,
    learning_rate: float,
    corruption_fraction: float,
    corruption_weight: float,
    attention_reliability_weight: float,
    gate_reliability_weight: float,
    patience: int,
) -> float:
    """Train only fusion/classifier with clean + asynchronous corruption loss."""

    model.fusion.to(device)
    model.classifier.to(device)
    parameters = list(model.fusion.parameters()) + list(model.classifier.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1.0e-4)
    train_views = cache.train.views
    train_target = cache.train.node_label.to(device=device, dtype=torch.float32)
    train_mask = cache.train.label_mask.to(device)
    validation_views = cache.validation.views.to(device)
    validation_target = cache.validation.node_label.to(device)
    validation_mask = cache.validation.label_mask.to(device)
    train_view_mask = _enabled_mask(model, cache.train.num_nodes, device)
    validation_view_mask = _enabled_mask(model, cache.validation.num_nodes, device)
    positives = int((train_target[train_mask] == 1).sum().item())
    negatives = int((train_target[train_mask] == 0).sum().item())
    positive_weight = torch.tensor(
        min(100.0, negatives / max(positives, 1)), device=device
    )
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    best_score = float("-inf")
    best_state = None
    stale = 0
    for epoch in range(epochs):
        model.fusion.train()
        model.classifier.train()
        optimizer.zero_grad(set_to_none=True)
        clean_views = train_views.to(device)
        clean_fusion = model.fusion(clean_views, train_view_mask)
        clean_logits = model.classifier(clean_fusion.fused).squeeze(-1)
        view_index = epoch % 3
        corruption_seed = seed * 100000 + epoch
        corrupted_views = _corrupt_view(
            train_views,
            view_index,
            corruption_fraction,
            corruption_seed,
        ).to(device)
        corrupted_fusion = model.fusion(corrupted_views, train_view_mask)
        corrupted_logits = model.classifier(corrupted_fusion.fused).squeeze(-1)
        loss = criterion(clean_logits[train_mask], train_target[train_mask])
        loss = loss + corruption_weight * criterion(
            corrupted_logits[train_mask], train_target[train_mask]
        )
        if (
            attention_reliability_weight > 0.0
            and corrupted_fusion.attention is not None
        ):
            corrupted_nodes = _corrupted_indices(
                cache.train.num_nodes, corruption_fraction, corruption_seed
            ).to(device)
            if corrupted_nodes.numel():
                corrupted_key_mass = corrupted_fusion.attention.index_select(
                    0, corrupted_nodes
                )[..., view_index]
                loss = loss + attention_reliability_weight * corrupted_key_mass.mean()
                if (
                    gate_reliability_weight > 0.0
                    and corrupted_fusion.output_gate is not None
                ):
                    observed_gate = corrupted_fusion.output_gate.index_select(
                        0, corrupted_nodes
                    )
                    desired_gate = torch.ones_like(observed_gate)
                    desired_gate[..., view_index] = 0.0
                    loss = loss + gate_reliability_weight * torch.nn.functional.binary_cross_entropy(
                        observed_gate, desired_gate
                    )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()

        model.fusion.eval()
        model.classifier.eval()
        with torch.no_grad():
            validation_fusion = model.fusion(validation_views, validation_view_mask)
            validation_probability = torch.sigmoid(
                model.classifier(validation_fusion.fused).squeeze(-1)
            )
        clean_metrics = binary_classification_metrics(
            validation_target,
            validation_probability,
            0.5,
            validation_mask,
        )
        validation_scores = [clean_metrics.auprc]
        with torch.no_grad():
            for validation_view_index in range(3):
                corrupted_validation = _corrupt_view(
                    cache.validation.views,
                    validation_view_index,
                    corruption_fraction,
                    seed * 200000 + validation_view_index,
                ).to(device)
                corrupted_probability = torch.sigmoid(
                    model.classifier(
                        model.fusion(
                            corrupted_validation, validation_view_mask
                        ).fused
                    ).squeeze(-1)
                )
                validation_scores.append(
                    binary_classification_metrics(
                        validation_target,
                        corrupted_probability,
                        0.5,
                        validation_mask,
                    ).auprc
                )
        validation_score = statistics.fmean(validation_scores)
        if validation_score > best_score + 1.0e-12:
            best_score = validation_score
            best_state = {
                "fusion": copy.deepcopy(model.fusion.state_dict()),
                "classifier": copy.deepcopy(model.classifier.state_dict()),
            }
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is None:
        raise RuntimeError("fusion-head training did not save a validation model")
    model.fusion.load_state_dict(best_state["fusion"])
    model.classifier.load_state_dict(best_state["classifier"])
    model.fusion.eval()
    model.classifier.eval()
    with torch.no_grad():
        validation_probability = torch.sigmoid(
            model.classifier(
                model.fusion(validation_views, validation_view_mask).fused
            ).squeeze(-1)
        )
    threshold, _ = select_validation_threshold(
        validation_target[validation_mask],
        validation_probability[validation_mask],
        criterion="max_f1",
    )
    return float(threshold)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-phases", type=int, default=4)
    parser.add_argument("--severity", action="append", type=float, default=None)
    parser.add_argument("--variant", action="append", default=None)
    parser.add_argument("--fusion-train-epochs", type=int, default=0)
    parser.add_argument("--fusion-train-lr", type=float, default=0.0002)
    parser.add_argument("--train-corruption-fraction", type=float, default=0.5)
    parser.add_argument("--train-corruption-weight", type=float, default=1.0)
    parser.add_argument("--attention-reliability-weight", type=float, default=0.0)
    parser.add_argument("--gate-reliability-weight", type=float, default=0.0)
    parser.add_argument("--early-stopping-patience", type=int, default=4)
    args = parser.parse_args(argv)
    severities = args.severity or [0.0, 0.25, 0.5, 0.75, 1.0]
    variants = args.variant or list(DEFAULT_VARIANTS)
    if args.max_phases <= 0:
        parser.error("--max-phases must be positive")
    if args.fusion_train_epochs < 0:
        parser.error("--fusion-train-epochs cannot be negative")
    if args.fusion_train_lr <= 0.0:
        parser.error("--fusion-train-lr must be positive")
    if not 0.0 <= args.train_corruption_fraction <= 1.0:
        parser.error("--train-corruption-fraction must be in [0, 1]")
    if args.train_corruption_weight < 0.0:
        parser.error("--train-corruption-weight cannot be negative")
    if args.attention_reliability_weight < 0.0:
        parser.error("--attention-reliability-weight cannot be negative")
    if args.gate_reliability_weight < 0.0:
        parser.error("--gate-reliability-weight cannot be negative")
    if args.early_stopping_patience <= 0:
        parser.error("--early-stopping-patience must be positive")
    if any(not 0.0 <= value <= 1.0 for value in severities):
        parser.error("every --severity must be in [0, 1]")

    config = load_config(args.config)
    config["data"]["input_path"] = args.input
    config["data"]["synthetic"]["enabled"] = False
    unknown = set(variants) - set(config["ablations"])
    if unknown:
        parser.error("unknown variants: %s" % sorted(unknown))
    seed = int(config["project"]["seeds"][0])
    set_seed(seed, bool(config["project"].get("deterministic", True)))
    data = load_experiment_data(config)
    device = resolve_device(config)
    payload = torch.load(args.source_checkpoint, map_location="cpu")
    source_state = payload["model"]
    threshold = float(payload.get("initial_threshold", payload["threshold"]))
    source = build_model(config, data)
    source.load_state_dict(source_state, strict=True)
    cache = build_encoder_cache(source, data, device, args.max_phases)
    source.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rows: List[Dict[str, object]] = []
    for variant_name in variants:
        variant_config = apply_ablation(config, variant_name)
        model = build_model(variant_config, data)
        _load_target_from_source(model, source_state)
        model.eval()
        model.fusion.to(device)
        model.classifier.to(device)
        variant_threshold = threshold
        if args.fusion_train_epochs:
            variant_threshold = _train_fusion_head(
                model,
                cache,
                device,
                seed,
                args.fusion_train_epochs,
                args.fusion_train_lr,
                args.train_corruption_fraction,
                args.train_corruption_weight,
                args.attention_reliability_weight,
                args.gate_reliability_weight,
                args.early_stopping_patience,
            )
        for full, _ in cache.continual:
            view_index = (int(full.phase_id) - 1) % 3
            base_views = full.views
            for severity in severities:
                corrupted = _corrupt_view(
                    base_views,
                    view_index,
                    float(severity),
                    seed * 10000 + int(full.phase_id) * 100 + int(round(severity * 100)),
                ).to(device)
                view_mask = _enabled_mask(model, full.num_nodes, device)
                with torch.no_grad():
                    fusion = model.fusion(corrupted, view_mask)
                    probability = torch.sigmoid(
                        model.classifier(fusion.fused).squeeze(-1)
                    )
                metrics = binary_classification_metrics(
                    full.eval_node_label.to(device),
                    probability,
                    variant_threshold,
                    full.eval_label_mask.to(device),
                )
                rows.append(
                    {
                        "seed": seed,
                        "variant": variant_name,
                        "phase": int(full.phase_id),
                        "corrupted_view": VIEW_NAMES[view_index],
                        "severity": float(severity),
                        "precision": metrics.precision,
                        "recall": metrics.recall,
                        "f1": metrics.f1,
                        "mcc": metrics.mcc,
                        "far": metrics.far,
                        "auprc": metrics.auprc,
                        "ece": metrics.ece,
                        "brier": metrics.brier,
                        "nll": metrics.nll,
                        "threshold": variant_threshold,
                    }
                )
        model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summaries: List[Dict[str, object]] = []
    for variant_name in variants:
        clean = [row for row in rows if row["variant"] == variant_name and row["severity"] == 0.0]
        clean_f1 = statistics.fmean(float(row["f1"]) for row in clean)
        clean_ap = statistics.fmean(float(row["auprc"]) for row in clean)
        for severity in severities:
            selected = [row for row in rows if row["variant"] == variant_name and row["severity"] == float(severity)]
            mean_f1 = statistics.fmean(float(row["f1"]) for row in selected)
            mean_ap = statistics.fmean(float(row["auprc"]) for row in selected)
            summaries.append(
                {
                    "seed": seed,
                    "variant": variant_name,
                    "severity": float(severity),
                    "average_f1": mean_f1,
                    "f1_degradation": clean_f1 - mean_f1,
                    "average_auprc": mean_ap,
                    "auprc_degradation": clean_ap - mean_ap,
                    "average_far": statistics.fmean(float(row["far"]) for row in selected),
                    "average_ece": statistics.fmean(float(row["ece"]) for row in selected),
                }
            )

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(rows, output / "phase_metrics.csv")
    _write_csv(summaries, output / "severity_summary.csv")
    manifest = {
        "protocol": "post_training_asynchronous_view_alignment_corruption",
        "source_checkpoint": str(Path(args.source_checkpoint).resolve()),
        "input": str(Path(args.input).resolve()),
        "max_phases": args.max_phases,
        "severities": severities,
        "variants": variants,
        "view_schedule": "phase 1 attribute, phase 2 structure, phase 3 causal, repeat",
        "corruption": "deterministic node embedding permutation preserving marginal view distribution",
        "gradient_updates": (
            "fusion and classifier retrained independently per ablation"
            if args.fusion_train_epochs
            else "disabled"
        ),
        "threshold": threshold,
        "fusion_train_epochs": args.fusion_train_epochs,
        "fusion_train_lr": args.fusion_train_lr,
        "train_corruption_fraction": args.train_corruption_fraction,
        "train_corruption_weight": args.train_corruption_weight,
        "attention_reliability_weight": args.attention_reliability_weight,
        "gate_reliability_weight": args.gate_reliability_weight,
        "checkpoint_selection": "mean AUPRC on clean plus three corrupted Phase-0 validation views",
        "early_stopping_patience": args.early_stopping_patience,
        "encoder_cache_seconds": cache.encoding_seconds,
        "encoder_cache_gpu_peak_mb": cache.gpu_peak_mb,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
