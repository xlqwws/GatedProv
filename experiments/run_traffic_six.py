"""Train static TrafficGatedProv on paper9's six fixed graph splits.

This runner intentionally excludes continual adaptation and concept drift.  It
uses the last 20% of the fixed training windows for validation, chooses the
decision threshold only on that validation segment, and evaluates the fixed
test directory once with the selected checkpoint and threshold.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import yaml
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from continual.metrics import binary_classification_metrics, model_parameter_counts
from data.traffic_graph_adapter import (
    TRAFFIC_DATASETS,
    TrafficDatasetSplit,
    TrafficWindow,
    class_balance,
    load_paper9_split,
)
from models.advanced_structural_encoder import DRRGMAEConfig
from models.dual_timescale_tgn import DHTTGNConfig, DHTTGNState
from models.dynamic_consistency import DynamicConsistencyConfig
from models.gated_fusion import GatedFusionConfig
from models.traffic_gatedprov import (
    FlowAttributeConfig,
    TrafficGatedProv,
    TrafficGatedProvConfig,
    TrafficGatedProvLoss,
    TrafficLossConfig,
    sample_boolean_mask,
)


VARIANTS = (
    "full",
    "standard_mha",
    "average",
    "legacy_like",
    "no_relation_router",
    "no_multiscale_router",
    "single_memory_tgn",
    "dynamic_consistency",
    "dynamic_fusion",
    "dynamic_joint",
    "raw_dynamic_joint",
    # Equal-budget, one-factor interventions around ``paper9_full``.
    "no_dynamic_consistency",
    "no_dynamic_controller",
    "no_gated_fusion",
    "no_adaptive_feedforward",
    "no_input_gate",
    "no_memory_gate",
    "no_output_gate",
    # Fusion controls with the same encoders/controller/raw expert as full.
    "paper9_average",
    "paper9_static_stgan",
    "paper9_post_softmax",
    "paper9_no_multiscale_router",
    "paper9_single_memory_tgn",
    "paper9_w_o_attribute",
    "paper9_w_o_structure",
    "paper9_w_o_causal",
    # Equal-budget cumulative ladder without introducing Standard MHA.
    "aligned_axiom",
    "aligned_topo_tempo_axiom",
    "aligned_consistency",
    "aligned_dynamic_fusion",
    "w_o_attribute",
    "w_o_structure",
    "w_o_causal",
    # Component ladder aligned with design paper9's Topo/Tempo/Axiom study.
    # The mapping is explicit rather than pretending the two architectures
    # use identical modality names: Topo->structure, Tempo->causal-temporal,
    # Axiom->attribute-semantic.
    "paper9_topo",
    "paper9_tempo",
    "paper9_axiom",
    "paper9_consistency_fusion",
    "paper9_topo_tempo",
    "paper9_topo_tempo_axiom",
    "paper9_topo_tempo_axiom_consistency",
    "paper9_full",
)


_EVIDENCE_STATISTICS_CACHE: Dict[Tuple[str, int, float, str], Tuple[Tensor, Tensor]] = {}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _variant_flags(variant: str) -> Dict[str, object]:
    if variant not in VARIANTS:
        raise ValueError("unsupported variant: %s" % variant)
    flags: Dict[str, object] = {
        "fusion_type": "gatedprov",
        "use_attribute": True,
        "use_structure": True,
        "use_causal": True,
        "structural_layers": None,
        "bidirectional": True,
        "relation_router": True,
        "multiscale_router": True,
        "use_slow_memory": True,
        "use_hazard_decay": True,
        "use_surprise_gate": True,
        "dynamic_controller": False,
        "dynamic_consistency_loss": False,
        "raw_expert": False,
        "adaptive_feedforward": True,
        "use_input_gate": True,
        "use_memory_gate": True,
        "use_output_gate": True,
    }
    if variant == "standard_mha":
        flags["fusion_type"] = "standard_mha"
    elif variant == "average":
        flags["fusion_type"] = "average"
    elif variant == "legacy_like":
        flags.update(
            structural_layers=2,
            bidirectional=False,
            relation_router=False,
            multiscale_router=False,
            use_slow_memory=False,
            use_hazard_decay=False,
            use_surprise_gate=False,
        )
    elif variant == "no_relation_router":
        flags["relation_router"] = False
    elif variant == "no_multiscale_router":
        flags["multiscale_router"] = False
    elif variant == "single_memory_tgn":
        flags.update(
            use_slow_memory=False,
            use_hazard_decay=False,
            use_surprise_gate=False,
        )
    elif variant == "dynamic_consistency":
        flags.update(
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
        )
    elif variant == "dynamic_fusion":
        flags.update(
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            dynamic_controller=True,
        )
    elif variant == "dynamic_joint":
        flags.update(
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
        )
    elif variant == "raw_dynamic_joint":
        flags.update(
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
        )
    elif variant == "no_dynamic_consistency":
        flags.update(
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=False,
            raw_expert=True,
        )
    elif variant == "no_dynamic_controller":
        flags.update(
            fusion_type="gatedprov",
            relation_router=False,
            dynamic_controller=False,
            dynamic_consistency_loss=False,
            raw_expert=True,
        )
    elif variant == "no_gated_fusion":
        flags.update(
            fusion_type="post_softmax_scalar_gate",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
        )
    elif variant == "no_adaptive_feedforward":
        flags.update(
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
            adaptive_feedforward=False,
        )
    elif variant == "no_input_gate":
        flags.update(
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
            use_input_gate=False,
        )
    elif variant == "no_memory_gate":
        flags.update(
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
            use_memory_gate=False,
        )
    elif variant == "no_output_gate":
        flags.update(
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
            use_output_gate=False,
        )
    elif variant == "paper9_average":
        flags.update(
            fusion_type="average",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
        )
    elif variant == "paper9_static_stgan":
        flags.update(
            fusion_type="static_stgan",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
        )
    elif variant == "paper9_post_softmax":
        flags.update(
            fusion_type="post_softmax_scalar_gate",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
        )
    elif variant == "paper9_no_multiscale_router":
        flags.update(
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            multiscale_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
        )
    elif variant == "paper9_single_memory_tgn":
        flags.update(
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            use_slow_memory=False,
            use_hazard_decay=False,
            use_surprise_gate=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
        )
    elif variant == "paper9_w_o_attribute":
        flags.update(
            use_attribute=False,
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            # The empirical-Bayes/raw feature expert is an attribute submodule;
            # retaining it would not constitute an attribute-view ablation.
            raw_expert=False,
        )
    elif variant == "paper9_w_o_structure":
        flags.update(
            use_structure=False,
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
        )
    elif variant == "paper9_w_o_causal":
        flags.update(
            use_causal=False,
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
        )
    elif variant == "aligned_axiom":
        flags.update(
            use_attribute=True,
            use_structure=False,
            use_causal=False,
            fusion_type="average",
            relation_router=False,
            dynamic_controller=False,
            dynamic_consistency_loss=False,
            raw_expert=True,
        )
    elif variant == "aligned_topo_tempo_axiom":
        flags.update(
            fusion_type="average",
            relation_router=False,
            dynamic_controller=False,
            dynamic_consistency_loss=False,
            raw_expert=True,
        )
    elif variant == "aligned_consistency":
        flags.update(
            fusion_type="average",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
        )
    elif variant == "aligned_dynamic_fusion":
        flags.update(
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
            adaptive_feedforward=False,
        )
    elif variant == "w_o_attribute":
        flags["use_attribute"] = False
    elif variant == "w_o_structure":
        flags["use_structure"] = False
    elif variant == "w_o_causal":
        flags["use_causal"] = False
    elif variant == "paper9_topo":
        flags.update(
            use_attribute=False,
            use_structure=True,
            use_causal=False,
            relation_router=False,
            multiscale_router=False,
            structural_layers=2,
        )
    elif variant == "paper9_tempo":
        flags.update(
            use_attribute=False,
            use_structure=False,
            use_causal=True,
            use_slow_memory=False,
            use_hazard_decay=False,
            use_surprise_gate=False,
        )
    elif variant == "paper9_axiom":
        flags.update(
            use_attribute=True,
            use_structure=False,
            use_causal=False,
        )
    elif variant == "paper9_consistency_fusion":
        flags.update(
            use_attribute=False,
            use_structure=True,
            use_causal=True,
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
        )
    elif variant == "paper9_topo_tempo":
        flags.update(
            use_attribute=False,
            use_structure=True,
            use_causal=True,
            fusion_type="average",
            relation_router=False,
            multiscale_router=False,
            structural_layers=2,
            use_slow_memory=False,
            use_hazard_decay=False,
            use_surprise_gate=False,
        )
    elif variant == "paper9_topo_tempo_axiom":
        flags.update(
            fusion_type="average",
            relation_router=False,
            dynamic_controller=False,
            dynamic_consistency_loss=False,
        )
    elif variant == "paper9_topo_tempo_axiom_consistency":
        flags.update(
            fusion_type="standard_mha",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
        )
    elif variant == "paper9_full":
        flags.update(
            fusion_type="dynamic_gatedprov",
            relation_router=False,
            dynamic_controller=True,
            dynamic_consistency_loss=True,
            raw_expert=True,
        )
    return flags


def fit_empirical_bayes_statistics(
    windows: Sequence[TrafficWindow], bins: int, smoothing: float,
    target_mode: str = "binary_edge",
) -> Tuple[Tensor, Tensor]:
    """Estimate quantile boundaries and label evidence from fit windows only."""

    if bins < 2 or smoothing <= 0.0:
        raise ValueError("invalid empirical-Bayes expert settings")
    if not windows:
        raise ValueError("cannot fit empirical-Bayes statistics without fit windows")
    if target_mode not in {"binary_edge", "flow_counts"}:
        raise ValueError("unsupported empirical-Bayes evidence target mode")
    cache_key = (windows[0].dataset, bins, float(smoothing), target_mode)
    cached = _EVIDENCE_STATISTICS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    features = torch.cat([window.flow_features.float().cpu() for window in windows], dim=0)
    target = torch.cat([window.target.float().cpu() for window in windows], dim=0) > 0.5
    if int(features.shape[0]) != int(target.numel()):
        raise ValueError("fit feature/target length mismatch")
    quantiles = torch.linspace(0.0, 1.0, bins + 1)[1:-1]
    boundaries = torch.quantile(features, quantiles, dim=0).transpose(0, 1).contiguous()
    indices = (features.unsqueeze(-1) > boundaries.unsqueeze(0)).sum(dim=-1)
    if target_mode == "flow_counts":
        positive_weight = torch.cat(
            [window.attack_count.float().cpu() for window in windows], dim=0
        )
        negative_weight = torch.cat(
            [window.normal_count.float().cpu() for window in windows], dim=0
        )
    else:
        positive_weight = target.float()
        negative_weight = (~target).float()
    positive_total = float(positive_weight.sum().item())
    negative_total = float(negative_weight.sum().item())
    evidence = torch.empty((features.shape[1], bins), dtype=torch.float32)
    for feature_index in range(int(features.shape[1])):
        bucket = indices[:, feature_index]
        positive_count = torch.bincount(
            bucket, weights=positive_weight, minlength=bins
        ).float()
        negative_count = torch.bincount(
            bucket, weights=negative_weight, minlength=bins
        ).float()
        positive_probability = (positive_count + smoothing) / (
            positive_total + smoothing * bins
        )
        negative_probability = (negative_count + smoothing) / (
            negative_total + smoothing * bins
        )
        evidence[feature_index] = torch.log(positive_probability) - torch.log(
            negative_probability
        )
    result = (boundaries, evidence.contiguous())
    _EVIDENCE_STATISTICS_CACHE[cache_key] = result
    return result


def build_model(
    split: TrafficDatasetSplit,
    config: Mapping[str, object],
    variant: str,
) -> TrafficGatedProv:
    model_config = config["model"]
    flags = _variant_flags(variant)
    dimension = int(model_config["dimension"])
    raw_expert_type = str(model_config.get("raw_expert_type", "soft_bin"))
    raw_boundaries: Optional[Tensor] = None
    raw_evidence: Optional[Tensor] = None
    if bool(flags["raw_expert"]) and raw_expert_type == "empirical_bayes":
        raw_boundaries, raw_evidence = fit_empirical_bayes_statistics(
            split.fit,
            bins=int(model_config.get("raw_expert_bins", 24)),
            smoothing=float(model_config.get("raw_expert_smoothing", 1.0)),
            target_mode=str(
                model_config.get("raw_expert_evidence_target", "binary_edge")
            ),
        )
    structural_layers = flags["structural_layers"]
    if structural_layers is None:
        structural_layers = int(model_config["structural_layers"])
    attribute = FlowAttributeConfig(
        feature_dim=split.feature_dim,
        output_dim=dimension,
        token_dim=int(model_config["attribute_token_dim"]),
        hidden_dim=int(model_config["attribute_hidden_dim"]),
        dropout=float(model_config["dropout"]),
    )
    structural = DRRGMAEConfig(
        num_node_types=2,
        num_event_types=split.num_edge_types,
        hidden_dim=dimension,
        output_dim=dimension,
        node_type_embedding_dim=int(model_config["structural_node_embedding_dim"]),
        edge_type_embedding_dim=int(model_config["structural_edge_embedding_dim"]),
        heads=int(model_config["heads"]),
        layers=int(structural_layers),
        dropout=float(model_config["dropout"]),
        bidirectional=bool(flags["bidirectional"]),
        relation_router=bool(flags["relation_router"]),
        multiscale_router=bool(flags["multiscale_router"]),
    )
    causal = DHTTGNConfig(
        num_node_types=2,
        num_event_types=split.num_edge_types,
        edge_feature_dim=split.feature_dim,
        memory_dim=int(model_config["temporal_memory_dim"]),
        message_dim=int(model_config["temporal_message_dim"]),
        time_dim=int(model_config["temporal_time_dim"]),
        event_type_embedding_dim=int(model_config["temporal_event_embedding_dim"]),
        feature_embedding_dim=int(model_config["temporal_feature_embedding_dim"]),
        output_dim=dimension,
        block_size=int(model_config["temporal_block_size"]),
        bptt_blocks=int(model_config["temporal_bptt_blocks"]),
        dropout=float(model_config["dropout"]),
        use_slow_memory=bool(flags["use_slow_memory"]),
        use_hazard_decay=bool(flags["use_hazard_decay"]),
        use_surprise_gate=bool(flags["use_surprise_gate"]),
    )
    fusion = GatedFusionConfig(
        dimension=dimension,
        num_views=3,
        num_heads=int(model_config["heads"]),
        dropout=float(model_config["dropout"]),
        fusion_type=str(flags.get("fusion_type", model_config["fusion_type"])),
        use_input_gate=bool(flags["use_input_gate"]),
        use_memory_gate=bool(flags["use_memory_gate"]),
        use_output_gate=bool(flags["use_output_gate"]),
        adaptive_feedforward=bool(flags["adaptive_feedforward"]),
        readout_type=str(model_config["readout_type"]),
        reliability_score_strength=float(
            model_config.get("dynamic_reliability_score_strength", 0.75)
        ),
        reliability_readout_strength=float(
            model_config.get("dynamic_reliability_readout_strength", 0.75)
        ),
        dynamic_average_anchor=bool(
            model_config.get("dynamic_average_anchor", False)
        ),
    )
    dynamic_consistency = (
        DynamicConsistencyConfig(
            dimension=dimension,
            num_views=3,
            hidden_dim=int(model_config.get("dynamic_consistency_hidden_dim", 64)),
            agreement_temperature=float(
                model_config.get("dynamic_consistency_temperature", 0.25)
            ),
            minimum_reliability=float(
                model_config.get("dynamic_minimum_reliability", 0.10)
            ),
        )
        if bool(flags["dynamic_controller"]) else None
    )
    return TrafficGatedProv(
        TrafficGatedProvConfig(
            attribute=attribute,
            structural=structural,
            causal=causal,
            fusion=fusion,
            classifier_hidden_dim=int(model_config["classifier_hidden_dim"]),
            classifier_dropout=float(model_config["dropout"]),
            use_attribute=bool(flags["use_attribute"]),
            use_structure=bool(flags["use_structure"]),
            use_causal=bool(flags["use_causal"]),
            view_auxiliary_heads=True,
            dynamic_consistency=dynamic_consistency,
            dynamic_decision_mixture=bool(
                model_config.get("dynamic_decision_mixture", False)
            ) and str(flags.get("fusion_type")) == "dynamic_gatedprov",
            raw_expert_hidden_dim=(
                int(model_config.get("raw_expert_hidden_dim", 256))
                if bool(flags["raw_expert"]) else 0
            ),
            raw_expert_bins=int(model_config.get("raw_expert_bins", 9)),
            raw_expert_num_classes=(
                int(split.fit[0].class_counts.shape[1])
                if bool(flags["raw_expert"])
                and split.fit[0].class_counts is not None
                else 0
            ),
            raw_multiclass_decision=bool(
                model_config.get("raw_multiclass_decision", False)
            ),
            raw_expert_additive_interactions=bool(
                model_config.get("raw_expert_additive_interactions", False)
            ),
            raw_expert_type=raw_expert_type,
            raw_expert_boundaries=raw_boundaries,
            raw_expert_evidence=raw_evidence,
            raw_expert_token_dim=int(model_config.get("raw_expert_token_dim", 8)),
            raw_expert_inject_attribute=bool(
                model_config.get("raw_expert_inject_attribute", False)
            ),
            raw_expert_logit_residual=bool(
                model_config.get("raw_expert_logit_residual", True)
            ),
        )
    )


def _positive_weight(
    windows: Sequence[TrafficWindow], loss_config: Mapping[str, object]
) -> float:
    negatives, positives = class_balance(windows)
    if positives == 0:
        return 1.0
    value = negatives / positives
    return max(
        float(loss_config["positive_weight_min"]),
        min(float(loss_config["positive_weight_max"]), value),
    )


def build_loss(
    split: TrafficDatasetSplit,
    config: Mapping[str, object],
    variant: str = "no_relation_router",
) -> TrafficGatedProvLoss:
    values = config["loss"]
    flags = _variant_flags(variant)
    return TrafficGatedProvLoss(
        TrafficLossConfig(
            lambda_struct_node=float(values["lambda_struct_node"]),
            lambda_struct_edge=float(values["lambda_struct_edge"]),
            lambda_temporal=float(values["lambda_temporal"]),
            lambda_attribute=float(values["lambda_attribute"]),
            lambda_view_detection=float(values["lambda_view_detection"]),
            lambda_ranking=float(values["lambda_ranking"]),
            lambda_dynamic_consistency=(
                float(values.get("lambda_dynamic_consistency", 0.0))
                if bool(flags["dynamic_consistency_loss"]) else 0.0
            ),
            lambda_reliability=(
                float(values.get("lambda_reliability", 0.0))
                if bool(flags["dynamic_controller"]) else 0.0
            ),
            lambda_raw_expert=(
                float(values.get("lambda_raw_expert", 0.0))
                if bool(flags["raw_expert"]) else 0.0
            ),
            loss_mode=(
                str(values.get("raw_loss_mode", "balanced_focal"))
                if bool(flags["raw_expert"])
                else str(values.get("loss_mode", "focal"))
            ),
            balanced_focal_gamma=float(values.get("balanced_focal_gamma", 1.25)),
            balanced_focal_mix=float(values.get("balanced_focal_mix", 0.80)),
            lambda_raw_multiclass=(
                float(values.get("lambda_raw_multiclass", 0.0))
                if bool(flags["raw_expert"]) else 0.0
            ),
            focal_gamma=float(values["focal_gamma"]),
            positive_weight=_positive_weight(split.fit, values),
        )
    )


def _snapshot(model: torch.nn.Module) -> Dict[str, Tensor]:
    return {
        key: value.detach().to(device="cpu").clone()
        for key, value in model.state_dict().items()
    }


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def pretrain_raw_expert(
    model: TrafficGatedProv,
    loss_module: TrafficGatedProvLoss,
    windows: Sequence[TrafficWindow],
    device: torch.device,
    training_config: Mapping[str, object],
) -> List[Dict[str, object]]:
    """Chronological mini-batch pretraining for the optional raw expert."""

    epochs = int(training_config.get("raw_pretrain_epochs", 0))
    if model.raw_expert is None or epochs <= 0:
        return []
    batch_size = int(training_config.get("raw_pretrain_batch_size", 4096))
    if batch_size <= 0:
        raise ValueError("raw_pretrain_batch_size must be positive")
    raw_parameters = list(model.raw_expert.parameters())
    if model.raw_multiclass_head is not None:
        raw_parameters.extend(model.raw_multiclass_head.parameters())
    if model.raw_multiclass_weight_logit is not None:
        raw_parameters.append(model.raw_multiclass_weight_logit)
    optimizer = torch.optim.AdamW(
        raw_parameters,
        lr=float(training_config.get("raw_pretrain_learning_rate", 5.0e-4)),
        weight_decay=float(training_config["weight_decay"]),
    )
    history: List[Dict[str, object]] = []
    model.raw_expert.train()
    for epoch in range(1, epochs + 1):
        loss_sum = 0.0
        observed = 0
        # Preserve window and edge order; there is deliberately no global shuffle.
        for cpu_window in windows:
            features = cpu_window.flow_features.to(device)
            normal = cpu_window.normal_count.to(device)
            attack = cpu_window.attack_count.to(device)
            for start in range(0, cpu_window.num_edges, batch_size):
                end = min(start + batch_size, cpu_window.num_edges)
                count = normal[start:end] + attack[start:end]
                target = attack[start:end] / count.clamp_min(1.0)
                optimizer.zero_grad(set_to_none=True)
                embedding = model.raw_expert.encode(features[start:end])
                logits = model.raw_expert.binary_logits(
                    features[start:end], embedding
                )
                if (
                    model.raw_multiclass_head is not None
                    and cpu_window.class_counts is not None
                ):
                    class_count = cpu_window.class_counts[start:end].to(device)
                    distribution = class_count / class_count.sum(
                        dim=1, keepdim=True
                    ).clamp_min(1.0)
                    multiclass_logits = model.raw_multiclass_head(embedding)
                    element = -(
                        distribution
                        * torch.log_softmax(
                            multiclass_logits, dim=-1
                        )
                    ).sum(dim=-1)
                    auxiliary = (element * count).sum() / count.sum().clamp_min(1.0)
                    if model.raw_multiclass_weight_logit is not None:
                        attack_energy = torch.logsumexp(
                            multiclass_logits[:, 1:], dim=-1
                        ) - multiclass_logits[:, 0]
                        logits = logits + torch.sigmoid(
                            model.raw_multiclass_weight_logit
                        ) * attack_energy
                loss = loss_module._detection(logits, target, count)
                if (
                    model.raw_multiclass_head is not None
                    and cpu_window.class_counts is not None
                ):
                    loss = loss + loss_module.config.lambda_raw_multiclass * auxiliary
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    raw_parameters,
                    float(training_config["gradient_clip"]),
                )
                optimizer.step()
                size = end - start
                loss_sum += float(loss.detach().item()) * size
                observed += size
        mean_loss = loss_sum / max(1, observed)
        history.append({"epoch": epoch, "loss": mean_loss})
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                "[raw-pretrain] epoch %d loss=%.6f" % (epoch, mean_loss),
                flush=True,
            )
    return history


def train_epoch(
    model: TrafficGatedProv,
    loss_module: TrafficGatedProvLoss,
    windows: Sequence[TrafficWindow],
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    training_config: Mapping[str, object],
) -> Dict[str, float]:
    model.train()
    state: Optional[DHTTGNState] = None
    totals: Dict[str, float] = {
        "total": 0.0,
        "detection": 0.0,
        "structural_node": 0.0,
        "structural_edge": 0.0,
        "temporal": 0.0,
        "attribute": 0.0,
        "view_detection": 0.0,
        "ranking": 0.0,
        "dynamic_consistency": 0.0,
        "reliability": 0.0,
        "raw_expert": 0.0,
        "raw_multiclass": 0.0,
    }
    observed = 0
    use_amp = bool(training_config["amp"]) and device.type == "cuda"
    for cpu_window in windows:
        window = cpu_window.to(device)
        feature_mask = sample_boolean_mask(
            window.flow_features.shape,
            float(training_config["feature_mask_ratio"]),
            device,
        )
        node_mask = sample_boolean_mask(
            window.node_type.shape,
            float(training_config["node_mask_ratio"]),
            device,
        )
        edge_mask = sample_boolean_mask(
            window.edge_type.shape,
            float(training_config["edge_mask_ratio"]),
            device,
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            output = model(
                window,
                temporal_state=state,
                masked_feature_mask=feature_mask,
                masked_node_mask=node_mask,
                masked_edge_mask=edge_mask,
            )
            losses = loss_module(output, window)
        scaler.scale(losses.total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(training_config["gradient_clip"])
        )
        scaler.step(optimizer)
        scaler.update()
        state = (
            None
            if output.temporal_state is None
            else output.temporal_state.detached()
        )
        edge_count = window.num_edges
        observed += edge_count
        for key in totals:
            totals[key] += float(getattr(losses, key).detach().item()) * edge_count
    if not observed:
        raise ValueError("training split contains no events")
    return {key: value / observed for key, value in totals.items()}


@torch.no_grad()
def evaluate(
    model: TrafficGatedProv,
    windows: Sequence[TrafficWindow],
    device: torch.device,
) -> Tuple[
    Tensor, Tensor, Tensor, Tensor,
    List[Tuple[str, int, int]], Dict[str, float],
]:
    model.eval()
    state: Optional[DHTTGNState] = None
    scores: List[Tensor] = []
    targets: List[Tensor] = []
    normal_counts: List[Tensor] = []
    attack_counts: List[Tensor] = []
    ranges: List[Tuple[str, int, int]] = []
    gate_sums: Dict[str, float] = {
        "input_gate": 0.0,
        "memory_gate": 0.0,
        "output_gate": 0.0,
        "attention_entropy": 0.0,
        "attention_attribute": 0.0,
        "attention_structure": 0.0,
        "attention_causal": 0.0,
        "reliability_attribute": 0.0,
        "reliability_structure": 0.0,
        "reliability_causal": 0.0,
        "contribution_attribute": 0.0,
        "contribution_structure": 0.0,
        "contribution_causal": 0.0,
        "view_disagreement": 0.0,
        "decision_base_weight": 0.0,
        "raw_expert_weight": 0.0,
    }
    gate_weight = 0
    offset = 0
    _synchronize(device)
    start_time = time.perf_counter()
    for cpu_window in windows:
        window = cpu_window.to(device)
        output = model(window, temporal_state=state)
        state = (
            None
            if output.temporal_state is None
            else output.temporal_state.detached()
        )
        scores.append(output.probability.detach().cpu())
        targets.append(window.target.detach().cpu().to(dtype=torch.long))
        normal_counts.append(window.normal_count.detach().cpu().to(dtype=torch.float64))
        attack_counts.append(window.attack_count.detach().cpu().to(dtype=torch.float64))
        ranges.append((window.window_id, offset, offset + window.num_edges))
        offset += window.num_edges
        gate_weight += window.num_edges
        for name, value in (
            ("input_gate", output.input_gate),
            ("memory_gate", output.memory_gate),
            ("output_gate", output.output_gate),
        ):
            if value is not None:
                gate_sums[name] += float(value.mean().item()) * window.num_edges
        attention = output.attention
        if attention is not None:
            probability = attention.clamp_min(torch.finfo(attention.dtype).eps)
            entropy = -(probability * probability.log()).sum(dim=-1).mean()
            gate_sums["attention_entropy"] += float(entropy.item()) * window.num_edges
            key_attention = attention.mean(dim=(1, 2))
            for index, key in enumerate(
                ("attention_attribute", "attention_structure", "attention_causal")
            ):
                if index < int(key_attention.shape[1]):
                    gate_sums[key] += float(key_attention[:, index].mean().item()) * window.num_edges
        consistency = output.dynamic_consistency
        if consistency is not None:
            for index, key in enumerate(
                ("reliability_attribute", "reliability_structure", "reliability_causal")
            ):
                gate_sums[key] += float(
                    consistency.reliability[:, index].mean().item()
                ) * window.num_edges
            gate_sums["view_disagreement"] += float(
                consistency.disagreement.mean().item()
            ) * window.num_edges
        if output.decision_gate is not None:
            gate_sums["decision_base_weight"] += float(
                output.decision_gate.mean().item()
            ) * window.num_edges
        if output.raw_expert_weight is not None:
            gate_sums["raw_expert_weight"] += float(
                output.raw_expert_weight.item()
            ) * window.num_edges
        contribution = output.view_contribution
        if contribution is not None and int(contribution.shape[1]) == 3:
            for index, key in enumerate(
                ("contribution_attribute", "contribution_structure", "contribution_causal")
            ):
                gate_sums[key] += float(
                    contribution[:, index].mean().item()
                ) * window.num_edges
    _synchronize(device)
    elapsed = time.perf_counter() - start_time
    if not scores:
        raise ValueError("evaluation split contains no events")
    statistics = {
        key: value / max(1, gate_weight) for key, value in gate_sums.items()
    }
    statistics["events_per_second"] = offset / max(elapsed, 1.0e-9)
    flow_total = sum(
        float((window.normal_count + window.attack_count).sum().item())
        for window in windows
    )
    statistics["flows_per_second"] = flow_total / max(elapsed, 1.0e-9)
    statistics["elapsed_seconds"] = elapsed
    return (
        torch.cat(scores),
        torch.cat(targets),
        torch.cat(normal_counts),
        torch.cat(attack_counts),
        ranges,
        statistics,
    )


def select_threshold(
    normal_count: Tensor,
    attack_count: Tensor,
    score: Tensor,
) -> Tuple[float, Dict[str, float]]:
    """O(E log E) flow-weighted max-F1 validation threshold."""

    normal_count = normal_count.to(dtype=torch.float64, device="cpu").reshape(-1)
    attack_count = attack_count.to(dtype=torch.float64, device="cpu").reshape(-1)
    score = score.to(dtype=torch.float64, device="cpu").reshape(-1)
    if not (normal_count.shape == attack_count.shape == score.shape):
        raise ValueError("counts and scores must align")
    order = torch.argsort(score, descending=True, stable=True)
    ordered_normal = normal_count[order]
    ordered_attack = attack_count[order]
    ordered_score = score[order]
    cumulative_tp = ordered_attack.cumsum(dim=0)
    cumulative_fp = ordered_normal.cumsum(dim=0)
    group_end = torch.ones_like(ordered_score, dtype=torch.bool)
    if ordered_score.numel() > 1:
        group_end[:-1] = ordered_score[:-1] != ordered_score[1:]
    indices = group_end.nonzero(as_tuple=False).reshape(-1)
    tp = cumulative_tp.index_select(0, indices)
    fp = cumulative_fp.index_select(0, indices)
    positives = float(attack_count.sum().item())
    precision = tp / (tp + fp).clamp_min(1.0)
    recall = tp / max(positives, 1.0)
    f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1.0e-12)
    # A tiny validation-F1 tolerance avoids choosing a severely uncalibrated
    # boundary for a negligible empirical gain.  Within that near-optimal set,
    # shrink toward the BCE decision boundary (0.5).  This is selected solely
    # from validation data and is applied identically to every model.
    candidate_thresholds = []
    for raw_index in indices.tolist():
        included_score = ordered_score[int(raw_index)]
        if int(raw_index) + 1 < int(ordered_score.numel()):
            excluded_score = ordered_score[int(raw_index) + 1]
            candidate_thresholds.append(0.5 * (included_score + excluded_score))
        else:
            candidate_thresholds.append(included_score)
    threshold_tensor = torch.stack(candidate_thresholds)
    near_optimal = f1 >= f1.max() - 5.0e-4
    distance = (threshold_tensor - 0.5).abs()
    distance = distance.masked_fill(~near_optimal, float("inf"))
    best_position = int(torch.argmin(distance).item())
    threshold = float(threshold_tensor[best_position].item())
    return threshold, flow_classification_metrics(
        normal_count, attack_count, score, threshold
    )


def flow_classification_metrics(
    normal_count: Tensor,
    attack_count: Tensor,
    score: Tensor,
    threshold: float,
) -> Dict[str, float]:
    """Metrics at original-flow granularity for aggregated graph edges."""

    normal = normal_count.to(dtype=torch.float64, device="cpu").reshape(-1)
    attack = attack_count.to(dtype=torch.float64, device="cpu").reshape(-1)
    score = score.to(dtype=torch.float64, device="cpu").reshape(-1)
    if not (normal.shape == attack.shape == score.shape):
        raise ValueError("counts and scores must align")
    predicted = score >= float(threshold)
    tp = float(attack[predicted].sum().item())
    fn = float(attack[~predicted].sum().item())
    fp = float(normal[predicted].sum().item())
    tn = float(normal[~predicted].sum().item())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    far = fp / (fp + tn) if fp + tn else 0.0
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0

    order = torch.argsort(score, descending=True, stable=True)
    ordered_score = score[order]
    ordered_attack = attack[order]
    ordered_normal = normal[order]
    group_end = torch.ones_like(ordered_score, dtype=torch.bool)
    if ordered_score.numel() > 1:
        group_end[:-1] = ordered_score[:-1] != ordered_score[1:]
    indices = group_end.nonzero(as_tuple=False).reshape(-1)
    cumulative_attack = ordered_attack.cumsum(0).index_select(0, indices)
    cumulative_normal = ordered_normal.cumsum(0).index_select(0, indices)
    total_attack = float(attack.sum().item())
    total_normal = float(normal.sum().item())
    recall_curve = cumulative_attack / max(total_attack, 1.0)
    precision_curve = cumulative_attack / (
        cumulative_attack + cumulative_normal
    ).clamp_min(1.0)
    previous_recall = torch.cat((recall_curve.new_zeros(1), recall_curve[:-1]))
    auprc = float(
        ((recall_curve - previous_recall) * precision_curve).sum().item()
    )
    tpr = torch.cat((recall_curve.new_zeros(1), recall_curve))
    fpr = torch.cat(
        (
            cumulative_normal.new_zeros(1),
            cumulative_normal / max(total_normal, 1.0),
        )
    )
    auroc = float(torch.trapz(tpr, fpr).item())

    total = normal + attack
    total_flows = float(total.sum().item())
    brier = float(
        (attack * (1.0 - score).square() + normal * score.square()).sum().item()
        / max(total_flows, 1.0)
    )
    epsilon = torch.finfo(torch.float64).eps
    clipped = score.clamp(epsilon, 1.0 - epsilon)
    nll = float(
        (-(attack * clipped.log()) - normal * (1.0 - clipped).log()).sum().item()
        / max(total_flows, 1.0)
    )
    ece = 0.0
    for bin_index in range(15):
        lower = bin_index / 15.0
        upper = (bin_index + 1) / 15.0
        selected = (score >= lower) & (
            score <= upper if bin_index == 14 else score < upper
        )
        bin_weight = float(total[selected].sum().item())
        if bin_weight:
            confidence = float(
                (score[selected] * total[selected]).sum().item() / bin_weight
            )
            accuracy = float(attack[selected].sum().item() / bin_weight)
            ece += (bin_weight / max(total_flows, 1.0)) * abs(confidence - accuracy)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": mcc,
        "far": far,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "threshold": float(threshold),
        "support": total_flows,
        "auprc": auprc,
        "auroc": auroc,
        "ece": ece,
        "brier": brier,
        "nll": nll,
    }


def binary_auroc(target: Tensor, score: Tensor) -> float:
    target = target.to(dtype=torch.long, device="cpu").reshape(-1)
    score = score.to(dtype=torch.float64, device="cpu").reshape(-1)
    positives = int((target == 1).sum().item())
    negatives = int((target == 0).sum().item())
    if positives == 0 or negatives == 0:
        return float("nan")
    order = torch.argsort(score, stable=True)
    ordered_score = score[order]
    ordered_target = target[order]
    rank_sum = 0.0
    start = 0
    count = int(score.numel())
    while start < count:
        end = start + 1
        while end < count and ordered_score[end] == ordered_score[start]:
            end += 1
        average_rank = 0.5 * ((start + 1) + end)
        rank_sum += average_rank * int(ordered_target[start:end].sum().item())
        start = end
    return (rank_sum - positives * (positives + 1) / 2.0) / (
        positives * negatives
    )


def _window_rows(
    dataset: str,
    variant: str,
    seed: int,
    target: Tensor,
    score: Tensor,
    normal_count: Tensor,
    attack_count: Tensor,
    ranges: Sequence[Tuple[str, int, int]],
    threshold: float,
) -> List[Dict[str, object]]:
    rows = []
    for window_id, start, end in ranges:
        edge_metrics = asdict(
            binary_classification_metrics(
                target[start:end], score[start:end], threshold
            )
        )
        metrics = flow_classification_metrics(
            normal_count[start:end], attack_count[start:end],
            score[start:end], threshold,
        )
        rows.append(
            {
                "dataset": dataset,
                "variant": variant,
                "seed": seed,
                "window": window_id,
                **{"edge_" + key: value for key, value in edge_metrics.items()},
                **metrics,
            }
        )
    return rows


def save_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_one(
    dataset: str,
    variant: str,
    config: Mapping[str, object],
    device: torch.device,
    run_root: Path,
    epochs_override: Optional[int] = None,
    quick: bool = False,
    split_override: Optional[TrafficDatasetSplit] = None,
    protocol_override: Optional[str] = None,
) -> Dict[str, object]:
    training = dict(config["training"])
    training.update(config.get("dataset_overrides", {}).get(dataset, {}))
    if epochs_override is not None:
        training["epochs"] = int(epochs_override)
    if quick:
        training["epochs"] = min(2, int(training["epochs"]))
        training["patience"] = min(2, int(training["patience"]))
    seed = int(training["seed"])
    set_seed(seed)
    split = split_override
    if split is None:
        split = load_paper9_split(
            str(config["data"]["graph_root"]),
            dataset,
            float(config["data"]["validation_fraction"]),
        )
    elif split.dataset != dataset:
        raise ValueError("split override dataset does not match requested dataset")
    if quick:
        split = TrafficDatasetSplit(
            dataset=split.dataset,
            fit=split.fit[: min(2, len(split.fit))],
            validation=split.validation[:1],
            test=split.test[:1],
            feature_dim=split.feature_dim,
            num_edge_types=split.num_edge_types,
        )
    model = build_model(split, config, variant).to(device)
    loss_module = build_loss(split, config, variant).to(device)
    raw_pretrain_history = pretrain_raw_expert(
        model, loss_module, split.fit, device, training
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=bool(training["amp"]) and device.type == "cuda"
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    trainable, total_parameters = model_parameter_counts(model)
    best_state = _snapshot(model)
    best_score = (-math.inf, -math.inf)
    best_epoch = 0
    stale = 0
    history: List[Dict[str, object]] = []
    train_start = time.perf_counter()
    for epoch in range(1, int(training["epochs"]) + 1):
        epoch_start = time.perf_counter()
        train_losses = train_epoch(
            model, loss_module, split.fit, optimizer, scaler, device, training
        )
        (
            val_score, val_target, val_normal, val_attack, _, val_stats,
        ) = evaluate(
            model, split.validation, device
        )
        threshold, val_metrics = select_threshold(
            val_normal, val_attack, val_score
        )
        # AUPRC is threshold-free and substantially more stable than a single
        # validation cut under the aggregated-flow class distributions.
        checkpoint_metric = str(training.get("checkpoint_metric", "auprc"))
        if checkpoint_metric == "f1":
            checkpoint_score = (float(val_metrics["f1"]), float(val_metrics["auprc"]))
        elif checkpoint_metric == "auprc":
            checkpoint_score = (float(val_metrics["auprc"]), float(val_metrics["f1"]))
        else:
            raise ValueError("checkpoint_metric must be 'f1' or 'auprc'")
        improved = checkpoint_score > best_score
        if improved:
            best_score = checkpoint_score
            best_state = _snapshot(model)
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        row = {
            "epoch": epoch,
            **{"train_" + key: value for key, value in train_losses.items()},
            "val_threshold": threshold,
            "val_f1": val_metrics["f1"],
            "val_auprc": val_metrics["auprc"],
            "val_mcc": val_metrics["mcc"],
            "epoch_seconds": time.perf_counter() - epoch_start,
            "checkpoint": int(improved),
        }
        history.append(row)
        print(
            "[%s/%s] epoch %d f1=%.4f auprc=%.4f loss=%.4f time=%.1fs"
            % (
                dataset,
                variant,
                epoch,
                val_metrics["f1"],
                val_metrics["auprc"],
                train_losses["total"],
                row["epoch_seconds"],
            ),
            flush=True,
        )
        if stale >= int(training["patience"]):
            break
    training_seconds = time.perf_counter() - train_start
    model.load_state_dict(best_state)
    (
        val_score, val_target, val_normal, val_attack, _, val_stats,
    ) = evaluate(model, split.validation, device)
    threshold, val_metrics = select_threshold(val_normal, val_attack, val_score)
    (
        test_score, test_target, test_normal, test_attack,
        test_ranges, test_stats,
    ) = evaluate(
        model, split.test, device
    )
    edge_test_metrics = asdict(
        binary_classification_metrics(test_target, test_score, threshold)
    )
    edge_test_metrics["auroc"] = binary_auroc(test_target, test_score)
    test_metrics = flow_classification_metrics(
        test_normal, test_attack, test_score, threshold
    )
    peak_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        if device.type == "cuda" else float("nan")
    )
    output_directory = run_root / dataset / variant
    output_directory.mkdir(parents=True, exist_ok=True)
    save_csv(output_directory / "training_history.csv", history)
    save_csv(
        output_directory / "raw_pretraining_history.csv", raw_pretrain_history
    )
    save_csv(
        output_directory / "test_window_metrics.csv",
        _window_rows(
            dataset, variant, seed, test_target, test_score,
            test_normal, test_attack, test_ranges, threshold,
        ),
    )
    torch.save(best_state, output_directory / "best_model.pt")
    result: Dict[str, object] = {
        "dataset": dataset,
        "variant": variant,
        "seed": seed,
        "protocol": protocol_override or "fixed_train_tail_validation_fixed_test",
        "quick_smoke": int(quick),
        "best_epoch": best_epoch,
        "fit_windows": len(split.fit),
        "validation_windows": len(split.validation),
        "test_windows": len(split.test),
        "feature_dim": split.feature_dim,
        "trainable_parameters": trainable,
        "total_parameters": total_parameters,
        "training_seconds": training_seconds,
        "gpu_peak_mb": peak_mb,
        "validation_threshold": threshold,
        "validation_f1": val_metrics["f1"],
        "validation_auprc": val_metrics["auprc"],
        "test_events_per_second": test_stats["events_per_second"],
        **{"test_" + key: value for key, value in test_metrics.items()},
        **{"test_edge_" + key: value for key, value in edge_test_metrics.items()},
        **{"test_" + key: value for key, value in test_stats.items()
           if key not in {"events_per_second"}},
    }
    (output_directory / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "gatedprov_traffic_six.yaml")
    )
    parser.add_argument(
        "--dataset", choices=("all",) + TRAFFIC_DATASETS, default="all"
    )
    parser.add_argument(
        "--variant",
        choices=("all_core", "all_dynamic") + VARIANTS,
        default="no_relation_router",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    datasets = (
        list(config["data"]["datasets"])
        if args.dataset == "all" else [args.dataset]
    )
    if args.variant == "all_core":
        variants = ["full", "legacy_like"]
    elif args.variant == "all_dynamic":
        variants = ["dynamic_consistency", "dynamic_fusion", "dynamic_joint"]
    else:
        variants = [args.variant]
    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = ROOT / str(config["output"]["root"]) / run_name
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "resolved_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    rows = []
    for dataset in datasets:
        for variant in variants:
            rows.append(
                run_one(
                    dataset,
                    variant,
                    config,
                    device,
                    run_root,
                    epochs_override=args.epochs,
                    quick=args.quick,
                )
            )
            save_csv(run_root / "summary.csv", rows)
    print("Results: %s" % (run_root / "summary.csv"), flush=True)


if __name__ == "__main__":
    main()
