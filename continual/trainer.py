"""Chronological initial and continual training protocol for GatedProv."""

from __future__ import annotations

import copy
import itertools
import math
import os
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
from torch import Tensor, nn

from data import PhaseData, select_phase_events
from models import (
    GatedProv,
    GatedProvLoss,
    GatedProvLossOutput,
    GatedProvOutput,
    TGNState,
    inverse_sqrt_class_weights,
    sample_mask_positions,
)

from .metrics import (
    BinaryMetrics,
    PhaseMetrics,
    adaptation_gain,
    binary_classification_metrics,
    forgetting,
    model_parameter_counts,
    select_validation_threshold,
)
from .prototype_memory import PrototypeMemory


@dataclass(frozen=True)
class ContinualTrainerConfig:
    fast_lr: float = 1.0e-3
    slow_lr: Optional[float] = None
    adaptation_fast_lr: Optional[float] = None
    weight_decay: float = 1.0e-4
    phase0_epochs: int = 50
    phase0_early_stopping_patience: int = 0
    phase0_early_stopping_min_epochs: int = 1
    phase0_selection_metric: str = "auprc"
    adaptation_epochs: int = 5
    attribute_mask_ratio: float = 0.15
    structural_mask_ratio: float = 0.20
    gradient_clip_norm: float = 1.0
    strategy: str = "prototype_distill"
    replay_max_events: int = 10000
    replay_weight: float = 1.0
    threshold_criterion: str = "max_f1"
    target_far: Optional[float] = None
    phase0_threshold_margin_mode: str = "none"
    recalibrate_threshold_on_adaptation: bool = False
    threshold_ema: float = 0.8
    prefix_threshold_alignment: str = "none"
    prefix_threshold_min_nodes: int = 2
    prefix_threshold_ema: float = 0.8
    threshold_min_positives: int = 2
    adaptation_threshold_criterion: str = "max_f1"
    adaptation_target_far: Optional[float] = None
    threshold_max_step: float = 1.0
    threshold_guard_min_f1_gain: float = 0.0
    temperature_scaling: bool = False
    temperature_min: float = 0.25
    temperature_max: float = 20.0
    temperature_steps: int = 81
    temperature_fit_bias: bool = False
    prototype_adapter_enabled: bool = False
    prototype_adapter_allow_saturated_guard: bool = False
    prototype_adapter_selection_metric: str = "f1"
    prototype_adapter_guard_metric: str = "f1"
    prototype_adapter_viewwise: bool = False
    prototype_adapter_initialize_on_validation: bool = False
    adaptation_update_mode: str = "network"
    prototype_adapter_optimizer: str = "grid"
    prototype_adapter_fit_steps: int = 25
    prototype_adapter_fit_lr: float = 0.05
    prototype_adapter_fit_l2: float = 1.0
    prototype_adapter_fit_rank_weight: float = 0.1
    prototype_adapter_fit_rank_margin: float = 0.2
    prototype_adapter_fit_hard_negatives: int = 64
    prototype_adapter_weight_bound: float = 4.0
    prototype_adapter_shrink_grid: Tuple[float, ...] = (
        0.125,
        0.25,
        0.5,
        1.0,
    )
    prototype_adapter_weight_grid: Tuple[float, ...] = (
        0.0,
        1.0,
        2.0,
        4.0,
        8.0,
        16.0,
    )
    safe_adaptation: bool = False
    adaptation_guard_ratio: float = 0.25
    adaptation_guard_min_per_class: int = 1
    adaptation_guard_min_f1_gain: float = 0.0
    adaptation_guard_min_loss_improvement: float = 0.0
    adaptation_guard_max_far_increase: float = 0.0
    adaptation_backtracking_enabled: bool = False
    adaptation_backtracking_scales: Tuple[float, ...] = (
        0.125,
        0.25,
        0.5,
        1.0,
    )
    adaptation_backtracking_min_relative_loss_improvement: float = 0.01
    adaptation_event_supervision: bool = False
    adaptation_use_full_unlabeled_phase: bool = False
    seed: int = 13
    method: str = "gatedprov"
    ablation: str = "full"

    def __post_init__(self) -> None:
        if self.fast_lr <= 0.0:
            raise ValueError("fast_lr must be positive")
        expected_slow = self.fast_lr / 10.0
        if self.slow_lr is not None and not math.isclose(
            self.slow_lr, expected_slow, rel_tol=1.0e-9, abs_tol=0.0
        ):
            raise ValueError("slow_lr must equal fast_lr / 10")
        if self.adaptation_fast_lr is not None and self.adaptation_fast_lr <= 0.0:
            raise ValueError("adaptation_fast_lr must be positive")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay cannot be negative")
        if self.phase0_epochs <= 0 or self.adaptation_epochs <= 0:
            raise ValueError("training epochs must be positive")
        if self.phase0_early_stopping_patience < 0:
            raise ValueError("phase0_early_stopping_patience cannot be negative")
        if not 1 <= self.phase0_early_stopping_min_epochs <= self.phase0_epochs:
            raise ValueError(
                "phase0_early_stopping_min_epochs must be in [1, phase0_epochs]"
            )
        if self.phase0_selection_metric not in {"auprc", "f1", "mcc"}:
            raise ValueError("unsupported phase0_selection_metric")
        if not 0.0 <= self.attribute_mask_ratio <= 1.0:
            raise ValueError("attribute_mask_ratio must be in [0, 1]")
        if not 0.0 <= self.structural_mask_ratio <= 1.0:
            raise ValueError("structural_mask_ratio must be in [0, 1]")
        if self.gradient_clip_norm <= 0.0:
            raise ValueError("gradient_clip_norm must be positive")
        supported = (
            "frozen",
            "naive_sequential_ft",
            "prototype_distill",
            "experience_replay",
        )
        if self.strategy not in supported:
            raise ValueError("unsupported continual strategy")
        if self.replay_max_events <= 0 or self.replay_weight < 0.0:
            raise ValueError("replay budget must be positive and weight non-negative")
        if self.phase0_threshold_margin_mode not in {
            "none",
            "probability_midpoint",
            "logit_midpoint",
        }:
            raise ValueError("unsupported Phase-0 threshold margin mode")
        if not 0.0 <= self.threshold_ema < 1.0:
            raise ValueError("threshold_ema must be in [0, 1)")
        if self.prefix_threshold_alignment not in {
            "none",
            "phase0_alert_fraction",
        }:
            raise ValueError("unsupported prefix threshold alignment")
        if self.prefix_threshold_min_nodes < 2:
            raise ValueError("prefix_threshold_min_nodes must be at least two")
        if not 0.0 <= self.prefix_threshold_ema < 1.0:
            raise ValueError("prefix_threshold_ema must be in [0, 1)")
        if (
            self.recalibrate_threshold_on_adaptation
            and self.prefix_threshold_alignment != "none"
        ):
            raise ValueError(
                "supervised threshold recalibration and label-free prefix "
                "threshold alignment are mutually exclusive"
            )
        if self.threshold_min_positives <= 0:
            raise ValueError("threshold_min_positives must be positive")
        if self.adaptation_threshold_criterion not in {"max_f1", "target_far"}:
            raise ValueError("unsupported adaptation threshold criterion")
        if (
            self.adaptation_threshold_criterion == "target_far"
            and self.adaptation_target_far is None
        ):
            raise ValueError("adaptation_target_far is required for target_far")
        if self.adaptation_target_far is not None and not (
            0.0 <= self.adaptation_target_far <= 1.0
        ):
            raise ValueError("adaptation_target_far must be in [0, 1]")
        if not 0.0 < self.threshold_max_step <= 1.0:
            raise ValueError("threshold_max_step must be in (0, 1]")
        if self.threshold_guard_min_f1_gain < 0.0:
            raise ValueError("threshold_guard_min_f1_gain cannot be negative")
        if self.temperature_min <= 0.0:
            raise ValueError("temperature_min must be positive")
        if self.temperature_max < self.temperature_min:
            raise ValueError("temperature_max must be >= temperature_min")
        if self.temperature_steps < 2:
            raise ValueError("temperature_steps must be at least two")
        if not self.prototype_adapter_weight_grid:
            raise ValueError("prototype_adapter_weight_grid cannot be empty")
        if any(
            not math.isfinite(value)
            for value in self.prototype_adapter_weight_grid
        ):
            raise ValueError("prototype adapter weights must be finite")
        if self.prototype_adapter_selection_metric not in {"f1", "auprc"}:
            raise ValueError("unsupported prototype_adapter_selection_metric")
        if self.prototype_adapter_guard_metric not in {"f1", "hybrid"}:
            raise ValueError("unsupported prototype_adapter_guard_metric")
        if (
            self.prototype_adapter_initialize_on_validation
            and not self.prototype_adapter_enabled
        ):
            raise ValueError(
                "validation prototype initialization requires prototype_adapter_enabled"
            )
        if self.adaptation_update_mode not in {"network", "residual_only"}:
            raise ValueError("unsupported adaptation_update_mode")
        if self.prototype_adapter_optimizer not in {"grid", "trust_region"}:
            raise ValueError("unsupported prototype_adapter_optimizer")
        if self.prototype_adapter_fit_steps <= 0:
            raise ValueError("prototype_adapter_fit_steps must be positive")
        if self.prototype_adapter_fit_lr <= 0.0:
            raise ValueError("prototype_adapter_fit_lr must be positive")
        if self.prototype_adapter_fit_l2 < 0.0:
            raise ValueError("prototype_adapter_fit_l2 cannot be negative")
        if self.prototype_adapter_fit_rank_weight < 0.0:
            raise ValueError("prototype adapter rank weight cannot be negative")
        if self.prototype_adapter_fit_rank_margin < 0.0:
            raise ValueError("prototype adapter rank margin cannot be negative")
        if self.prototype_adapter_fit_hard_negatives <= 0:
            raise ValueError("prototype adapter hard-negative count must be positive")
        if self.prototype_adapter_weight_bound <= 0.0:
            raise ValueError("prototype adapter weight bound must be positive")
        if (
            not self.prototype_adapter_shrink_grid
            or any(
                not math.isfinite(value) or not 0.0 < value <= 1.0
                for value in self.prototype_adapter_shrink_grid
            )
            or tuple(sorted(set(self.prototype_adapter_shrink_grid)))
            != tuple(self.prototype_adapter_shrink_grid)
        ):
            raise ValueError(
                "prototype adapter shrink grid must be unique, increasing, and in (0, 1]"
            )
        if not 0.0 < self.adaptation_guard_ratio < 1.0:
            raise ValueError("adaptation_guard_ratio must be in (0, 1)")
        if self.adaptation_guard_min_per_class <= 0:
            raise ValueError("adaptation_guard_min_per_class must be positive")
        if self.adaptation_guard_min_f1_gain < 0.0:
            raise ValueError("adaptation_guard_min_f1_gain cannot be negative")
        if self.adaptation_guard_min_loss_improvement < 0.0:
            raise ValueError(
                "adaptation_guard_min_loss_improvement cannot be negative"
            )
        if self.adaptation_guard_max_far_increase < 0.0:
            raise ValueError("adaptation_guard_max_far_increase cannot be negative")
        if not self.adaptation_backtracking_scales:
            raise ValueError("adaptation_backtracking_scales cannot be empty")
        if any(
            not math.isfinite(value) or not 0.0 < value <= 1.0
            for value in self.adaptation_backtracking_scales
        ):
            raise ValueError(
                "adaptation backtracking scales must be finite and in (0, 1]"
            )
        if tuple(sorted(set(self.adaptation_backtracking_scales))) != tuple(
            self.adaptation_backtracking_scales
        ):
            raise ValueError(
                "adaptation_backtracking_scales must be unique and increasing"
            )
        if not 0.0 <= self.adaptation_backtracking_min_relative_loss_improvement < 1.0:
            raise ValueError(
                "adaptation backtracking relative loss improvement must be in [0, 1)"
            )
        if (
            self.adaptation_event_supervision
            and self.adaptation_use_full_unlabeled_phase
        ):
            raise ValueError(
                "adaptation event supervision requires a prefix-only graph"
            )

    @property
    def resolved_slow_lr(self) -> float:
        return self.fast_lr / 10.0

    @property
    def resolved_adaptation_fast_lr(self) -> float:
        return self.fast_lr if self.adaptation_fast_lr is None else self.adaptation_fast_lr

    @property
    def resolved_adaptation_slow_lr(self) -> float:
        return self.resolved_adaptation_fast_lr / 10.0


@dataclass(frozen=True)
class EvaluationResult:
    output: GatedProvOutput
    metrics: BinaryMetrics
    elapsed_seconds: float
    events_per_second: float
    gpu_peak_mb: float
    detection_delay: float
    detection_miss_rate: float


@dataclass(frozen=True)
class Phase0Result:
    threshold: float
    validation: EvaluationResult
    anchor: EvaluationResult


@dataclass(frozen=True)
class ContinualPhaseResult:
    phase_id: int
    pre_update: EvaluationResult
    post_update: EvaluationResult
    anchor: EvaluationResult
    adaptation_gain: float
    forgetting: float
    adaptation_seconds: float
    end_to_end_events_per_second: float
    gpu_peak_mb: float
    records: Tuple[PhaseMetrics, PhaseMetrics, PhaseMetrics]


class ExperienceReplayBuffer:
    """FIFO raw-phase buffer used only by the experience-replay baseline."""

    def __init__(self, max_events: int) -> None:
        if max_events <= 0:
            raise ValueError("max_events must be positive")
        self.max_events = int(max_events)
        self._phases: List[PhaseData] = []
        self._events = 0
        self._cursor = 0

    @property
    def num_events(self) -> int:
        return self._events

    def add(self, phase: PhaseData) -> None:
        stored = phase.to(torch.device("cpu"))
        if stored.num_events > self.max_events:
            keep = torch.zeros(stored.num_events, dtype=torch.bool)
            keep[-self.max_events :] = True
            selected = select_phase_events(stored, keep)
            if selected is None:
                return
            stored = selected
        self._phases.append(stored)
        self._events += stored.num_events
        while self._events > self.max_events and len(self._phases) > 1:
            removed = self._phases.pop(0)
            self._events -= removed.num_events
        self._cursor %= max(len(self._phases), 1)

    def sample(self, device: torch.device) -> Optional[PhaseData]:
        if not self._phases:
            return None
        phase = self._phases[self._cursor % len(self._phases)]
        self._cursor = (self._cursor + 1) % len(self._phases)
        return phase.to(device)

    def checkpoint_state(self) -> Dict[str, Any]:
        return {
            "max_events": self.max_events,
            "events": self._events,
            "cursor": self._cursor,
            "phases": tuple(phase.to(torch.device("cpu")) for phase in self._phases),
        }

    def load_checkpoint_state(self, state: Mapping[str, Any]) -> None:
        if int(state["max_events"]) != self.max_events:
            raise ValueError("replay checkpoint budget does not match trainer config")
        phases = [phase.to(torch.device("cpu")) for phase in state["phases"]]
        events = sum(phase.num_events for phase in phases)
        if events != int(state["events"]) or events > self.max_events:
            raise ValueError("invalid replay checkpoint event accounting")
        self._phases = phases
        self._events = events
        self._cursor = int(state["cursor"]) % max(len(phases), 1)


class ContinualTrainer:
    """Run paired pre/post continual evaluation with temporal state replay."""

    CHECKPOINT_VERSION = 4

    def __init__(
        self,
        model: GatedProv,
        criterion: GatedProvLoss,
        config: Optional[ContinualTrainerConfig] = None,
        prototype_memory: Optional[PrototypeMemory] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.criterion = criterion
        self.config = config or ContinualTrainerConfig()
        if self.config.adaptation_event_supervision:
            if self.model.event_classifier is None:
                raise ValueError(
                    "adaptation event supervision requires event_auxiliary_head"
                )
            if self.criterion.config.lambda_event_detection <= 0.0:
                raise ValueError(
                    "adaptation event supervision requires a positive event loss weight"
                )
        self.device = device or next(model.parameters()).device
        self.model.to(self.device)
        self.criterion.to(self.device)
        self.prototype_memory = prototype_memory
        if prototype_memory is not None:
            prototype_memory.to(self.device)
        if self.config.strategy == "prototype_distill" and prototype_memory is None:
            raise ValueError("prototype_distill strategy requires prototype_memory")
        self.replay_buffer = (
            ExperienceReplayBuffer(self.config.replay_max_events)
            if self.config.strategy == "experience_replay"
            else None
        )
        torch.manual_seed(self.config.seed)
        self.optimizer, self.optimizer_group_names = self._build_optimizer()
        self.threshold: Optional[float] = None
        self.initial_threshold: Optional[float] = None
        self.phase0_validation_alert_fraction: Optional[float] = None
        self.online_state: Optional[TGNState] = None
        self.anchor_phase: Optional[PhaseData] = None
        self.anchor_start_state: Optional[TGNState] = None
        self.initial_anchor_f1: Optional[float] = None
        self.records: List[PhaseMetrics] = []
        self.completed_phase = -1
        self.prototype_adapter_weights = (0.0, 0.0, 0.0)
        self.temperature = 1.0
        self.calibration_bias = 0.0

    @property
    def prototype_adapter_weight(self) -> float:
        """Legacy scalar summary; assigning it sets all three view weights."""

        return float(sum(self.prototype_adapter_weights) / 3.0)

    @prototype_adapter_weight.setter
    def prototype_adapter_weight(self, value: float) -> None:
        scalar = float(value)
        self.prototype_adapter_weights = (scalar, scalar, scalar)

    def _build_optimizer(self) -> Tuple[torch.optim.Optimizer, Tuple[str, ...]]:
        fast_parameters: List[nn.Parameter] = []
        slow_parameters: List[nn.Parameter] = []
        fast_parameters.extend(self.model.fusion.parameters())
        fast_parameters.extend(self.model.classifier.parameters())
        if self.model.view_classifiers is not None:
            fast_parameters.extend(self.model.view_classifiers.parameters())
        if self.model.event_type_embedding is not None:
            fast_parameters.extend(self.model.event_type_embedding.parameters())
        if self.model.event_classifier is not None:
            fast_parameters.extend(self.model.event_classifier.parameters())
        for encoder in (
            self.model.attribute_encoder,
            self.model.structural_encoder,
            self.model.causal_encoder,
        ):
            if encoder is not None:
                slow_parameters.extend(encoder.parameters())
        fast_ids = {id(parameter) for parameter in fast_parameters}
        slow_ids = {id(parameter) for parameter in slow_parameters}
        if fast_ids & slow_ids:
            raise RuntimeError("fast and slow optimizer groups overlap")
        model_ids = {id(parameter) for parameter in self.model.parameters()}
        if fast_ids | slow_ids != model_ids:
            raise RuntimeError("some model parameters are missing from optimizer groups")
        groups = []
        names = []
        if fast_parameters:
            groups.append(
                {
                    "params": fast_parameters,
                    "lr": self.config.fast_lr,
                    "group_name": "fast",
                }
            )
            names.append("fast")
        if slow_parameters:
            groups.append(
                {
                    "params": slow_parameters,
                    "lr": self.config.resolved_slow_lr,
                    "group_name": "slow",
                }
            )
            names.append("slow")
        optimizer = torch.optim.AdamW(
            groups, weight_decay=self.config.weight_decay
        )
        return optimizer, tuple(names)

    @staticmethod
    def _clone_state(state: Optional[TGNState]) -> Optional[TGNState]:
        return None if state is None else state.clone(detach=True)

    def _training_masks(self, phase: PhaseData) -> Tuple[Tensor, Tensor]:
        endpoint_valid = torch.stack(
            (phase.src_attr_mask, phase.dst_attr_mask), dim=1
        ).reshape(-1, phase.src_attr_mask.shape[1])
        endpoint_node = torch.stack((phase.src, phase.dst), dim=1).reshape(-1)
        last_indices = self.model._last_endpoint_indices(
            endpoint_node, phase.num_nodes
        )
        selected_mask = sample_mask_positions(
            endpoint_valid.index_select(0, last_indices),
            self.config.attribute_mask_ratio,
        )
        attribute_mask = torch.zeros_like(endpoint_valid)
        attribute_mask.index_copy_(0, last_indices, selected_mask)
        node_valid = torch.ones(
            phase.num_nodes, dtype=torch.bool, device=phase.node_type.device
        )
        node_mask = sample_mask_positions(
            node_valid, self.config.structural_mask_ratio
        )
        return attribute_mask, node_mask

    def _enabled_view_mask(self, node_count: int) -> Tensor:
        enabled = torch.tensor(
            [
                self.model.config.use_attribute,
                self.model.config.use_structure,
                self.model.config.use_causal,
            ],
            dtype=torch.bool,
            device=self.device,
        )
        return enabled.view(1, 3).expand(node_count, -1)

    def _event_auxiliary_label_mask(self, phase: PhaseData) -> Tensor:
        """Expose event labels only while fitting the initial training split."""

        if self.completed_phase < 0:
            return phase.event_label >= 0
        return torch.zeros_like(phase.event_label, dtype=torch.bool)

    @staticmethod
    def _adaptation_event_auxiliary_supervision(
        phase: PhaseData,
    ) -> Tuple[Tensor, Tensor]:
        """Derive prefix-event targets from optimizer-visible node labels.

        ``phase`` must already be the chronological adaptation-prefix subgraph.
        Requiring both endpoints in ``label_mask`` prevents events touching a
        held-out guard node from feeding its label back through the event head.
        Targets are the OR of the two visible endpoint labels, so this auxiliary
        task consumes no event-level oracle beyond the declared node-label
        budget.
        A one-class event slice is skipped to avoid a purely negative or purely
        positive auxiliary update on very small adaptation prefixes.
        """

        source_visible = phase.label_mask.index_select(0, phase.src)
        destination_visible = phase.label_mask.index_select(0, phase.dst)
        selected = source_visible & destination_visible
        target = torch.maximum(
            phase.node_label.index_select(0, phase.src),
            phase.node_label.index_select(0, phase.dst),
        )
        labels = target[selected]
        if not labels.numel() or torch.unique(labels).numel() < 2:
            selected = torch.zeros_like(selected)
        return target, selected

    def _loss_for_phase(
        self,
        phase: PhaseData,
        state: Optional[TGNState],
        use_distillation: bool,
        event_label_mask_override: Optional[Tensor] = None,
        event_target_override: Optional[Tensor] = None,
    ) -> Tuple[GatedProvOutput, GatedProvLossOutput]:
        attribute_mask, node_mask = self._training_masks(phase)
        event_label_mask = (
            self._event_auxiliary_label_mask(phase)
            if event_label_mask_override is None
            else event_label_mask_override
        )
        if (
            event_label_mask.shape != phase.event_label.shape
            or event_label_mask.dtype != torch.bool
        ):
            raise TypeError("event label mask must be boolean with shape [E]")
        event_target = (
            phase.event_label
            if event_target_override is None
            else event_target_override
        )
        if event_target.shape != phase.event_label.shape:
            raise ValueError("event target must have shape [E]")
        compute_event_logits = bool(
            self.criterion.config.lambda_event_detection > 0.0
            and event_label_mask.any().item()
        )
        output = self.model(
            phase,
            temporal_state=self._clone_state(state),
            masked_node_mask=node_mask,
            masked_attribute_positions=attribute_mask,
            compute_event_logits=compute_event_logits,
        )
        distillation = None
        prototype_rehearsal = None
        if use_distillation and self.prototype_memory is not None:
            distillation = self.prototype_memory.distillation_loss(
                output.view_embeddings,
                phase.node_label,
                phase.label_mask,
                self._enabled_view_mask(phase.num_nodes),
            ).total
            rehearsal = self.prototype_memory.rehearsal_batch(
                device=self.device,
                dtype=output.view_embeddings.dtype,
            )
            if rehearsal is not None:
                rehearsal_fusion = self.model.fusion(
                    rehearsal.view_embeddings, rehearsal.view_mask
                )
                rehearsal_logits = self.model.classifier(
                    rehearsal_fusion.fused
                ).squeeze(-1)
                prototype_rehearsal = nn.functional.binary_cross_entropy_with_logits(
                    rehearsal_logits,
                    rehearsal.labels.to(dtype=rehearsal_logits.dtype),
                )
        edge_weights = inverse_sqrt_class_weights(
            phase.edge_type,
            self.model.config.causal.num_event_types,
        )
        losses = self.criterion(
            output,
            node_target=phase.node_label,
            node_label_mask=phase.label_mask,
            edge_class_weights=edge_weights,
            distillation_loss=distillation,
            prototype_rehearsal_loss=prototype_rehearsal,
            event_target=event_target,
            event_label_mask=event_label_mask,
        )
        return output, losses

    def _train_phase(
        self,
        phase: PhaseData,
        state: Optional[TGNState],
        epochs: int,
        use_distillation: bool,
        event_label_mask_override: Optional[Tensor] = None,
        event_target_override: Optional[Tensor] = None,
    ) -> None:
        for _ in range(epochs):
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            _, losses = self._loss_for_phase(
                phase,
                state,
                use_distillation=use_distillation,
                event_label_mask_override=event_label_mask_override,
                event_target_override=event_target_override,
            )
            total = losses.total
            if self.replay_buffer is not None:
                replay_phase = self.replay_buffer.sample(self.device)
                if replay_phase is not None:
                    _, replay_losses = self._loss_for_phase(
                        replay_phase, state=None, use_distillation=False
                    )
                    total = total + self.config.replay_weight * replay_losses.total
            total.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.gradient_clip_norm
            )
            self.optimizer.step()

    def _use_adaptation_learning_rates(self) -> None:
        rates = {
            "fast": self.config.resolved_adaptation_fast_lr,
            "slow": self.config.resolved_adaptation_slow_lr,
        }
        for group in self.optimizer.param_groups:
            name = group.get("group_name")
            if name in rates:
                group["lr"] = rates[name]

    def _split_adaptation_guard(
        self, phase: PhaseData
    ) -> Tuple[Optional[PhaseData], Optional[Tensor]]:
        """Hold out deterministic per-class labels for update acceptance.

        The graph and event order remain unchanged. Only the supervised node
        masks are split, so guard labels are never consumed by the optimizer.
        If either class is too scarce for disjoint train/guard support, the
        safe policy skips the parameter update for that phase.
        """

        if not self.config.safe_adaptation:
            return phase, None
        train_mask = phase.label_mask.clone()
        guard_mask = torch.zeros_like(phase.label_mask)
        minimum = self.config.adaptation_guard_min_per_class
        for class_id in range(2):
            indices = (
                phase.label_mask & (phase.node_label == class_id)
            ).nonzero().flatten()
            if int(indices.numel()) < 2 * minimum:
                return None, None
            guard_count = max(
                minimum,
                int(math.floor(indices.numel() * self.config.adaptation_guard_ratio)),
            )
            guard_count = min(guard_count, int(indices.numel()) - minimum)
            selected = indices[-guard_count:]
            train_mask[selected] = False
            guard_mask[selected] = True
        return replace(phase, label_mask=train_mask), guard_mask

    @staticmethod
    def _full_unlabeled_adaptation_phase(
        phase: PhaseData, labelled_phase: PhaseData
    ) -> PhaseData:
        """Use the observed full graph while exposing only adaptation labels."""

        full_positions = {
            int(node_id): index
            for index, node_id in enumerate(
                phase.global_node_ids.detach().cpu().tolist()
            )
        }
        label_mask = torch.zeros_like(phase.label_mask)
        node_label = torch.zeros_like(phase.node_label)
        labelled_ids = labelled_phase.global_node_ids.detach().cpu().tolist()
        labelled_mask = labelled_phase.label_mask.detach().cpu().tolist()
        labelled_values = labelled_phase.node_label.detach().cpu().tolist()
        for node_id, visible, label in zip(
            labelled_ids, labelled_mask, labelled_values
        ):
            if not visible:
                continue
            position = full_positions.get(int(node_id))
            if position is None:
                raise ValueError("adaptation node is absent from the full phase")
            label_mask[position] = True
            node_label[position] = int(label)
        return replace(phase, node_label=node_label, label_mask=label_mask)

    @staticmethod
    def _balanced_guard_log_loss(target: Tensor, probability: Tensor) -> float:
        target = target.to(dtype=probability.dtype)
        probability = probability.clamp(1.0e-7, 1.0 - 1.0e-7)
        losses = nn.functional.binary_cross_entropy(
            probability, target, reduction="none"
        )
        class_losses = [
            losses[target == class_id].mean()
            for class_id in (0, 1)
            if (target == class_id).any().item()
        ]
        if len(class_losses) != 2:
            return float("inf")
        return float(torch.stack(class_losses).mean().item())

    def _guard_accepts(
        self,
        before: BinaryMetrics,
        after: BinaryMetrics,
        target: Tensor,
        before_probability: Tensor,
        after_probability: Tensor,
    ) -> bool:
        before_loss = self._balanced_guard_log_loss(
            target, before_probability
        )
        after_loss = self._balanced_guard_log_loss(target, after_probability)
        return (
            after.f1 + 1.0e-12
            >= before.f1 + self.config.adaptation_guard_min_f1_gain
            and after_loss
            <= before_loss
            - self.config.adaptation_guard_min_loss_improvement
            + 1.0e-12
            and after.far
            <= before.far
            + self.config.adaptation_guard_max_far_increase
            + 1.0e-12
        )

    def _backtracking_guard_accepts(
        self,
        before: BinaryMetrics,
        after: BinaryMetrics,
        before_loss: float,
        after_loss: float,
    ) -> bool:
        """Use continuous guard evidence without relaxing safety constraints."""

        required_loss = before_loss * (
            1.0
            - self.config.adaptation_backtracking_min_relative_loss_improvement
        )
        return (
            math.isfinite(after_loss)
            and after_loss <= required_loss + 1.0e-12
            and after.auprc + 1.0e-12 >= before.auprc
            and after.f1 + 1.0e-12 >= before.f1
            and after.far
            <= before.far
            + self.config.adaptation_guard_max_far_increase
            + 1.0e-12
        )

    def _load_interpolated_parameter_state(
        self,
        model_snapshot: Mapping[str, Tensor],
        candidate_snapshot: Mapping[str, Tensor],
        scale: float,
    ) -> None:
        """Restore buffers and apply a scaled candidate delta to parameters."""

        self.model.load_state_dict(model_snapshot)
        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                before = model_snapshot[name].to(
                    device=parameter.device, dtype=parameter.dtype
                )
                candidate = candidate_snapshot[name].to(
                    device=parameter.device, dtype=parameter.dtype
                )
                parameter.copy_(before + float(scale) * (candidate - before))

    def _threshold_guard_accepts(
        self,
        before: BinaryMetrics,
        after: BinaryMetrics,
    ) -> bool:
        """Accept a fitted threshold only when held-out utility improves safely."""

        return (
            after.f1 + 1.0e-12
            >= before.f1 + self.config.threshold_guard_min_f1_gain
            and after.far
            <= before.far
            + self.config.adaptation_guard_max_far_increase
            + 1.0e-12
        )

    @staticmethod
    def _top_fraction_threshold(scores: Tensor, alert_fraction: float) -> float:
        """Return a deterministic threshold for the top score fraction.

        The function is intentionally label-free.  With tied scores, a scalar
        threshold cannot split a tied group, so the whole boundary group is
        included.  A positive reference fraction always selects at least one
        node; a zero fraction uses the next representable value above the
        maximum score.
        """

        flattened = scores.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        if not flattened.numel():
            raise ValueError("prefix threshold alignment requires node scores")
        if not torch.isfinite(flattened).all().item():
            raise ValueError("prefix threshold alignment scores must be finite")
        fraction = float(alert_fraction)
        if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise ValueError("alert_fraction must be in [0, 1]")
        if fraction == 0.0:
            return math.nextafter(float(flattened.max().item()), math.inf)
        selected_count = min(
            int(flattened.numel()),
            max(1, int(math.ceil(fraction * int(flattened.numel()) - 1.0e-12))),
        )
        ordered = torch.sort(flattened, descending=True, stable=True).values
        return float(ordered[selected_count - 1].item())

    def _align_threshold_from_prefix_scores(
        self,
        scores: Tensor,
        diagnostics: Dict[str, float],
    ) -> None:
        """Align the live threshold without inspecting phase labels."""

        if self.threshold is None:
            raise RuntimeError("Phase-0 threshold must be selected before alignment")
        diagnostics["threshold_update_accepted"] = 0.0
        if int(scores.numel()) < self.config.prefix_threshold_min_nodes:
            diagnostics["threshold_after"] = float(self.threshold)
            return
        if self.phase0_validation_alert_fraction is None:
            raise RuntimeError(
                "Phase-0 validation alert fraction is unavailable for alignment"
            )
        candidate = self._top_fraction_threshold(
            scores, self.phase0_validation_alert_fraction
        )
        diagnostics["threshold_candidate"] = candidate
        self.threshold = (
            self.config.prefix_threshold_ema * self.threshold
            + (1.0 - self.config.prefix_threshold_ema) * candidate
        )
        diagnostics["threshold_after"] = float(self.threshold)
        diagnostics["threshold_update_accepted"] = 1.0

    def _prototype_adapter_residual(
        self,
        output: GatedProvOutput,
        weights: Tuple[float, float, float],
    ) -> Tensor:
        if self.prototype_memory is None:
            return torch.zeros_like(output.logits)
        margins = self.prototype_memory.class_margin_by_view(
            output.view_embeddings, output.view_mask
        )
        weight_tensor = margins.new_tensor(weights).view(1, 3)
        enabled = output.view_mask.to(dtype=margins.dtype)
        return (margins * weight_tensor).sum(dim=1) / enabled.sum(dim=1).clamp_min(1.0)

    def _select_prototype_adapter_weights(
        self,
        output: GatedProvOutput,
        target: Tensor,
        label_mask: Tensor,
        selection_threshold: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        threshold = self.threshold if selection_threshold is None else float(
            selection_threshold
        )
        if self.prototype_memory is None or threshold is None:
            return self.prototype_adapter_weights
        # Candidate selection is supervised only by the exposed adaptation
        # labels. Slice before the grid search so that each candidate neither
        # transfers the full phase to CPU nor recomputes prototype similarity
        # for unlabelled nodes.
        selected_target = target[label_mask]
        selected_logits = output.logits[label_mask]
        selected_embeddings = output.view_embeddings[label_mask]
        selected_view_mask = output.view_mask[label_mask]
        selected_margins = self.prototype_memory.class_margin_by_view(
            selected_embeddings, selected_view_mask
        )
        enabled = selected_view_mask.to(dtype=selected_margins.dtype)

        current_weights = selected_margins.new_tensor(
            self.prototype_adapter_weights
        ).view(1, 3)
        current_residual = (
            (selected_margins * current_weights).sum(dim=1)
            / enabled.sum(dim=1).clamp_min(1.0)
        )
        # Inference calibrates the final (base + prototype) logit. Undo the
        # current monotonic calibration before replacing its residual, then
        # apply the same calibration to every candidate.
        current_raw_logits = (
            selected_logits - self.calibration_bias
        ) * self.temperature
        base_logits = current_raw_logits - current_residual
        candidates = []
        grid = tuple(float(value) for value in self.config.prototype_adapter_weight_grid)
        candidate_weights = (
            itertools.product(grid, repeat=3)
            if self.config.prototype_adapter_viewwise
            else ((value, value, value) for value in grid)
        )
        for weights in candidate_weights:
            weights = tuple(float(value) for value in weights)
            weight_tensor = selected_margins.new_tensor(weights).view(1, 3)
            residual = (
                (selected_margins * weight_tensor).sum(dim=1)
                / enabled.sum(dim=1).clamp_min(1.0)
            )
            candidate_logits = (
                (base_logits + residual) / self.temperature
                + self.calibration_bias
            )
            probability = torch.sigmoid(candidate_logits)
            raw_probability = torch.sigmoid(base_logits + residual)
            metrics = binary_classification_metrics(
                selected_target, probability, threshold
            )
            if self.config.prototype_adapter_selection_metric == "auprc":
                raw_loss = self._balanced_guard_log_loss(
                    selected_target, raw_probability
                )
                primary = (metrics.auprc, -raw_loss, metrics.f1, metrics.mcc)
            else:
                primary = (metrics.f1, metrics.mcc, metrics.precision, -metrics.far)
            candidates.append(
                primary
                + (
                    -sum(
                        abs(value - previous)
                        for value, previous in zip(
                            weights, self.prototype_adapter_weights
                        )
                    ),
                    -sum(weights),
                    weights,
                )
            )
        return max(candidates)[-1]

    def _fit_prototype_adapter_weights(
        self,
        output: GatedProvOutput,
        target: Tensor,
        label_mask: Tensor,
    ) -> Tuple[float, float, float]:
        """Fit only three bounded residual weights on exposed prefix labels."""

        if self.prototype_memory is None:
            return self.prototype_adapter_weights
        selected_target = target[label_mask]
        if not (
            (selected_target == 0).any().item()
            and (selected_target == 1).any().item()
        ):
            return self.prototype_adapter_weights
        selected_logits = output.logits[label_mask].detach()
        selected_embeddings = output.view_embeddings[label_mask].detach()
        selected_view_mask = output.view_mask[label_mask]
        margins = self.prototype_memory.class_margin_by_view(
            selected_embeddings, selected_view_mask
        ).detach()
        enabled = selected_view_mask.to(dtype=margins.dtype)
        denominator = enabled.sum(dim=1).clamp_min(1.0)
        previous = margins.new_tensor(self.prototype_adapter_weights)
        current_residual = (
            (margins * previous.view(1, 3)).sum(dim=1) / denominator
        )
        current_raw_logits = (
            selected_logits - self.calibration_bias
        ) * self.temperature
        base_logits = (current_raw_logits - current_residual).detach()
        bound = float(self.config.prototype_adapter_weight_bound)
        initial_ratio = (previous / bound).clamp(-0.999999, 0.999999)
        unconstrained = nn.Parameter(torch.atanh(initial_ratio))
        optimizer = torch.optim.Adam(
            [unconstrained], lr=self.config.prototype_adapter_fit_lr
        )
        positive = selected_target == 1
        negative = selected_target == 0
        for _ in range(self.config.prototype_adapter_fit_steps):
            optimizer.zero_grad(set_to_none=True)
            weights = bound * torch.tanh(unconstrained)
            residual = (
                (margins * weights.view(1, 3)).sum(dim=1) / denominator
            )
            logits = base_logits + residual
            positive_loss = nn.functional.softplus(-logits[positive]).mean()
            negative_loss = nn.functional.softplus(logits[negative]).mean()
            balanced = 0.5 * (positive_loss + negative_loss)
            hard_count = min(
                self.config.prototype_adapter_fit_hard_negatives,
                int(negative.sum().item()),
            )
            hard_negative = torch.topk(
                logits[negative], k=hard_count
            ).values
            ranking = nn.functional.softplus(
                self.config.prototype_adapter_fit_rank_margin
                - logits[positive].view(-1, 1)
                + hard_negative.view(1, -1)
            ).mean()
            regularization = (weights - previous).pow(2).mean()
            loss = (
                balanced
                + self.config.prototype_adapter_fit_rank_weight * ranking
                + self.config.prototype_adapter_fit_l2 * regularization
            )
            loss.backward()
            optimizer.step()
        fitted = (
            bound * torch.tanh(unconstrained.detach())
        ).cpu().tolist()
        return tuple(float(value) for value in fitted)

    @staticmethod
    def _per_class_guard_log_loss(
        target: Tensor, probability: Tensor
    ) -> Tuple[float, float]:
        probability = probability.clamp(1.0e-7, 1.0 - 1.0e-7)
        target_float = target.to(dtype=probability.dtype)
        losses = nn.functional.binary_cross_entropy(
            probability, target_float, reduction="none"
        )
        values = []
        for class_id in (0, 1):
            mask = target == class_id
            values.append(
                float(losses[mask].mean().item())
                if mask.any().item()
                else float("inf")
            )
        return values[0], values[1]

    def _prototype_trust_region_accepts(
        self,
        before: BinaryMetrics,
        after: BinaryMetrics,
        before_class_loss: Tuple[float, float],
        after_class_loss: Tuple[float, float],
    ) -> bool:
        before_balanced = 0.5 * sum(before_class_loss)
        after_balanced = 0.5 * sum(after_class_loss)
        return (
            after.f1 + 1.0e-12 >= before.f1
            and after.auprc + 1.0e-12 >= before.auprc
            and after.far
            <= before.far
            + self.config.adaptation_guard_max_far_increase
            + 1.0e-12
            and all(
                after_value <= before_value + 1.0e-12
                for before_value, after_value in zip(
                    before_class_loss, after_class_loss
                )
            )
            and after_balanced
            <= before_balanced
            - self.config.adaptation_guard_min_loss_improvement
            - 1.0e-12
        )

    @staticmethod
    def _rng_state() -> Dict[str, Any]:
        return {
            "python": random.getstate(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
        }

    @staticmethod
    def _restore_rng_state(state: Mapping[str, Any]) -> None:
        random.setstate(state["python"])
        torch.set_rng_state(state["torch_cpu"])
        if torch.cuda.is_available() and state["torch_cuda"] is not None:
            torch.cuda.set_rng_state_all(state["torch_cuda"])

    def _forward_timed(
        self,
        phase: PhaseData,
        state: Optional[TGNState],
    ) -> Tuple[GatedProvOutput, float, float]:
        self.model.eval()
        is_cuda = self.device.type == "cuda"
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.no_grad():
            output = self.model(
                phase,
                temporal_state=self._clone_state(state),
                compute_event_logits=False,
            )
            output = self._apply_prototype_adapter(output)
            output = self._apply_temperature(output)
        if is_cuda:
            torch.cuda.synchronize(self.device)
        elapsed = max(time.perf_counter() - start, 1.0e-12)
        peak_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
            if is_cuda
            else 0.0
        )
        return output, elapsed, peak_mb

    def _fit_validation_temperature(
        self, logits: Tensor, target: Tensor
    ) -> Tuple[float, float]:
        if logits.ndim != 1 or target.shape != logits.shape:
            raise ValueError("temperature inputs must be aligned vectors")
        if not logits.numel():
            raise ValueError("temperature fitting requires validation labels")
        target_float = target.to(device=logits.device, dtype=logits.dtype)
        candidates = torch.logspace(
            math.log10(self.config.temperature_min),
            math.log10(self.config.temperature_max),
            steps=self.config.temperature_steps,
            device=logits.device,
            dtype=logits.dtype,
        )
        best = (float("inf"), float("inf"), float("inf"), 1.0, 0.0)
        prevalence = float(target_float.mean().item())
        fit_bias = self.config.temperature_fit_bias and 0.0 < prevalence < 1.0
        with torch.no_grad():
            for candidate in candidates:
                value = float(candidate.item())
                scaled = logits / candidate
                bias = 0.0
                if fit_bias:
                    lower, upper = -30.0, 30.0
                    for _ in range(64):
                        midpoint = 0.5 * (lower + upper)
                        predicted_rate = float(
                            torch.sigmoid(scaled + midpoint).mean().item()
                        )
                        if predicted_rate > prevalence:
                            upper = midpoint
                        else:
                            lower = midpoint
                    bias = 0.5 * (lower + upper)
                loss = float(
                    nn.functional.binary_cross_entropy_with_logits(
                        scaled + bias, target_float
                    ).item()
                )
                key = (
                    loss,
                    abs(math.log(value)),
                    abs(bias),
                    value,
                    bias,
                )
                if key < best:
                    best = key
        return best[3], best[4]

    def _apply_temperature(self, output: GatedProvOutput) -> GatedProvOutput:
        if (
            math.isclose(self.temperature, 1.0, rel_tol=0.0, abs_tol=1.0e-12)
            and math.isclose(
                self.calibration_bias, 0.0, rel_tol=0.0, abs_tol=1.0e-12
            )
        ):
            return output
        logits = output.logits / self.temperature + self.calibration_bias
        return replace(output, logits=logits, probability=torch.sigmoid(logits))

    def _raw_probability(self, output: GatedProvOutput) -> Tensor:
        """Invert the monotonic reporting calibration for guard utilities."""

        raw_logits = (
            output.logits - self.calibration_bias
        ) * self.temperature
        return torch.sigmoid(raw_logits)

    def _apply_prototype_adapter(self, output: GatedProvOutput) -> GatedProvOutput:
        if (
            not self.config.prototype_adapter_enabled
            or self.prototype_memory is None
            or not any(self.prototype_adapter_weights)
        ):
            return output
        residual = self._prototype_adapter_residual(
            output, self.prototype_adapter_weights
        )
        logits = output.logits + residual
        return replace(output, logits=logits, probability=torch.sigmoid(logits))

    @staticmethod
    def _phase_detection_delay(
        phase: PhaseData,
        output: GatedProvOutput,
        target: Tensor,
        label_mask: Tensor,
        threshold: float,
    ) -> Tuple[float, float]:
        """Return miss rate only; phase-batch scores have no first-alert time.

        A whole-phase structural forward can use edges after an attack starts,
        so assigning the phase-end timestamp as an alert time is retrospective
        and must not be reported as online detection delay.
        """

        attack_mask = label_mask & (target == 1)
        attack_count = int(attack_mask.sum().item())
        if attack_count == 0:
            return float("nan"), 0.0
        detected = attack_mask & (output.probability >= threshold)
        detected_count = int(detected.sum().item())
        miss_rate = 1.0 - detected_count / attack_count
        return float("nan"), miss_rate

    def _evaluate(
        self,
        phase: PhaseData,
        state: Optional[TGNState],
        target: Tensor,
        label_mask: Tensor,
        threshold: float,
    ) -> EvaluationResult:
        output, elapsed, peak_mb = self._forward_timed(phase, state)
        metrics = binary_classification_metrics(
            target, output.probability, threshold, label_mask
        )
        delay, miss_rate = self._phase_detection_delay(
            phase, output, target, label_mask, threshold
        )
        return EvaluationResult(
            output=output,
            metrics=metrics,
            elapsed_seconds=elapsed,
            events_per_second=phase.num_events / elapsed,
            gpu_peak_mb=peak_mb,
            detection_delay=delay,
            detection_miss_rate=miss_rate,
        )

    def fit_phase0(
        self,
        train_phase: PhaseData,
        validation_phase: PhaseData,
        anchor_phase: PhaseData,
    ) -> Phase0Result:
        train_phase = train_phase.to(self.device)
        validation_phase = validation_phase.to(self.device)
        anchor_phase = anchor_phase.to(self.device)
        patience = self.config.phase0_early_stopping_patience
        if patience == 0:
            self._train_phase(
                train_phase,
                state=None,
                epochs=self.config.phase0_epochs,
                use_distillation=False,
            )
        else:
            best_score = float("-inf")
            best_model_state = None
            best_optimizer_state = None
            stale_epochs = 0
            for epoch in range(1, self.config.phase0_epochs + 1):
                self._train_phase(
                    train_phase,
                    state=None,
                    epochs=1,
                    use_distillation=False,
                )
                self.model.eval()
                with torch.no_grad():
                    train_output = self.model(
                        train_phase,
                        temporal_state=None,
                        compute_event_logits=False,
                    )
                    validation_output = self.model(
                        validation_phase,
                        temporal_state=train_output.temporal_state,
                        compute_event_logits=False,
                    )
                    validation_metrics = binary_classification_metrics(
                        validation_phase.node_label,
                        validation_output.probability,
                        threshold=0.5,
                        mask=validation_phase.label_mask,
                    )
                score = float(
                    getattr(validation_metrics, self.config.phase0_selection_metric)
                )
                if score > best_score + 1.0e-12:
                    best_score = score
                    best_model_state = copy.deepcopy(self.model.state_dict())
                    best_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
                    stale_epochs = 0
                elif epoch >= self.config.phase0_early_stopping_min_epochs:
                    stale_epochs += 1
                if (
                    epoch >= self.config.phase0_early_stopping_min_epochs
                    and stale_epochs >= patience
                ):
                    break
            if best_model_state is None or best_optimizer_state is None:
                raise RuntimeError("Phase-0 early stopping did not save a model")
            self.model.load_state_dict(best_model_state)
            self.optimizer.load_state_dict(best_optimizer_state)
        return self._finalize_phase0(train_phase, validation_phase, anchor_phase)

    def _finalize_phase0(
        self,
        train_phase: PhaseData,
        validation_phase: PhaseData,
        anchor_phase: PhaseData,
        fixed_threshold: Optional[float] = None,
    ) -> Phase0Result:
        """Build Phase-0 temporal/prototype state from already-trained weights."""

        train_phase = train_phase.to(self.device)
        validation_phase = validation_phase.to(self.device)
        anchor_phase = anchor_phase.to(self.device)
        train_output, _, _ = self._forward_timed(train_phase, None)
        if self.prototype_memory is not None:
            self.prototype_memory.update(
                train_output.view_embeddings,
                train_phase.node_label,
                train_phase.label_mask,
                phase_id=0,
                source="phase0_train",
                view_mask=self._enabled_view_mask(train_phase.num_nodes),
            )
        validation_output, elapsed, peak_mb = self._forward_timed(
            validation_phase, train_output.temporal_state
        )
        if self.config.prototype_adapter_initialize_on_validation:
            self.prototype_adapter_weights = self._select_prototype_adapter_weights(
                validation_output,
                validation_phase.node_label,
                validation_phase.label_mask,
                selection_threshold=0.5,
            )
            validation_output = self._apply_prototype_adapter(validation_output)
        if self.config.temperature_scaling:
            selected = validation_phase.label_mask
            self.temperature, self.calibration_bias = self._fit_validation_temperature(
                validation_output.logits[selected],
                validation_phase.node_label[selected],
            )
            validation_output = self._apply_temperature(validation_output)
        if fixed_threshold is None:
            threshold, validation_metrics = select_validation_threshold(
                validation_phase.node_label[validation_phase.label_mask],
                validation_output.probability[validation_phase.label_mask],
                criterion=self.config.threshold_criterion,
                target_far=self.config.target_far,
                margin_mode=self.config.phase0_threshold_margin_mode,
            )
        else:
            threshold = float(fixed_threshold)
            validation_metrics = binary_classification_metrics(
                validation_phase.node_label,
                validation_output.probability,
                threshold,
                validation_phase.label_mask,
            )
        self.threshold = threshold
        self.initial_threshold = threshold
        validation_delay, validation_miss = self._phase_detection_delay(
            validation_phase,
            validation_output,
            validation_phase.node_label,
            validation_phase.label_mask,
            threshold,
        )
        validation_result = EvaluationResult(
            output=validation_output,
            metrics=validation_metrics,
            elapsed_seconds=elapsed,
            events_per_second=validation_phase.num_events / elapsed,
            gpu_peak_mb=peak_mb,
            detection_delay=validation_delay,
            detection_miss_rate=validation_miss,
        )
        self.anchor_phase = anchor_phase
        self.anchor_start_state = self._clone_state(
            validation_output.temporal_state
        )
        anchor_result = self._evaluate(
            anchor_phase,
            self.anchor_start_state,
            anchor_phase.node_label,
            anchor_phase.label_mask,
            threshold,
        )
        self.initial_anchor_f1 = anchor_result.metrics.f1
        self.online_state = self._clone_state(anchor_result.output.temporal_state)
        self.completed_phase = 0
        return Phase0Result(
            threshold=threshold,
            validation=validation_result,
            anchor=anchor_result,
        )

    def initialize_phase0_from_frozen_checkpoint(
        self,
        path: str,
        train_phase: PhaseData,
        validation_phase: PhaseData,
        anchor_phase: PhaseData,
        expected_input_fingerprint: Optional[Mapping[str, Any]] = None,
        compatible_submodel: bool = False,
    ) -> Phase0Result:
        """Reuse Phase-0 weights from a frozen run and rebuild online state.

        A frozen source is required because its model and optimizer tensors are
        provably unchanged by later evaluation phases. Dataset fingerprint and
        seed checks prevent cross-split or cross-seed initialization.
        """

        payload = torch.load(str(path), map_location="cpu")
        if not isinstance(payload, Mapping):
            raise ValueError("phase-0 initialization checkpoint must be a mapping")
        if int(payload.get("version", -1)) != self.CHECKPOINT_VERSION:
            raise ValueError("unsupported phase-0 initialization checkpoint version")
        source_config = dict(payload["trainer_config"])
        if source_config.get("strategy") != "frozen":
            raise ValueError("phase-0 initialization checkpoint must use frozen strategy")
        if int(source_config.get("seed", -1)) != self.config.seed:
            raise ValueError("phase-0 initialization checkpoint seed mismatch")
        if expected_input_fingerprint is not None:
            context = payload.get("context")
            observed = None if context is None else context.get("input_fingerprint")
            if observed != dict(expected_input_fingerprint):
                raise ValueError("phase-0 initialization input fingerprint mismatch")
        if compatible_submodel:
            source_state = payload["model"]
            target_state = self.model.state_dict()
            missing = [key for key in target_state if key not in source_state]
            mismatched = [
                key
                for key in target_state
                if key in source_state
                and tuple(source_state[key].shape) != tuple(target_state[key].shape)
            ]
            if missing or mismatched:
                raise ValueError(
                    "compatible Phase-0 source does not cover target model; "
                    "missing=%s mismatched=%s" % (missing, mismatched)
                )
            self.model.load_state_dict(
                {key: source_state[key] for key in target_state}, strict=True
            )
        else:
            self.model.load_state_dict(payload["model"])
        self.criterion.load_state_dict(payload["criterion"])
        if not compatible_submodel:
            self.optimizer.load_state_dict(payload["optimizer"])
            for optimizer_state in self.optimizer.state.values():
                for key, value in tuple(optimizer_state.items()):
                    if isinstance(value, Tensor):
                        optimizer_state[key] = value.to(device=self.device)
        self.records.clear()
        self.completed_phase = -1
        result = self._finalize_phase0(
            train_phase,
            validation_phase,
            anchor_phase,
            fixed_threshold=float(payload.get("initial_threshold", payload["threshold"])),
        )
        rng = payload.get("rng")
        if isinstance(rng, Mapping):
            self._restore_rng_state(rng)
        return result

    def initialize_transfer_from_checkpoint(
        self,
        path: str,
        prefixes: Tuple[str, ...] = ("fusion.",),
        strength: float = 1.0,
    ) -> Tuple[str, ...]:
        """Load only dataset-agnostic, shape-compatible model parameters.

        This is an initialization operation, not a training-state restore:
        optimizer state, thresholds, temporal memory, prototypes, records and
        RNG state are deliberately ignored. Phase-0 training must still run on
        the target dataset after this call.
        """

        if not prefixes or any(not prefix for prefix in prefixes):
            raise ValueError("transfer prefixes must be non-empty strings")
        if not 0.0 < strength <= 1.0:
            raise ValueError("transfer strength must be in (0, 1]")
        payload = torch.load(str(path), map_location="cpu")
        if not isinstance(payload, Mapping):
            raise ValueError("transfer checkpoint root must be a mapping")
        source_state = payload.get("model")
        if not isinstance(source_state, Mapping):
            raise ValueError("transfer checkpoint has no model state")
        target_state = self.model.state_dict()
        requested = {
            key: value
            for key, value in target_state.items()
            if key.startswith(prefixes)
        }
        if not requested:
            raise ValueError("transfer prefixes match no target parameters")
        missing = [key for key in requested if key not in source_state]
        mismatched = [
            key
            for key, value in requested.items()
            if key in source_state
            and tuple(source_state[key].shape) != tuple(value.shape)
        ]
        if missing or mismatched:
            raise ValueError(
                "transfer checkpoint does not cover the requested submodel; "
                "missing=%s mismatched=%s" % (missing, mismatched)
            )
        transferred = {}
        for key, target_value in requested.items():
            source_value = source_state[key].to(
                device=target_value.device,
                dtype=target_value.dtype,
            )
            if torch.is_floating_point(target_value):
                transferred[key] = (
                    target_value * (1.0 - strength)
                    + source_value * strength
                )
            else:
                transferred[key] = source_value
        self.model.load_state_dict(transferred, strict=False)
        return tuple(sorted(transferred))

    def _record(
        self,
        phase: int,
        split: str,
        stage: str,
        evaluation: EvaluationResult,
        gain: float = float("nan"),
        forgetting_value: float = float("nan"),
        adaptation_seconds: float = float("nan"),
        gpu_peak_mb: Optional[float] = None,
        end_to_end_events_per_second: float = float("nan"),
        diagnostics: Optional[Mapping[str, float]] = None,
    ) -> PhaseMetrics:
        trainable, total = model_parameter_counts(self.model)
        fusion = evaluation.output.fusion
        nan = float("nan")

        def selected_mean(value: Optional[Tensor], mask: Optional[Tensor] = None) -> float:
            if value is None or value.numel() == 0:
                return nan
            selected = value if mask is None else value[mask.expand_as(value)]
            return float(selected.detach().mean().item()) if selected.numel() else nan

        enabled = torch.tensor(
            [
                self.model.config.use_attribute,
                self.model.config.use_structure,
                self.model.config.use_causal,
            ],
            dtype=torch.bool,
            device=self.device,
        )
        pair_mask = enabled.view(1, 1, 3, 1) & enabled.view(1, 1, 1, 3)
        token_mask = enabled.view(1, 3, 1)
        attention_entropy = nan
        attention_by_view = [nan, nan, nan]
        if fusion.attention is not None and int(fusion.attention.shape[-1]) == 3:
            attention = fusion.attention.detach()
            valid_rows = attention.sum(dim=-1) > 0.0
            if valid_rows.any().item():
                probabilities = attention.clamp_min(torch.finfo(attention.dtype).eps)
                entropy = -(attention * probabilities.log()).sum(dim=-1)
                attention_entropy = float(
                    (entropy[valid_rows] / math.log(3.0)).mean().item()
                )
                for view_index in range(3):
                    attention_by_view[view_index] = float(
                        attention[..., view_index][valid_rows].mean().item()
                    )
        audit = {} if diagnostics is None else dict(diagnostics)
        return PhaseMetrics(
            seed=self.config.seed,
            method=self.config.method,
            strategy=self.config.strategy,
            ablation=self.config.ablation,
            phase=phase,
            split=split,
            pre_or_post=stage,
            precision=evaluation.metrics.precision,
            recall=evaluation.metrics.recall,
            f1=evaluation.metrics.f1,
            mcc=evaluation.metrics.mcc,
            far=evaluation.metrics.far,
            auprc=evaluation.metrics.auprc,
            ece=evaluation.metrics.ece,
            brier=evaluation.metrics.brier,
            nll=evaluation.metrics.nll,
            detection_delay=evaluation.detection_delay,
            detection_miss_rate=evaluation.detection_miss_rate,
            adaptation_gain=gain,
            forgetting=forgetting_value,
            gpu_peak_mb=(
                evaluation.gpu_peak_mb if gpu_peak_mb is None else gpu_peak_mb
            ),
            events_per_second=evaluation.events_per_second,
            end_to_end_events_per_second=end_to_end_events_per_second,
            adaptation_seconds=adaptation_seconds,
            attention_entropy=attention_entropy,
            attention_to_attribute=attention_by_view[0],
            attention_to_structure=attention_by_view[1],
            attention_to_causal=attention_by_view[2],
            input_gate_mean=selected_mean(fusion.input_gate, pair_mask),
            memory_gate_mean=selected_mean(fusion.memory_gate, pair_mask),
            output_gate_mean=selected_mean(fusion.output_gate, pair_mask),
            ffn_input_gate_mean=selected_mean(
                fusion.ffn_input_gate, token_mask
            ),
            ffn_memory_gate_mean=selected_mean(
                fusion.ffn_memory_gate, token_mask
            ),
            ffn_output_gate_mean=selected_mean(
                fusion.ffn_output_gate, token_mask
            ),
            temperature=self.temperature,
            calibration_bias=self.calibration_bias,
            model_update_accepted=float(
                audit.get("model_update_accepted", nan)
            ),
            model_update_scale=float(audit.get("model_update_scale", nan)),
            guard_f1_before=float(audit.get("guard_f1_before", nan)),
            guard_f1_after=float(audit.get("guard_f1_after", nan)),
            guard_loss_before=float(audit.get("guard_loss_before", nan)),
            guard_loss_after=float(audit.get("guard_loss_after", nan)),
            threshold_before=float(audit.get("threshold_before", nan)),
            threshold_candidate=float(audit.get("threshold_candidate", nan)),
            threshold_after=float(audit.get("threshold_after", nan)),
            threshold_update_accepted=float(
                audit.get("threshold_update_accepted", nan)
            ),
            prototype_adapter_weight_before=float(
                audit.get("prototype_adapter_weight_before", nan)
            ),
            prototype_adapter_weight_candidate=float(
                audit.get("prototype_adapter_weight_candidate", nan)
            ),
            prototype_adapter_weight_after=float(
                audit.get("prototype_adapter_weight_after", nan)
            ),
            prototype_adapter_attribute_weight_before=float(
                audit.get("prototype_adapter_attribute_weight_before", nan)
            ),
            prototype_adapter_structure_weight_before=float(
                audit.get("prototype_adapter_structure_weight_before", nan)
            ),
            prototype_adapter_causal_weight_before=float(
                audit.get("prototype_adapter_causal_weight_before", nan)
            ),
            prototype_adapter_attribute_weight_candidate=float(
                audit.get("prototype_adapter_attribute_weight_candidate", nan)
            ),
            prototype_adapter_structure_weight_candidate=float(
                audit.get("prototype_adapter_structure_weight_candidate", nan)
            ),
            prototype_adapter_causal_weight_candidate=float(
                audit.get("prototype_adapter_causal_weight_candidate", nan)
            ),
            prototype_adapter_attribute_weight_after=float(
                audit.get("prototype_adapter_attribute_weight_after", nan)
            ),
            prototype_adapter_structure_weight_after=float(
                audit.get("prototype_adapter_structure_weight_after", nan)
            ),
            prototype_adapter_causal_weight_after=float(
                audit.get("prototype_adapter_causal_weight_after", nan)
            ),
            prototype_adapter_update_accepted=float(
                audit.get("prototype_adapter_update_accepted", nan)
            ),
            prototype_adapter_shrink=float(
                audit.get("prototype_adapter_shrink", nan)
            ),
            prototype_adapter_guard_f1_before=float(
                audit.get("prototype_adapter_guard_f1_before", nan)
            ),
            prototype_adapter_guard_f1_after=float(
                audit.get("prototype_adapter_guard_f1_after", nan)
            ),
            prototype_adapter_guard_auprc_before=float(
                audit.get("prototype_adapter_guard_auprc_before", nan)
            ),
            prototype_adapter_guard_auprc_after=float(
                audit.get("prototype_adapter_guard_auprc_after", nan)
            ),
            prototype_adapter_guard_loss_before=float(
                audit.get("prototype_adapter_guard_loss_before", nan)
            ),
            prototype_adapter_guard_loss_after=float(
                audit.get("prototype_adapter_guard_loss_after", nan)
            ),
            prototype_adapter_anchor_f1_before=float(
                audit.get("prototype_adapter_anchor_f1_before", nan)
            ),
            prototype_adapter_anchor_f1_after=float(
                audit.get("prototype_adapter_anchor_f1_after", nan)
            ),
            trainable_parameters=trainable,
            total_parameters=total,
        )

    def run_continual_phase(self, phase: PhaseData) -> ContinualPhaseResult:
        if (
            self.threshold is None
            or self.initial_threshold is None
            or self.anchor_phase is None
            or self.initial_anchor_f1 is None
        ):
            raise RuntimeError("fit_phase0 must be called before continual phases")
        if phase.phase_id <= self.completed_phase:
            raise ValueError("continual phases must advance beyond completed_phase")
        phase = phase.to(self.device)
        is_cuda = self.device.type == "cuda"
        if is_cuda:
            torch.cuda.synchronize(self.device)
        phase_wall_start = time.perf_counter()
        phase_start = self._clone_state(self.online_state)
        pre = self._evaluate(
            phase,
            phase_start,
            phase.eval_node_label,
            phase.eval_label_mask,
            self.threshold,
        )
        diagnostics: Dict[str, float] = {
            "threshold_before": float(self.threshold),
            "threshold_after": float(self.threshold),
            "prototype_adapter_weight_before": self.prototype_adapter_weight,
            "prototype_adapter_weight_after": self.prototype_adapter_weight,
            "prototype_adapter_attribute_weight_before": self.prototype_adapter_weights[0],
            "prototype_adapter_structure_weight_before": self.prototype_adapter_weights[1],
            "prototype_adapter_causal_weight_before": self.prototype_adapter_weights[2],
            "prototype_adapter_attribute_weight_after": self.prototype_adapter_weights[0],
            "prototype_adapter_structure_weight_after": self.prototype_adapter_weights[1],
            "prototype_adapter_causal_weight_after": self.prototype_adapter_weights[2],
        }

        adaptation_phase = select_phase_events(phase, phase.adapt_event_mask)
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        adaptation_train_phase, adaptation_guard_mask = (
            (None, None)
            if adaptation_phase is None
            else self._split_adaptation_guard(adaptation_phase)
        )
        model_snapshot = None
        optimizer_snapshot = None
        rng_snapshot = None
        guard_before = None
        self._use_adaptation_learning_rates()
        if adaptation_guard_mask is not None:
            guard_before = self._evaluate(
                adaptation_phase,
                phase_start,
                adaptation_phase.node_label,
                adaptation_guard_mask,
                self.threshold,
            )
            model_snapshot = {
                name: value.detach().clone()
                for name, value in self.model.state_dict().items()
            }
            optimizer_snapshot = copy.deepcopy(self.optimizer.state_dict())
            rng_snapshot = self._rng_state()
            diagnostics["guard_f1_before"] = guard_before.metrics.f1
            guard_before_raw_probability = self._raw_probability(
                guard_before.output
            )
            diagnostics["guard_loss_before"] = self._balanced_guard_log_loss(
                adaptation_phase.node_label[adaptation_guard_mask],
                guard_before_raw_probability[adaptation_guard_mask],
            )
        adaptation_optimization_phase = adaptation_train_phase
        if (
            self.config.adaptation_use_full_unlabeled_phase
            and adaptation_train_phase is not None
        ):
            adaptation_optimization_phase = self._full_unlabeled_adaptation_phase(
                phase, adaptation_train_phase
            )
        adaptation_event_target = None
        adaptation_event_mask = None
        if (
            self.config.adaptation_event_supervision
            and adaptation_optimization_phase is not None
        ):
            (
                adaptation_event_target,
                adaptation_event_mask,
            ) = self._adaptation_event_auxiliary_supervision(
                adaptation_optimization_phase
            )
            diagnostics["event_auxiliary_events"] = float(
                adaptation_event_mask.sum().item()
            )
            diagnostics["event_auxiliary_positive_events"] = float(
                adaptation_event_target[adaptation_event_mask].sum().item()
            )
        if (
            self.config.strategy != "frozen"
            and self.config.adaptation_update_mode == "network"
            and adaptation_optimization_phase is not None
            and adaptation_optimization_phase.label_mask.any().item()
        ):
            diagnostics["model_update_accepted"] = 1.0
            self._train_phase(
                adaptation_optimization_phase,
                phase_start,
                epochs=self.config.adaptation_epochs,
                use_distillation=self.config.strategy == "prototype_distill",
                event_label_mask_override=adaptation_event_mask,
                event_target_override=adaptation_event_target,
            )
            if adaptation_guard_mask is not None and guard_before is not None:
                candidate_snapshot = {
                    name: value.detach().clone()
                    for name, value in self.model.state_dict().items()
                }
                guard_after = self._evaluate(
                    adaptation_phase,
                    phase_start,
                    adaptation_phase.node_label,
                    adaptation_guard_mask,
                    self.threshold,
                )
                diagnostics["guard_f1_after"] = guard_after.metrics.f1
                guard_after_raw_probability = self._raw_probability(
                    guard_after.output
                )
                guard_loss_after = self._balanced_guard_log_loss(
                    adaptation_phase.node_label[adaptation_guard_mask],
                    guard_after_raw_probability[adaptation_guard_mask],
                )
                diagnostics["guard_loss_after"] = guard_loss_after
                strictly_accepted = self._guard_accepts(
                    guard_before.metrics,
                    guard_after.metrics,
                    adaptation_phase.node_label[adaptation_guard_mask],
                    guard_before_raw_probability[adaptation_guard_mask],
                    guard_after_raw_probability[adaptation_guard_mask],
                )
                accepted_scale = 1.0 if strictly_accepted else None
                guard_positive_count = int(
                    (
                        adaptation_phase.node_label[adaptation_guard_mask]
                        == 1
                    ).sum().item()
                )
                degenerate_guard = (
                    guard_positive_count < 2
                    or (
                        guard_before.metrics.f1 == 0.0
                        and guard_after.metrics.f1 == 0.0
                    )
                )
                if (
                    accepted_scale is None
                    and self.config.adaptation_backtracking_enabled
                    and degenerate_guard
                ):
                    if model_snapshot is None or optimizer_snapshot is None:
                        raise RuntimeError("backtracking snapshot is incomplete")
                    guard_loss_before = float(diagnostics["guard_loss_before"])
                    for scale in self.config.adaptation_backtracking_scales:
                        if math.isclose(scale, 1.0):
                            self.model.load_state_dict(candidate_snapshot)
                        else:
                            self._load_interpolated_parameter_state(
                                model_snapshot, candidate_snapshot, scale
                            )
                        trial = self._evaluate(
                            adaptation_phase,
                            phase_start,
                            adaptation_phase.node_label,
                            adaptation_guard_mask,
                            self.threshold,
                        )
                        trial_probability = self._raw_probability(trial.output)
                        trial_loss = self._balanced_guard_log_loss(
                            adaptation_phase.node_label[adaptation_guard_mask],
                            trial_probability[adaptation_guard_mask],
                        )
                        if self._backtracking_guard_accepts(
                            guard_before.metrics,
                            trial.metrics,
                            guard_loss_before,
                            trial_loss,
                        ):
                            accepted_scale = float(scale)
                            guard_after = trial
                            guard_loss_after = trial_loss
                            diagnostics["guard_f1_after"] = trial.metrics.f1
                            diagnostics["guard_loss_after"] = trial_loss
                            if scale < 1.0:
                                self.optimizer.load_state_dict(
                                    optimizer_snapshot
                                )
                            break
                if accepted_scale is None:
                    if (
                        model_snapshot is None
                        or optimizer_snapshot is None
                        or rng_snapshot is None
                    ):
                        raise RuntimeError("safe adaptation snapshot is incomplete")
                    self.model.load_state_dict(model_snapshot)
                    self.optimizer.load_state_dict(optimizer_snapshot)
                    self._restore_rng_state(rng_snapshot)
                    diagnostics["model_update_accepted"] = 0.0
                else:
                    diagnostics["model_update_accepted"] = 1.0
                    diagnostics["model_update_scale"] = accepted_scale
        if is_cuda:
            torch.cuda.synchronize(self.device)
        adaptation_seconds = time.perf_counter() - start
        adaptation_peak_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
            if is_cuda
            else 0.0
        )

        adaptation_output = None
        adaptation_output_peak_mb = 0.0
        prototype_adapter_handled = False
        if (
            self.config.prototype_adapter_enabled
            and self.prototype_memory is not None
            and self.config.strategy == "prototype_distill"
            and adaptation_phase is not None
            and adaptation_train_phase is not None
            and adaptation_train_phase.label_mask.any().item()
            and adaptation_guard_mask is not None
        ):
            prototype_adapter_handled = True
            memory_snapshot = copy.deepcopy(self.prototype_memory.state_dict())
            weight_snapshot = self.prototype_adapter_weights
            adapter_guard_before = self._evaluate(
                adaptation_phase,
                phase_start,
                adaptation_phase.node_label,
                adaptation_guard_mask,
                self.threshold,
            )
            adapter_train_output, _, adapter_train_peak = self._forward_timed(
                adaptation_phase, phase_start
            )
            self.prototype_memory.update(
                adapter_train_output.view_embeddings,
                adaptation_phase.node_label,
                adaptation_train_phase.label_mask,
                phase_id=phase.phase_id,
                source="adaptation",
                view_mask=adapter_train_output.view_mask,
            )
            candidate_output, _, candidate_peak = self._forward_timed(
                adaptation_phase, phase_start
            )
            adapter_guard_target = adaptation_phase.node_label[
                adaptation_guard_mask
            ]
            adapter_guard_before_probability = self._raw_probability(
                adapter_guard_before.output
            )[adaptation_guard_mask]
            adapter_guard_loss_before = self._balanced_guard_log_loss(
                adapter_guard_target, adapter_guard_before_probability
            )
            if self.config.prototype_adapter_optimizer == "trust_region":
                candidate_weights = self._fit_prototype_adapter_weights(
                    candidate_output,
                    adaptation_phase.node_label,
                    adaptation_train_phase.label_mask,
                )
                before_class_loss = self._per_class_guard_log_loss(
                    adapter_guard_target, adapter_guard_before_probability
                )
                feasible = []
                for shrink in self.config.prototype_adapter_shrink_grid:
                    trial_weights = tuple(
                        previous + float(shrink) * (candidate - previous)
                        for previous, candidate in zip(
                            weight_snapshot, candidate_weights
                        )
                    )
                    self.prototype_adapter_weights = trial_weights
                    trial_guard = self._evaluate(
                        adaptation_phase,
                        phase_start,
                        adaptation_phase.node_label,
                        adaptation_guard_mask,
                        self.threshold,
                    )
                    trial_probability = self._raw_probability(
                        trial_guard.output
                    )[adaptation_guard_mask]
                    trial_class_loss = self._per_class_guard_log_loss(
                        adapter_guard_target, trial_probability
                    )
                    if self._prototype_trust_region_accepts(
                        adapter_guard_before.metrics,
                        trial_guard.metrics,
                        before_class_loss,
                        trial_class_loss,
                    ):
                        feasible.append(
                            (
                                0.5 * sum(trial_class_loss),
                                float(shrink),
                                trial_weights,
                                trial_guard,
                                trial_probability,
                            )
                        )
                adapter_accepted = bool(feasible)
                if adapter_accepted:
                    (
                        _,
                        selected_shrink,
                        selected_weights,
                        adapter_guard_after,
                        adapter_guard_after_probability,
                    ) = min(feasible, key=lambda item: (item[0], item[1]))
                    self.prototype_adapter_weights = selected_weights
                    diagnostics["prototype_adapter_shrink"] = selected_shrink
                else:
                    self.prototype_adapter_weights = candidate_weights
                    adapter_guard_after = self._evaluate(
                        adaptation_phase,
                        phase_start,
                        adaptation_phase.node_label,
                        adaptation_guard_mask,
                        self.threshold,
                    )
                    adapter_guard_after_probability = self._raw_probability(
                        adapter_guard_after.output
                    )[adaptation_guard_mask]
                adapter_guard_loss_after = self._balanced_guard_log_loss(
                    adapter_guard_target, adapter_guard_after_probability
                )
            else:
                candidate_weights = self._select_prototype_adapter_weights(
                    candidate_output,
                    adaptation_phase.node_label,
                    adaptation_train_phase.label_mask,
                )
                self.prototype_adapter_weights = candidate_weights
                adapter_guard_after = self._evaluate(
                    adaptation_phase,
                    phase_start,
                    adaptation_phase.node_label,
                    adaptation_guard_mask,
                    self.threshold,
                )
                guard_strictly_improved = (
                    adapter_guard_after.metrics.f1 + 1.0e-12
                    >= adapter_guard_before.metrics.f1
                    + max(self.config.adaptation_guard_min_f1_gain, 1.0e-12)
                )
                guard_remained_saturated = (
                    self.config.prototype_adapter_allow_saturated_guard
                    and adapter_guard_before.metrics.f1 >= 1.0 - 1.0e-12
                    and adapter_guard_after.metrics.f1 >= 1.0 - 1.0e-12
                )
                adapter_guard_after_probability = self._raw_probability(
                    adapter_guard_after.output
                )[adaptation_guard_mask]
                adapter_guard_loss_after = self._balanced_guard_log_loss(
                    adapter_guard_target, adapter_guard_after_probability
                )
                if self.config.prototype_adapter_guard_metric == "hybrid":
                    guard_f1_safe = (
                        adapter_guard_after.metrics.f1 + 1.0e-12
                        >= adapter_guard_before.metrics.f1
                    )
                    guard_continuous_improved = (
                        adapter_guard_after.metrics.auprc
                        >= adapter_guard_before.metrics.auprc + 1.0e-12
                        or adapter_guard_loss_after
                        <= adapter_guard_loss_before
                        - self.config.adaptation_guard_min_loss_improvement
                        - 1.0e-12
                    )
                    guard_utility_accepted = (
                        guard_f1_safe and guard_continuous_improved
                    )
                else:
                    guard_utility_accepted = (
                        guard_strictly_improved or guard_remained_saturated
                    )
                adapter_accepted = (
                    guard_utility_accepted
                    and adapter_guard_after.metrics.far
                    <= adapter_guard_before.metrics.far
                    + self.config.adaptation_guard_max_far_increase
                    + 1.0e-12
                )
            diagnostics.update(
                {
                    "prototype_adapter_weight_candidate": sum(candidate_weights) / 3.0,
                    "prototype_adapter_attribute_weight_candidate": candidate_weights[0],
                    "prototype_adapter_structure_weight_candidate": candidate_weights[1],
                    "prototype_adapter_causal_weight_candidate": candidate_weights[2],
                    "prototype_adapter_update_accepted": float(adapter_accepted),
                    "prototype_adapter_guard_f1_before": adapter_guard_before.metrics.f1,
                    "prototype_adapter_guard_f1_after": adapter_guard_after.metrics.f1,
                    "prototype_adapter_guard_auprc_before": adapter_guard_before.metrics.auprc,
                    "prototype_adapter_guard_auprc_after": adapter_guard_after.metrics.auprc,
                    "prototype_adapter_guard_loss_before": adapter_guard_loss_before,
                    "prototype_adapter_guard_loss_after": adapter_guard_loss_after,
                }
            )
            if not adapter_accepted:
                self.prototype_memory.load_state_dict(memory_snapshot)
                self.prototype_adapter_weights = weight_snapshot
            diagnostics["prototype_adapter_weight_after"] = (
                self.prototype_adapter_weight
            )
            diagnostics["prototype_adapter_attribute_weight_after"] = self.prototype_adapter_weights[0]
            diagnostics["prototype_adapter_structure_weight_after"] = self.prototype_adapter_weights[1]
            diagnostics["prototype_adapter_causal_weight_after"] = self.prototype_adapter_weights[2]
            adaptation_output = None
            adaptation_output_peak_mb = max(
                adaptation_output_peak_mb,
                adapter_train_peak,
                candidate_peak,
                adapter_guard_before.gpu_peak_mb,
                adapter_guard_after.gpu_peak_mb,
            )

        # Threshold fitting must observe the final accepted model and prototype
        # state.  Performing it before the prototype commit misses score-ranking
        # changes introduced by online memory updates.
        if (
            self.config.recalibrate_threshold_on_adaptation
            and self.config.strategy != "frozen"
            and adaptation_phase is not None
            and adaptation_phase.label_mask.any().item()
        ):
            (
                adaptation_output,
                _,
                threshold_output_peak_mb,
            ) = self._forward_timed(adaptation_phase, phase_start)
            adaptation_output_peak_mb = max(
                adaptation_output_peak_mb, threshold_output_peak_mb
            )
            # Safe adaptation keeps guard labels out of threshold fitting just as
            # it keeps them out of gradient updates.
            visible = (
                adaptation_train_phase.label_mask
                if adaptation_train_phase is not None
                else adaptation_phase.label_mask
            )
            visible_target = adaptation_phase.node_label[visible]
            positive_count = int((visible_target == 1).sum().item())
            negative_count = int((visible_target == 0).sum().item())
            if (
                positive_count >= self.config.threshold_min_positives
                and negative_count > 0
            ):
                candidate_threshold, _ = select_validation_threshold(
                    visible_target,
                    adaptation_output.probability[visible],
                    criterion=self.config.adaptation_threshold_criterion,
                    target_far=self.config.adaptation_target_far,
                )
                diagnostics["threshold_candidate"] = float(candidate_threshold)
                old_threshold = self.threshold
                proposed_threshold = (
                    self.config.threshold_ema * self.threshold
                    + (1.0 - self.config.threshold_ema) * candidate_threshold
                )
                threshold_delta = max(
                    -self.config.threshold_max_step,
                    min(
                        self.config.threshold_max_step,
                        proposed_threshold - old_threshold,
                    ),
                )
                proposed_threshold = old_threshold + threshold_delta
                threshold_accepted = True
                if adaptation_guard_mask is not None:
                    guard_before_threshold = binary_classification_metrics(
                        adaptation_phase.node_label,
                        adaptation_output.probability,
                        old_threshold,
                        adaptation_guard_mask,
                    )
                    guard_after_threshold = binary_classification_metrics(
                        adaptation_phase.node_label,
                        adaptation_output.probability,
                        proposed_threshold,
                        adaptation_guard_mask,
                    )
                    threshold_accepted = self._threshold_guard_accepts(
                        guard_before_threshold, guard_after_threshold
                    )
                diagnostics["threshold_update_accepted"] = float(
                    threshold_accepted
                )
                if threshold_accepted:
                    self.threshold = proposed_threshold
                diagnostics["threshold_after"] = float(self.threshold)

        if is_cuda:
            torch.cuda.synchronize(self.device)
            adaptation_peak_mb = max(
                adaptation_peak_mb,
                torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0),
            )
        adaptation_seconds = time.perf_counter() - start

        post = self._evaluate(
            phase,
            phase_start,
            phase.eval_node_label,
            phase.eval_label_mask,
            self.threshold,
        )
        self.online_state = self._clone_state(post.output.temporal_state)

        anchor = self._evaluate(
            self.anchor_phase,
            self.anchor_start_state,
            self.anchor_phase.node_label,
            self.anchor_phase.label_mask,
            self.initial_threshold,
        )
        gain = adaptation_gain(pre.metrics.f1, post.metrics.f1)
        forgetting_value = forgetting(
            self.initial_anchor_f1, anchor.metrics.f1
        )

        if adaptation_phase is not None:
            if adaptation_output is None:
                adaptation_output, _, adaptation_output_peak_mb = self._forward_timed(
                    adaptation_phase, phase_start
                )
            if (
                self.prototype_memory is not None
                and self.config.strategy == "prototype_distill"
                and not self.config.prototype_adapter_enabled
            ):
                self.prototype_memory.update(
                    adaptation_output.view_embeddings,
                    adaptation_phase.node_label,
                    (
                        adaptation_train_phase.label_mask
                        if adaptation_train_phase is not None
                        else adaptation_phase.label_mask
                    ),
                    phase_id=phase.phase_id,
                    source="adaptation",
                    view_mask=self._enabled_view_mask(adaptation_phase.num_nodes),
                )
            if self.replay_buffer is not None:
                self.replay_buffer.add(adaptation_phase)

        if is_cuda:
            torch.cuda.synchronize(self.device)
        phase_elapsed = max(time.perf_counter() - phase_wall_start, 1.0e-12)
        end_to_end_events_per_second = phase.num_events / phase_elapsed
        phase_peak_mb = max(
            pre.gpu_peak_mb,
            adaptation_peak_mb,
            post.gpu_peak_mb,
            anchor.gpu_peak_mb,
            adaptation_output_peak_mb,
        )

        pre_record = self._record(
            phase.phase_id, "evaluation", "pre_update", pre
        )
        post_record = self._record(
            phase.phase_id,
            "evaluation",
            "post_update",
            post,
            gain=gain,
            forgetting_value=forgetting_value,
            adaptation_seconds=adaptation_seconds,
            gpu_peak_mb=phase_peak_mb,
            end_to_end_events_per_second=end_to_end_events_per_second,
            diagnostics=diagnostics,
        )
        anchor_record = self._record(
            phase.phase_id,
            "phase0_anchor",
            "anchor",
            anchor,
            forgetting_value=forgetting_value,
        )
        self.records.extend((pre_record, post_record, anchor_record))
        self.completed_phase = phase.phase_id
        return ContinualPhaseResult(
            phase_id=phase.phase_id,
            pre_update=pre,
            post_update=post,
            anchor=anchor,
            adaptation_gain=gain,
            forgetting=forgetting_value,
            adaptation_seconds=adaptation_seconds,
            end_to_end_events_per_second=end_to_end_events_per_second,
            gpu_peak_mb=phase_peak_mb,
            records=(pre_record, post_record, anchor_record),
        )

    @staticmethod
    def _state_to_cpu(state: Optional[TGNState]) -> Optional[Dict[str, Tensor]]:
        if state is None:
            return None
        return {
            "memory": state.memory.detach().to(device="cpu"),
            "last_update": state.last_update.detach().to(device="cpu"),
        }

    def _state_from_checkpoint(
        self, state: Optional[Mapping[str, Tensor]]
    ) -> Optional[TGNState]:
        if state is None:
            return None
        return TGNState(
            memory=state["memory"].to(device=self.device),
            last_update=state["last_update"].to(device=self.device),
        )

    @staticmethod
    def _anchor_signature(phase: PhaseData) -> Dict[str, Any]:
        return {
            "phase_id": phase.phase_id,
            "num_events": phase.num_events,
            "global_node_ids": phase.global_node_ids.detach().to(device="cpu"),
            "original_event_id": phase.original_event_id.detach().to(device="cpu"),
        }

    @staticmethod
    def _validate_anchor_signature(
        phase: PhaseData, signature: Mapping[str, Any]
    ) -> None:
        current = ContinualTrainer._anchor_signature(phase)
        if (
            current["phase_id"] != int(signature["phase_id"])
            or current["num_events"] != int(signature["num_events"])
            or not torch.equal(
                current["global_node_ids"], signature["global_node_ids"]
            )
            or not torch.equal(
                current["original_event_id"], signature["original_event_id"]
            )
        ):
            raise ValueError("checkpoint phase-0 anchor does not match input data")

    def checkpoint_state(
        self, context: Optional[Mapping[str, Any]] = None
    ) -> Dict[str, Any]:
        if self.completed_phase < 0 or self.anchor_phase is None:
            raise RuntimeError("fit_phase0 must complete before checkpointing")
        return {
            "version": self.CHECKPOINT_VERSION,
            "context": None if context is None else dict(context),
            "trainer_config": asdict(self.config),
            "completed_phase": self.completed_phase,
            "model": self.model.state_dict(),
            "criterion": self.criterion.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "threshold": self.threshold,
            "initial_threshold": self.initial_threshold,
            "temperature": self.temperature,
            "calibration_bias": self.calibration_bias,
            "online_state": self._state_to_cpu(self.online_state),
            "anchor_start_state": self._state_to_cpu(self.anchor_start_state),
            "initial_anchor_f1": self.initial_anchor_f1,
            "anchor_signature": self._anchor_signature(self.anchor_phase),
            "prototype_memory": (
                None
                if self.prototype_memory is None
                else self.prototype_memory.state_dict()
            ),
            "prototype_adapter_weight": self.prototype_adapter_weight,
            "prototype_adapter_weights": self.prototype_adapter_weights,
            "replay_buffer": (
                None
                if self.replay_buffer is None
                else self.replay_buffer.checkpoint_state()
            ),
            "records": [asdict(record) for record in self.records],
            "rng": {
                "python": random.getstate(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": (
                    torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None
                ),
            },
        }

    def save_checkpoint(
        self,
        path: str,
        context: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Atomically persist a checkpoint after a fully completed phase."""

        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
        try:
            torch.save(self.checkpoint_state(context=context), str(temporary_path))
            os.replace(str(temporary_path), str(checkpoint_path))
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def load_checkpoint(
        self,
        path: str,
        anchor_phase: PhaseData,
        expected_context: Optional[Mapping[str, Any]] = None,
    ) -> int:
        """Restore training state and return the last fully completed phase."""

        payload = torch.load(str(path), map_location="cpu")
        if not isinstance(payload, Mapping):
            raise ValueError("checkpoint root must be a mapping")
        if int(payload.get("version", -1)) != self.CHECKPOINT_VERSION:
            raise ValueError("unsupported checkpoint version")
        if expected_context is not None and payload.get("context") != dict(
            expected_context
        ):
            raise ValueError("checkpoint context does not match current run")
        stored_trainer_config = dict(payload["trainer_config"])
        legacy_defaults = {
            "phase0_threshold_margin_mode": "none",
            "recalibrate_threshold_on_adaptation": False,
            "threshold_ema": 0.8,
            "threshold_min_positives": 2,
            "adaptation_threshold_criterion": "max_f1",
            "adaptation_target_far": None,
            "threshold_max_step": 1.0,
            "threshold_guard_min_f1_gain": 0.0,
            "temperature_scaling": False,
            "temperature_min": 0.25,
            "temperature_max": 20.0,
            "temperature_steps": 81,
            "temperature_fit_bias": False,
            "prototype_adapter_enabled": False,
            "prototype_adapter_allow_saturated_guard": False,
            "prototype_adapter_selection_metric": "f1",
            "prototype_adapter_guard_metric": "f1",
            "prototype_adapter_viewwise": False,
            "prototype_adapter_initialize_on_validation": False,
            "adaptation_update_mode": "network",
            "prototype_adapter_optimizer": "grid",
            "prototype_adapter_fit_steps": 25,
            "prototype_adapter_fit_lr": 0.05,
            "prototype_adapter_fit_l2": 1.0,
            "prototype_adapter_fit_rank_weight": 0.1,
            "prototype_adapter_fit_rank_margin": 0.2,
            "prototype_adapter_fit_hard_negatives": 64,
            "prototype_adapter_weight_bound": 4.0,
            "prototype_adapter_shrink_grid": (0.125, 0.25, 0.5, 1.0),
            "prototype_adapter_weight_grid": (0.0, 1.0, 2.0, 4.0, 8.0, 16.0),
            "adaptation_fast_lr": None,
            "safe_adaptation": False,
            "adaptation_guard_ratio": 0.25,
            "adaptation_guard_min_per_class": 1,
            "adaptation_guard_min_f1_gain": 0.0,
            "adaptation_guard_min_loss_improvement": 0.0,
            "adaptation_guard_max_far_increase": 0.0,
            "adaptation_backtracking_enabled": False,
            "adaptation_backtracking_scales": (0.125, 0.25, 0.5, 1.0),
            "adaptation_backtracking_min_relative_loss_improvement": 0.01,
            "adaptation_event_supervision": False,
            "adaptation_use_full_unlabeled_phase": False,
        }
        for key, value in legacy_defaults.items():
            stored_trainer_config.setdefault(key, value)
        if stored_trainer_config != asdict(self.config):
            raise ValueError("checkpoint trainer configuration does not match")
        anchor_phase = anchor_phase.to(self.device)
        self._validate_anchor_signature(anchor_phase, payload["anchor_signature"])
        self.model.load_state_dict(payload["model"])
        self.criterion.load_state_dict(payload["criterion"])
        self.optimizer.load_state_dict(payload["optimizer"])
        for optimizer_state in self.optimizer.state.values():
            for key, value in tuple(optimizer_state.items()):
                if isinstance(value, Tensor):
                    optimizer_state[key] = value.to(device=self.device)
        self.threshold = float(payload["threshold"])
        self.initial_threshold = float(
            payload.get("initial_threshold", payload["threshold"])
        )
        self.temperature = float(payload.get("temperature", 1.0))
        self.calibration_bias = float(payload.get("calibration_bias", 0.0))
        self.online_state = self._state_from_checkpoint(payload["online_state"])
        self.anchor_start_state = self._state_from_checkpoint(
            payload["anchor_start_state"]
        )
        self.initial_anchor_f1 = float(payload["initial_anchor_f1"])
        self.anchor_phase = anchor_phase
        prototype_state = payload["prototype_memory"]
        if (prototype_state is None) != (self.prototype_memory is None):
            raise ValueError("checkpoint prototype strategy does not match trainer")
        if self.prototype_memory is not None:
            self.prototype_memory.load_state_dict(prototype_state)
        stored_weights = payload.get("prototype_adapter_weights")
        if stored_weights is None:
            self.prototype_adapter_weight = float(
                payload.get("prototype_adapter_weight", 0.0)
            )
        else:
            if len(stored_weights) != 3:
                raise ValueError("prototype adapter checkpoint must contain three weights")
            self.prototype_adapter_weights = tuple(float(value) for value in stored_weights)
        replay_state = payload["replay_buffer"]
        if (replay_state is None) != (self.replay_buffer is None):
            raise ValueError("checkpoint replay strategy does not match trainer")
        if self.replay_buffer is not None:
            self.replay_buffer.load_checkpoint_state(replay_state)
        self.records = [PhaseMetrics(**record) for record in payload["records"]]
        self.completed_phase = int(payload["completed_phase"])
        rng = payload["rng"]
        random.setstate(rng["python"])
        torch.set_rng_state(rng["torch_cpu"])
        if torch.cuda.is_available() and rng["torch_cuda"] is not None:
            torch.cuda.set_rng_state_all(rng["torch_cuda"])
        return self.completed_phase
