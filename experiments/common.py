"""Shared configuration, data, and execution helpers for GatedProv studies."""

from __future__ import annotations

import copy
import csv
import importlib.metadata
import json
import math
import os
import platform
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import torch
import yaml

from continual import (
    ContinualTrainer,
    ContinualTrainerConfig,
    PhaseMetrics,
    PrototypeMemory,
    PrototypeMemoryConfig,
    aggregate_continual_summaries,
    aggregate_seed_metrics,
    continual_summary,
    save_aggregate_metrics_csv,
    save_phase_metrics_csv,
)
from data import (
    AttributeTokenizer,
    AuditEventParser,
    PhaseData,
    TemporalSplitConfig,
    build_phases,
    event_schema_from_mapping,
    fingerprint_file,
    fingerprint_identity,
    fingerprint_mapping,
    iter_raw_event_phases,
    select_phase_events,
    tensorize_phase,
)
from models import (
    AttributeEncoderConfig,
    CausalTGNConfig,
    GatedFusionConfig,
    GatedProv,
    GatedProvConfig,
    GatedProvLoss,
    GatedProvLossConfig,
    StructuralEncoderConfig,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "gatedprov.yaml"


@dataclass(frozen=True)
class ExperimentData:
    parser: AuditEventParser
    phase0_train: PhaseData
    phase0_validation: PhaseData
    phase0_anchor: PhaseData
    continual_phases: Tuple[PhaseData, ...]
    input_fingerprint: Mapping[str, Any]
    continual_phase_factory: Optional[Callable[[], Iterator[PhaseData]]] = None

    @property
    def is_streaming(self) -> bool:
        return self.continual_phase_factory is not None

    def iter_continual_phases(self) -> Iterator[PhaseData]:
        if self.continual_phase_factory is not None:
            return self.continual_phase_factory()
        return iter(self.continual_phases)


@dataclass(frozen=True)
class RunArtifacts:
    records: Tuple[PhaseMetrics, ...]
    threshold: float


def checkpoint_input_context(
    data: ExperimentData, config: Mapping[str, Any]
) -> Dict[str, Any]:
    """Bind resume state to stable input content and resolved model protocol."""

    return {
        "input_fingerprint": fingerprint_identity(data.input_fingerprint),
        "config_fingerprint": fingerprint_mapping(config, kind="config"),
    }


def runtime_environment() -> Dict[str, Any]:
    """Capture the software and accelerator identity behind reported results."""

    def package_version(distribution: str) -> Optional[str]:
        try:
            return importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            return None

    cuda_available = torch.cuda.is_available()
    gpu_names = (
        [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
        if cuda_available
        else []
    )
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": str(Path(sys.executable).resolve()),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "torch_geometric": package_version("torch-geometric"),
        "pyyaml": package_version("PyYAML"),
        "cuda_available": cuda_available,
        "cuda_runtime": torch.version.cuda,
        "cudnn": (
            torch.backends.cudnn.version()
            if torch.backends.cudnn.is_available()
            else None
        ),
        "gpu_count": torch.cuda.device_count() if cuda_available else 0,
        "gpu_names": gpu_names,
    }


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    config_path = DEFAULT_CONFIG_PATH if path is None else Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError("configuration root must be a mapping")
    return value


REQUIRED_FUSION_BASELINES = {
    "static_stgan",
    "average",
    "post_softmax_scalar_gate",
    "gatedprov",
}
REQUIRED_CONTINUAL_STRATEGIES = {
    "naive_sequential_ft",
    "experience_replay",
    "prototype_distill",
}
REQUIRED_ABLATIONS = {
    "full",
    "no_attribute",
    "no_structure",
    "no_causal",
    "no_input_gate",
    "no_memory_gate",
    "output_gate_one",
    "no_adaptive_feedforward",
    "no_prototype_distillation",
}


def validate_experiment_config(
    config: Mapping[str, Any], formal: bool = True
) -> None:
    """Fail early on protocol settings that would invalidate comparisons."""

    project = config["project"]
    seeds = [int(seed) for seed in project["seeds"]]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("project.seeds must contain unique values")
    synthetic = bool(config["data"].get("synthetic", {}).get("enabled", False))
    if formal and synthetic:
        raise ValueError("formal experiments cannot use synthetic smoke data")

    split = config["split"]
    adaptation_ratio = float(split["adaptation_label_ratio"])
    if not 0.0 < adaptation_ratio < 1.0:
        raise ValueError("adaptation_label_ratio must be strictly between 0 and 1")
    phase0 = split["phase0"]
    train_ratio = float(phase0["train_ratio"])
    validation_ratio = float(phase0["validation_ratio"])
    if train_ratio <= 0.0 or validation_ratio <= 0.0:
        raise ValueError("phase-0 train and validation ratios must be positive")
    if train_ratio + validation_ratio >= 1.0:
        raise ValueError("phase-0 split must leave a non-empty anchor ratio")
    mode = str(split["mode"])
    if mode == "fixed_event_count":
        if int(split["events_per_phase"]) <= 0:
            raise ValueError("events_per_phase must be positive")
    elif mode == "time_window":
        if float(split["time_window_seconds"]) <= 0.0:
            raise ValueError("time_window_seconds must be positive")
    else:
        raise ValueError("split.mode must be fixed_event_count or time_window")

    views = config["model"]["views"]
    if not any(bool(views[name]) for name in ("attribute", "structure", "causal")):
        raise ValueError("at least one provenance view must be enabled")
    hidden_dim = int(config["model"]["hidden_dim"])
    fusion_heads = int(config["model"]["fusion"]["num_heads"])
    if hidden_dim <= 0 or fusion_heads <= 0 or hidden_dim % fusion_heads:
        raise ValueError("model.hidden_dim must be divisible by fusion.num_heads")

    baselines = config["baselines"]
    missing_fusion = REQUIRED_FUSION_BASELINES - set(baselines["fusion"])
    missing_continual = REQUIRED_CONTINUAL_STRATEGIES - set(
        baselines["continual"]
    )
    missing_ablations = REQUIRED_ABLATIONS - set(config["ablations"])
    if formal and missing_fusion:
        raise ValueError("missing fusion baselines: %s" % sorted(missing_fusion))
    if formal and missing_continual:
        raise ValueError(
            "missing continual strategies: %s" % sorted(missing_continual)
        )
    if formal and missing_ablations:
        raise ValueError("missing ablations: %s" % sorted(missing_ablations))


def apply_quick_overrides(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Shrink training/model cost without replacing the configured dataset."""

    result = copy.deepcopy(dict(config))
    result["project"]["device"] = "cpu"
    result["project"]["seeds"] = [13]
    result["data"]["attributes"].update(
        {"max_length": 8, "vocab_size": 256, "min_frequency": 1}
    )
    result["split"].update(
        {
            "mode": "fixed_event_count",
            "adaptation_label_ratio": 0.25,
        }
    )
    result["split"]["phase0"].update(
        {"train_ratio": 0.5, "validation_ratio": 0.25, "anchor_ratio": 0.25}
    )
    result["model"].update({"hidden_dim": 8, "dropout": 0.0})
    result["model"]["attribute_encoder"].update(
        {
            "type_embedding_dim": 4,
            "token_embedding_dim": 8,
            "transformer_layers": 1,
            "transformer_heads": 2,
            "feedforward_multiplier": 2,
        }
    )
    result["model"]["structural_encoder"].update(
        {
            "node_type_embedding_dim": 8,
            "edge_type_embedding_dim": 8,
            "hidden_dim": 8,
            "heads": 2,
        }
    )
    result["model"]["causal_tgn"].update(
        {
            "memory_dim": 8,
            "message_dim": 8,
            "time_dim": 4,
            "event_type_embedding_dim": 4,
        }
    )
    result["model"]["fusion"].update(
        {"num_heads": 2, "gate_hidden_dim": 4, "feedforward_multiplier": 2}
    )
    result["model"]["classifier"].update({"hidden_dim": 6, "dropout": 0.0})
    result["training"].update({"phase0_epochs": 1, "adaptation_epochs": 1})
    result["continual"]["prototype_memory"]["capacity_per_view"] = 4
    result["continual"]["experience_replay"]["max_events"] = 12
    return result


def apply_pilot_overrides(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep the full model while reducing repetitions for resource profiling."""

    result = copy.deepcopy(dict(config))
    result["project"]["seeds"] = [int(result["project"]["seeds"][0])]
    result["training"]["phase0_epochs"] = 1
    result["training"]["adaptation_epochs"] = 1
    return result


def apply_smoke_overrides(config: Mapping[str, Any]) -> Dict[str, Any]:
    result = apply_quick_overrides(config)
    result["data"]["synthetic"].update(
        {"enabled": True, "num_phases": 5, "events_per_phase": 12}
    )
    result["split"]["events_per_phase"] = 12
    return result


def set_seed(seed: int, deterministic: bool = True) -> None:
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(config: Mapping[str, Any]) -> torch.device:
    requested = str(config["project"].get("device", "auto"))
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def synthetic_records(num_phases: int, events_per_phase: int) -> List[Dict[str, Any]]:
    if num_phases < 4 or events_per_phase < 8:
        raise ValueError("synthetic smoke data requires >=4 phases and >=8 events/phase")
    records: List[Dict[str, Any]] = []
    for phase in range(num_phases):
        for event in range(events_per_phase):
            malicious = event % 2 == 1
            records.append(
                {
                    "src": "process-%d-%d" % (phase, event),
                    "dst": "object-%d-%d" % (phase, event),
                    "src_type": "process",
                    "dst_type": "socket" if malicious else "file",
                    "event_type": "connect" if malicious else "read",
                    "timestamp": float(phase * 1000 + event),
                    "src_attribute": {
                        "command": "phase_%d %s" % (
                            phase, "attack" if malicious else "benign"
                        )
                    },
                    "dst_attribute": {
                        "path": "/secret" if malicious else "/tmp/normal"
                    },
                    "event_label": int(malicious),
                    "attack_id": (
                        "attack-%d-%d" % (phase, event) if malicious else None
                    ),
                }
            )
    return records


def _phase0_count(events: Sequence[Any], split: Mapping[str, Any]) -> int:
    if split["mode"] == "fixed_event_count":
        return min(int(split["events_per_phase"]), len(events))
    window = float(split["time_window_seconds"])
    origin = float(events[0].timestamp)
    return sum(float(event.timestamp) < origin + window for event in events)


def _phase0_sizes(event_count: int, config: Mapping[str, Any]) -> Tuple[int, int, int]:
    if event_count < 3:
        raise ValueError("phase 0 needs at least three events for train/validation/anchor")
    train = max(1, int(math.floor(event_count * float(config["train_ratio"]))))
    validation = max(
        1, int(math.floor(event_count * float(config["validation_ratio"])))
    )
    if train + validation >= event_count:
        validation = 1
        train = event_count - 2
    anchor = event_count - train - validation
    return train, validation, anchor


def _split_phase0(
    phase: PhaseData, config: Mapping[str, Any]
) -> Tuple[PhaseData, PhaseData, PhaseData]:
    train_size, validation_size, _ = _phase0_sizes(phase.num_events, config)
    train_mask = torch.zeros(phase.num_events, dtype=torch.bool, device=phase.src.device)
    validation_mask = torch.zeros_like(train_mask)
    anchor_mask = torch.zeros_like(train_mask)
    train_mask[:train_size] = True
    validation_mask[train_size : train_size + validation_size] = True
    anchor_mask[train_size + validation_size :] = True
    train = select_phase_events(phase, train_mask, phase_id=0)
    validation = select_phase_events(phase, validation_mask, phase_id=0)
    anchor = select_phase_events(phase, anchor_mask, phase_id=0)
    if train is None or validation is None or anchor is None:
        raise RuntimeError("phase-0 chronological split produced an empty subset")
    return train, validation, anchor


def _build_parser(data_config: Mapping[str, Any]) -> AuditEventParser:
    attributes = data_config["attributes"]
    return AuditEventParser(
        schema=event_schema_from_mapping(data_config.get("schema")),
        tokenizer=AttributeTokenizer(
            max_length=int(attributes["max_length"]),
            vocab_size=int(attributes["vocab_size"]),
            min_frequency=int(attributes["min_frequency"]),
            lowercase=bool(attributes["lowercase"]),
        ),
    )


def _temporal_split_config(config: Mapping[str, Any]) -> TemporalSplitConfig:
    return TemporalSplitConfig(
        mode=str(config["mode"]),
        events_per_phase=config.get("events_per_phase"),
        time_window_seconds=config.get("time_window_seconds"),
        adaptation_label_ratio=float(config["adaptation_label_ratio"]),
    )


def _load_streaming_experiment_data(
    config: Mapping[str, Any],
) -> ExperimentData:
    data_config = config["data"]
    split_config = config["split"]
    temporal_config = _temporal_split_config(split_config)
    streaming_config = data_config.get("streaming", {})
    require_monotonic = bool(streaming_config.get("require_monotonic", True))
    if not require_monotonic:
        raise ValueError(
            "out-of-core streaming requires data.streaming.require_monotonic=true"
        )
    input_path = str(data_config["input_path"])
    input_fingerprint = fingerprint_file(input_path)

    parser = _build_parser(data_config)
    raw_phases = iter_raw_event_phases(
        parser.iter_jsonl(input_path, require_monotonic=require_monotonic),
        temporal_config,
    )
    try:
        phase0_events = next(raw_phases)
    except StopIteration as error:
        raise ValueError("input event stream is empty") from error
    phase0_size = len(phase0_events)
    train_size, _, _ = _phase0_sizes(phase0_size, split_config["phase0"])
    parser.fit_feature_vocabulary(phase0_events[:train_size])
    phase0 = tensorize_phase(
        parser,
        phase0_events,
        phase_id=0,
        adaptation_label_ratio=temporal_config.adaptation_label_ratio,
    )
    try:
        next(raw_phases)
    except StopIteration as error:
        raise ValueError(
            "experiment requires phase 0 and at least one continual phase"
        ) from error
    train, validation, anchor = _split_phase0(phase0, split_config["phase0"])

    def continual_phase_factory() -> Iterator[PhaseData]:
        run_parser = _build_parser(data_config)
        run_raw_phases = iter_raw_event_phases(
            run_parser.iter_jsonl(
                input_path, require_monotonic=require_monotonic
            ),
            temporal_config,
        )
        try:
            run_phase0 = next(run_raw_phases)
        except StopIteration as error:
            raise RuntimeError("input stream changed and is now empty") from error
        if len(run_phase0) != phase0_size:
            raise RuntimeError("input stream changed after experiment setup")
        run_parser.fit_feature_vocabulary(run_phase0[:train_size])
        phase0_batch = run_parser.collate_events(run_phase0)
        del phase0_batch, run_phase0
        for phase_id, raw_events in enumerate(run_raw_phases, start=1):
            phase = tensorize_phase(
                run_parser,
                raw_events,
                phase_id=phase_id,
                adaptation_label_ratio=temporal_config.adaptation_label_ratio,
            )
            del raw_events
            yield phase

    return ExperimentData(
        parser=parser,
        phase0_train=train,
        phase0_validation=validation,
        phase0_anchor=anchor,
        continual_phases=(),
        input_fingerprint=input_fingerprint,
        continual_phase_factory=continual_phase_factory,
    )


def load_experiment_data(config: Mapping[str, Any]) -> ExperimentData:
    data_config = config["data"]
    synthetic = data_config.get("synthetic", {})
    streaming = data_config.get("streaming", {})
    if not bool(synthetic.get("enabled", False)) and bool(
        streaming.get("enabled", False)
    ):
        return _load_streaming_experiment_data(config)
    parser = _build_parser(data_config)
    if bool(synthetic.get("enabled", False)):
        raw_records = synthetic_records(
            int(synthetic["num_phases"]), int(synthetic["events_per_phase"])
        )
        events = parser.parse_records(raw_records)
        input_fingerprint = fingerprint_mapping(
            {"synthetic": synthetic, "split": config["split"]}
        )
    else:
        input_path = str(data_config["input_path"])
        input_fingerprint = fingerprint_file(input_path)
        events = parser.parse_jsonl(input_path)
    if not events:
        raise ValueError("input event stream is empty")
    split_config = config["split"]
    phase0_count = _phase0_count(events, split_config)
    train_size, _, _ = _phase0_sizes(phase0_count, split_config["phase0"])
    parser.fit_feature_vocabulary(events[:train_size])
    batch = parser.collate_events(events)
    phases = build_phases(batch, _temporal_split_config(split_config))
    if len(phases) < 2:
        raise ValueError("experiment requires phase 0 and at least one continual phase")
    train, validation, anchor = _split_phase0(
        phases[0], split_config["phase0"]
    )
    return ExperimentData(
        parser=parser,
        phase0_train=train,
        phase0_validation=validation,
        phase0_anchor=anchor,
        continual_phases=tuple(phases[1:]),
        input_fingerprint=input_fingerprint,
    )


def apply_ablation(config: Mapping[str, Any], ablation: str) -> Dict[str, Any]:
    result = copy.deepcopy(dict(config))
    if ablation == "full":
        return result
    if ablation == "no_attribute":
        result["model"]["views"]["attribute"] = False
        result["loss"]["lambda_attr"] = 0.0
    elif ablation == "no_structure":
        result["model"]["views"]["structure"] = False
        result["loss"]["lambda_struct"] = 0.0
    elif ablation == "no_causal":
        result["model"]["views"]["causal"] = False
        result["loss"]["lambda_causal"] = 0.0
    elif ablation == "standard_mha":
        # Intervention: replace only the pre-Softmax score gate while retaining
        # the adaptive FFN.  The standalone ``standard_mha`` baseline instead
        # uses a conventional FFN, so the two questions remain distinct.
        result["model"]["fusion"]["type"] = "mha_adaptive_ffn"
    elif ablation == "no_input_gate":
        result["model"]["fusion"]["input_gate"] = False
    elif ablation == "no_memory_gate":
        result["model"]["fusion"]["memory_gate"] = False
    elif ablation == "output_gate_one":
        result["model"]["fusion"]["output_gate"] = False
    elif ablation == "no_adaptive_feedforward":
        result["model"]["fusion"]["adaptive_feedforward"] = False
    elif ablation == "no_prototype_distillation":
        result["loss"]["lambda_kd"] = 0.0
        result["loss"]["lambda_prototype_rehearsal"] = 0.0
        result["training"]["prototype_adapter_enabled"] = False
    else:
        raise ValueError("unknown ablation: %s" % ablation)
    return result


def effective_continual_strategy(strategy: str, ablation: str) -> str:
    """Remove prototype distillation without changing unrelated protocols."""

    if ablation == "no_prototype_distillation" and strategy == "prototype_distill":
        return "naive_sequential_ft"
    return strategy


def build_model(config: Mapping[str, Any], data: ExperimentData) -> GatedProv:
    model = config["model"]
    dimension = int(model["hidden_dim"])
    dropout = float(model["dropout"])
    attribute = model["attribute_encoder"]
    structural = model["structural_encoder"]
    causal = model["causal_tgn"]
    fusion = model["fusion"]
    classifier = model["classifier"]
    return GatedProv(
        GatedProvConfig(
            attribute=AttributeEncoderConfig(
                num_node_types=len(data.parser.node_types),
                attribute_vocab_size=len(data.parser.tokenizer),
                max_length=data.parser.tokenizer.max_length,
                type_embedding_dim=int(attribute["type_embedding_dim"]),
                token_embedding_dim=int(attribute["token_embedding_dim"]),
                output_dim=dimension,
                transformer_layers=int(attribute["transformer_layers"]),
                transformer_heads=int(attribute["transformer_heads"]),
                feedforward_multiplier=int(attribute["feedforward_multiplier"]),
                dropout=dropout,
            ),
            structural=StructuralEncoderConfig(
                num_node_types=len(data.parser.node_types),
                num_event_types=len(data.parser.event_types),
                node_type_embedding_dim=int(structural["node_type_embedding_dim"]),
                edge_type_embedding_dim=int(structural["edge_type_embedding_dim"]),
                hidden_dim=int(structural["hidden_dim"]),
                output_dim=dimension,
                heads=int(structural["heads"]),
                dropout=dropout,
                add_self_loops=bool(structural["add_self_loops"]),
            ),
            causal=CausalTGNConfig(
                num_node_types=len(data.parser.node_types),
                num_event_types=len(data.parser.event_types),
                memory_dim=int(causal["memory_dim"]),
                message_dim=int(causal["message_dim"]),
                time_dim=int(causal["time_dim"]),
                event_type_embedding_dim=int(causal["event_type_embedding_dim"]),
                output_dim=dimension,
                dropout=dropout,
                log_time_delta=bool(causal["log_time_delta"]),
            ),
            fusion=GatedFusionConfig(
                dimension=dimension,
                num_views=3,
                num_heads=int(fusion["num_heads"]),
                dropout=dropout,
                fusion_type=str(fusion["type"]),
                gate_hidden_dim=int(fusion["gate_hidden_dim"]),
                use_input_gate=bool(fusion["input_gate"]),
                use_memory_gate=bool(fusion["memory_gate"]),
                use_output_gate=bool(fusion["output_gate"]),
                adaptive_feedforward=bool(fusion["adaptive_feedforward"]),
                feedforward_multiplier=int(fusion["feedforward_multiplier"]),
                readout_type=str(fusion.get("readout_type", "mean")),
            ),
            classifier_hidden_dim=int(classifier["hidden_dim"]),
            classifier_dropout=float(classifier["dropout"]),
            attribute_batch_size=int(attribute["batch_size"]),
            attribute_gradient_checkpointing=bool(
                attribute["gradient_checkpointing"]
            ),
            attribute_decoder_batch_size=int(attribute["decoder_batch_size"]),
            view_auxiliary_heads=bool(model.get("view_auxiliary_heads", False)),
            event_auxiliary_head=bool(model.get("event_auxiliary_head", False)),
            event_type_embedding_dim=int(
                model.get("event_type_embedding_dim", 32)
            ),
            use_attribute=bool(model["views"]["attribute"]),
            use_structure=bool(model["views"]["structure"]),
            use_causal=bool(model["views"]["causal"]),
        )
    )


def execute_variant(
    config: Mapping[str, Any],
    data: ExperimentData,
    seed: int,
    method: str,
    strategy: str,
    ablation: str = "full",
    fusion_type: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    resume: bool = False,
    progress_callback: Optional[Callable[[int], None]] = None,
    max_continual_phases: Optional[int] = None,
    phase0_init_checkpoint: Optional[str] = None,
    compatible_phase0_init: bool = False,
    transfer_init_checkpoint: Optional[str] = None,
    transfer_init_classifier: bool = False,
    transfer_init_classifier_only: bool = False,
    transfer_init_main_classifier: bool = False,
    transfer_init_strength: float = 1.0,
) -> RunArtifacts:
    if max_continual_phases is not None and max_continual_phases <= 0:
        raise ValueError("max_continual_phases must be positive")
    variant = apply_ablation(config, ablation)
    effective_strategy = effective_continual_strategy(strategy, ablation)
    if fusion_type is not None:
        variant["model"]["fusion"]["type"] = fusion_type
    set_seed(seed, bool(variant["project"].get("deterministic", True)))
    device = resolve_device(variant)
    model = build_model(variant, data)
    loss = variant["loss"]
    criterion = GatedProvLoss(
        GatedProvLossConfig(
            lambda_struct=float(loss["lambda_struct"]),
            lambda_causal=float(loss["lambda_causal"]),
            lambda_attr=float(loss["lambda_attr"]),
            lambda_kd=float(loss["lambda_kd"]),
            positive_weight=loss.get("positive_weight"),
            auto_positive_weight=bool(loss["auto_positive_weight"]),
            positive_weight_cap=float(loss["positive_weight_cap"]),
            focal_gamma=float(loss.get("focal_gamma", 0.0)),
            lambda_view_detection=float(loss.get("lambda_view_detection", 0.0)),
            lambda_event_detection=float(
                loss.get("lambda_event_detection", 0.0)
            ),
            lambda_attention_balance=float(
                loss.get("lambda_attention_balance", 0.0)
            ),
            lambda_prototype_rehearsal=float(
                loss.get("lambda_prototype_rehearsal", 0.0)
            ),
            lambda_pairwise_ranking=float(
                loss.get("lambda_pairwise_ranking", 0.0)
            ),
            pairwise_ranking_margin=float(
                loss.get("pairwise_ranking_margin", 0.2)
            ),
            pairwise_ranking_negative_samples=int(
                loss.get("pairwise_ranking_negative_samples", 1024)
            ),
        )
    )
    prototype = None
    if effective_strategy == "prototype_distill":
        memory = variant["continual"]["prototype_memory"]
        prototype = PrototypeMemory(
            PrototypeMemoryConfig(
                embedding_dim=int(variant["model"]["hidden_dim"]),
                capacity_per_view=int(memory["capacity_per_view"]),
                num_classes=int(memory["num_classes"]),
                class_balanced=bool(memory["class_balanced"]),
                contrastive_margin=float(
                    memory.get("contrastive_margin", 0.0)
                ),
                similarity_aggregation=str(
                    memory.get("similarity_aggregation", "nearest")
                ),
                similarity_topk=int(memory.get("similarity_topk", 3)),
            )
        )
    training = variant["training"]
    replay = variant["continual"]["experience_replay"]
    trainer = ContinualTrainer(
        model=model,
        criterion=criterion,
        config=ContinualTrainerConfig(
            fast_lr=float(training["fast_lr"]),
            slow_lr=training.get("slow_lr"),
            adaptation_fast_lr=training.get("adaptation_fast_lr"),
            weight_decay=float(training["weight_decay"]),
            phase0_epochs=int(training["phase0_epochs"]),
            phase0_early_stopping_patience=int(
                training.get("phase0_early_stopping_patience", 0)
            ),
            phase0_early_stopping_min_epochs=int(
                training.get("phase0_early_stopping_min_epochs", 1)
            ),
            phase0_selection_metric=str(
                training.get("phase0_selection_metric", "auprc")
            ),
            adaptation_epochs=int(training["adaptation_epochs"]),
            attribute_mask_ratio=float(training["attribute_mask_ratio"]),
            structural_mask_ratio=float(training["structural_mask_ratio"]),
            gradient_clip_norm=float(training["gradient_clip_norm"]),
            strategy=effective_strategy,
            replay_max_events=int(replay["max_events"]),
            replay_weight=float(replay["weight"]),
            threshold_criterion=str(variant["evaluation"]["threshold_criterion"]),
            target_far=variant["evaluation"].get("target_far"),
            phase0_threshold_margin_mode=str(
                variant["evaluation"].get(
                    "phase0_threshold_margin_mode", "none"
                )
            ),
            recalibrate_threshold_on_adaptation=bool(
                training.get("recalibrate_threshold_on_adaptation", False)
            ),
            threshold_ema=float(training.get("threshold_ema", 0.8)),
            threshold_min_positives=int(
                training.get("threshold_min_positives", 2)
            ),
            adaptation_threshold_criterion=str(
                training.get("adaptation_threshold_criterion", "max_f1")
            ),
            adaptation_target_far=training.get("adaptation_target_far"),
            threshold_max_step=float(training.get("threshold_max_step", 1.0)),
            threshold_guard_min_f1_gain=float(
                training.get("threshold_guard_min_f1_gain", 0.0)
            ),
            temperature_scaling=bool(
                training.get("temperature_scaling", False)
            ),
            temperature_min=float(training.get("temperature_min", 0.25)),
            temperature_max=float(training.get("temperature_max", 20.0)),
            temperature_steps=int(training.get("temperature_steps", 81)),
            temperature_fit_bias=bool(
                training.get("temperature_fit_bias", False)
            ),
            prototype_adapter_enabled=bool(
                training.get("prototype_adapter_enabled", False)
            ),
            prototype_adapter_allow_saturated_guard=bool(
                training.get("prototype_adapter_allow_saturated_guard", False)
            ),
            prototype_adapter_selection_metric=str(
                training.get("prototype_adapter_selection_metric", "f1")
            ),
            prototype_adapter_guard_metric=str(
                training.get("prototype_adapter_guard_metric", "f1")
            ),
            prototype_adapter_viewwise=bool(
                training.get("prototype_adapter_viewwise", False)
            ),
            prototype_adapter_initialize_on_validation=bool(
                training.get(
                    "prototype_adapter_initialize_on_validation", False
                )
            ),
            adaptation_update_mode=str(
                training.get("adaptation_update_mode", "network")
            ),
            prototype_adapter_optimizer=str(
                training.get("prototype_adapter_optimizer", "grid")
            ),
            prototype_adapter_fit_steps=int(
                training.get("prototype_adapter_fit_steps", 25)
            ),
            prototype_adapter_fit_lr=float(
                training.get("prototype_adapter_fit_lr", 0.05)
            ),
            prototype_adapter_fit_l2=float(
                training.get("prototype_adapter_fit_l2", 1.0)
            ),
            prototype_adapter_fit_rank_weight=float(
                training.get("prototype_adapter_fit_rank_weight", 0.1)
            ),
            prototype_adapter_fit_rank_margin=float(
                training.get("prototype_adapter_fit_rank_margin", 0.2)
            ),
            prototype_adapter_fit_hard_negatives=int(
                training.get("prototype_adapter_fit_hard_negatives", 64)
            ),
            prototype_adapter_weight_bound=float(
                training.get("prototype_adapter_weight_bound", 4.0)
            ),
            prototype_adapter_shrink_grid=tuple(
                float(value)
                for value in training.get(
                    "prototype_adapter_shrink_grid",
                    [0.125, 0.25, 0.5, 1.0],
                )
            ),
            prototype_adapter_weight_grid=tuple(
                float(value)
                for value in training.get(
                    "prototype_adapter_weight_grid",
                    [0.0, 1.0, 2.0, 4.0, 8.0, 16.0],
                )
            ),
            safe_adaptation=bool(training.get("safe_adaptation", False)),
            adaptation_guard_ratio=float(
                training.get("adaptation_guard_ratio", 0.25)
            ),
            adaptation_guard_min_per_class=int(
                training.get("adaptation_guard_min_per_class", 1)
            ),
            adaptation_guard_min_f1_gain=float(
                training.get("adaptation_guard_min_f1_gain", 0.0)
            ),
            adaptation_guard_min_loss_improvement=float(
                training.get("adaptation_guard_min_loss_improvement", 0.0)
            ),
            adaptation_guard_max_far_increase=float(
                training.get("adaptation_guard_max_far_increase", 0.0)
            ),
            adaptation_backtracking_enabled=bool(
                training.get("adaptation_backtracking_enabled", False)
            ),
            adaptation_backtracking_scales=tuple(
                float(value)
                for value in training.get(
                    "adaptation_backtracking_scales",
                    [0.125, 0.25, 0.5, 1.0],
                )
            ),
            adaptation_backtracking_min_relative_loss_improvement=float(
                training.get(
                    "adaptation_backtracking_min_relative_loss_improvement",
                    0.01,
                )
            ),
            adaptation_event_supervision=bool(
                training.get("adaptation_event_supervision", False)
            ),
            adaptation_use_full_unlabeled_phase=bool(
                training.get("adaptation_use_full_unlabeled_phase", False)
            ),
            seed=int(seed),
            method=method,
            ablation=ablation,
        ),
        prototype_memory=prototype,
        device=device,
    )
    if sum(
        value is not None
        for value in (phase0_init_checkpoint, transfer_init_checkpoint)
    ) > 1:
        raise ValueError("Phase-0 and transfer initializers are mutually exclusive")
    if resume and (
        phase0_init_checkpoint is not None
        or transfer_init_checkpoint is not None
    ):
        raise ValueError("resume and initialization checkpoints are mutually exclusive")
    if sum(
        (
            transfer_init_classifier,
            transfer_init_classifier_only,
            transfer_init_main_classifier,
        )
    ) > 1:
        raise ValueError("transfer component modes are mutually exclusive")
    if resume:
        if checkpoint_path is None or not Path(checkpoint_path).is_file():
            raise FileNotFoundError("resume checkpoint not found: %s" % checkpoint_path)
        trainer.load_checkpoint(
            checkpoint_path,
            data.phase0_anchor,
            expected_context=checkpoint_input_context(data, variant),
        )
        if progress_callback is not None:
            progress_callback(trainer.completed_phase)
    elif phase0_init_checkpoint is not None:
        trainer.initialize_phase0_from_frozen_checkpoint(
            phase0_init_checkpoint,
            data.phase0_train,
            data.phase0_validation,
            data.phase0_anchor,
            expected_input_fingerprint=checkpoint_input_context(
                data, variant
            )["input_fingerprint"],
            compatible_submodel=compatible_phase0_init,
        )
        if checkpoint_path is not None:
            trainer.save_checkpoint(
                checkpoint_path,
                context=checkpoint_input_context(data, variant),
            )
        if progress_callback is not None:
            progress_callback(0)
    else:
        if transfer_init_checkpoint is not None:
            if transfer_init_classifier_only:
                transfer_prefixes = ("classifier.", "view_classifiers.")
            elif transfer_init_main_classifier:
                transfer_prefixes = ("fusion.", "classifier.")
            elif transfer_init_classifier:
                transfer_prefixes = (
                    "fusion.", "classifier.", "view_classifiers."
                )
            else:
                transfer_prefixes = ("fusion.",)
            trainer.initialize_transfer_from_checkpoint(
                transfer_init_checkpoint,
                prefixes=transfer_prefixes,
                strength=transfer_init_strength,
            )
        trainer.fit_phase0(
            data.phase0_train, data.phase0_validation, data.phase0_anchor
        )
        if checkpoint_path is not None:
            trainer.save_checkpoint(
                checkpoint_path,
                context=checkpoint_input_context(data, variant),
            )
        if progress_callback is not None:
            progress_callback(0)
    continual_phase_count = 0
    for phase in data.iter_continual_phases():
        continual_phase_count += 1
        if (
            max_continual_phases is not None
            and continual_phase_count > max_continual_phases
        ):
            break
        if phase.phase_id <= trainer.completed_phase:
            continue
        trainer.run_continual_phase(phase)
        if checkpoint_path is not None:
            trainer.save_checkpoint(
                checkpoint_path,
                context=checkpoint_input_context(data, variant),
            )
        if progress_callback is not None:
            progress_callback(phase.phase_id)
    if continual_phase_count == 0:
        raise RuntimeError("experiment has no continual phases")
    if trainer.threshold is None:
        raise RuntimeError("trainer has no validation threshold")
    return RunArtifacts(records=tuple(trainer.records), threshold=trainer.threshold)


def persist_results(
    records: Sequence[PhaseMetrics],
    config: Mapping[str, Any],
    output_directory: str,
    input_fingerprint: Optional[Mapping[str, Any]] = None,
    run_metadata: Optional[Mapping[str, Any]] = None,
) -> None:
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    output_config = config["output"]
    save_phase_metrics_csv(
        records, str(output / str(output_config["phase_metrics_csv"]))
    )
    aggregate = aggregate_seed_metrics(records)
    save_aggregate_metrics_csv(
        aggregate, str(output / str(output_config["aggregate_csv"]))
    )
    summary_rows: List[Dict[str, Any]] = []
    groups: Dict[Tuple[Any, ...], List[PhaseMetrics]] = {}
    for record in records:
        key = (record.seed, record.method, record.strategy, record.ablation)
        groups.setdefault(key, []).append(record)
    for key, group in sorted(groups.items()):
        post = sorted(
            (record for record in group if record.pre_or_post == "post_update"),
            key=lambda record: record.phase,
        )
        if not post:
            continue
        summary = continual_summary(
            [record.f1 for record in post],
            [record.forgetting for record in post],
            [record.adaptation_gain for record in post],
            [record.auprc for record in post],
            [record.ece for record in post],
            [record.brier for record in post],
            [record.nll for record in post],
        )
        row = dict(zip(("seed", "method", "strategy", "ablation"), key))
        row.update(summary.__dict__)
        summary_rows.append(row)
    summary_path = output / str(output_config["continual_summary_csv"])
    if summary_rows:
        with summary_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)
    summary_aggregate = aggregate_continual_summaries(summary_rows)
    save_aggregate_metrics_csv(
        summary_aggregate,
        str(
            output
            / str(
                output_config.get(
                    "continual_summary_aggregate_csv",
                    "continual_summary_mean_std.csv",
                )
            )
        ),
    )
    with (output / "resolved_config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(dict(config), stream, sort_keys=False, allow_unicode=True)
    manifest = {
        "num_records": len(records),
        "num_seeds": len({record.seed for record in records}),
        "data_mode": (
            "synthetic"
            if bool(config["data"].get("synthetic", {}).get("enabled", False))
            else "streaming"
            if bool(config["data"].get("streaming", {}).get("enabled", False))
            else "in_memory"
        ),
        "methods": sorted({record.method for record in records}),
        "strategies": sorted({record.strategy for record in records}),
        "ablations": sorted({record.ablation for record in records}),
        "runtime_environment": runtime_environment(),
    }
    if input_fingerprint is not None:
        manifest["input_fingerprint"] = dict(input_fingerprint)
    if run_metadata is not None:
        manifest["run_metadata"] = dict(run_metadata)
    with (output / "manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
