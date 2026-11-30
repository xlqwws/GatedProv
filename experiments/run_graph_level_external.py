"""Graph-level GatedProv fusion for StreamSpot and Unicorn-Wget.

These datasets contain independent provenance graphs rather than one timestamped
host stream. This runner therefore uses leakage-controlled nested graph-level
cross-validation and never presents the results as continual phases.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import re
import statistics
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression

from continual import binary_classification_metrics, select_validation_threshold
from models import GatedFusion, GatedFusionConfig


STRUCTURE_NAMES = {
    "edge_count", "node_count", "density_proxy", "repeat_edge_rate",
    "unique_edge_rate", "graph_self_loop_rate", "payload_self_loop_rate",
    "max_out_degree", "max_in_degree", "mean_out_degree", "mean_in_degree",
    "payload_node_count", "object_id_count",
}

_OBJECT_ID_EVENT = re.compile(r"^event_[0-9a-fA-F]{32}_rate$")


def _blocked_graph_feature(name: str) -> bool:
    """Reject missing-modality and identifier shortcuts before any split."""

    return (
        name in {
            "unit_id", "sample_key", "graph_id", "group", "label",
            "content_hash", "object_id_count", "raw_lines", "raw_bytes",
            "max_line_bytes", "log_raw_lines", "log_raw_bytes",
        }
        or name.startswith("raw_")
        or name.startswith("log_raw_")
        or _OBJECT_ID_EVENT.fullmatch(name) is not None
    )


class GraphMultiViewDetector(nn.Module):
    def __init__(self, input_dims: Sequence[int], fusion_type: str, dimension: int = 64) -> None:
        super().__init__()
        self.encoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(size, 128), nn.GELU(), nn.LayerNorm(128),
                    nn.Dropout(0.1), nn.Linear(128, dimension),
                )
                for size in input_dims
            ]
        )
        self.fusion = GatedFusion(
            GatedFusionConfig(
                dimension=dimension,
                num_views=3,
                num_heads=4,
                dropout=0.1,
                fusion_type=fusion_type,
                gate_hidden_dim=16,
                adaptive_feedforward=True,
            )
        )
        self.classifier = nn.Sequential(
            nn.Linear(dimension, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1)
        )

    def forward(self, inputs: Sequence[Tensor]) -> Tensor:
        tokens = torch.stack(
            [encoder(value) for encoder, value in zip(self.encoders, inputs)], dim=1
        )
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        return self.classifier(self.fusion(tokens, mask).fused).squeeze(-1)


def _load_scanners(design10_root: Path):
    root = str(design10_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    module = importlib.import_module("run_design10_streamspot_unicorn_complete_eval")
    return module.scan_streamspot_fixed, module.scan_unicorn_wget_complete


def _feature_groups(frame) -> Tuple[List[str], List[str], List[str]]:
    numeric = [
        name for name in frame.columns
        if not _blocked_graph_feature(name)
        and np.issubdtype(frame[name].dtype, np.number)
    ]
    structure = [name for name in numeric if name in STRUCTURE_NAMES]
    causal = [
        name for name in numeric
        if name not in set(structure)
        and (
            name.startswith("event_")
            or name.startswith("edge_")
            or name in {"type_entropy", "seq_span", "time_span", "flag_a_rate", "flag_b_rate"}
        )
    ]
    attribute = [name for name in numeric if name not in set(structure) | set(causal)]
    for groups in (attribute, structure, causal):
        if not groups:
            raise ValueError("every graph view requires at least one numeric feature")
    return attribute, structure, causal


def _matrix(frame, columns: Sequence[str]) -> np.ndarray:
    values = frame.loc[:, list(columns)].fillna(0.0).to_numpy(dtype=np.float32)
    values[~np.isfinite(values)] = 0.0
    return values


def _replicate_groups(name: str, frame) -> Tuple[np.ndarray, str]:
    """Return workload replicate IDs that must never cross CV boundaries."""

    if name == "StreamSpot":
        values = pd.to_numeric(frame["unit_id"], errors="raise").to_numpy()
        return (values.astype(np.int64) % 100), "integer(unit_id) modulo 100"
    if name == "Unicorn-Wget":
        extracted = frame["sample_key"].astype(str).str.extract(
            r"(?P<replicate>\d+)$", expand=True
        )["replicate"]
        if extracted.isna().any():
            raise ValueError("every Unicorn-Wget sample_key needs a replicate suffix")
        return extracted.astype(np.int64).to_numpy(), "numeric sample_key suffix"
    raise ValueError("unknown graph dataset: %s" % name)


def _standardize(train: np.ndarray, *others: np.ndarray) -> Tuple[np.ndarray, ...]:
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True)
    std[std < 1.0e-6] = 1.0
    return tuple(((value - mean) / std).astype(np.float32) for value in (train,) + others)


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _platt_calibrate(
    validation_logits: np.ndarray,
    validation_labels: np.ndarray,
    test_logits: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit a fold-local probability map without touching outer-test labels."""

    calibrator = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=200,
        random_state=seed,
    )
    calibrator.fit(validation_logits.reshape(-1, 1), validation_labels)
    validation_probability = calibrator.predict_proba(
        validation_logits.reshape(-1, 1)
    )[:, 1]
    test_probability = calibrator.predict_proba(test_logits.reshape(-1, 1))[:, 1]
    return validation_probability.astype(np.float32), test_probability.astype(np.float32)


def _validation_threshold(target: Tensor, probability: Tensor) -> float:
    """Use the middle of a validation separation gap when one exists."""

    positive = probability[target == 1]
    negative = probability[target == 0]
    if positive.numel() and negative.numel():
        lower_positive = float(positive.min().item())
        upper_negative = float(negative.max().item())
        if upper_negative < lower_positive:
            return 0.5 * (upper_negative + lower_positive)
    threshold, _ = select_validation_threshold(
        target, probability, criterion="max_f1"
    )
    return float(threshold)


def _fit_fold(
    views: Sequence[np.ndarray],
    labels: np.ndarray,
    groups: np.ndarray,
    outer_train: np.ndarray,
    outer_test: np.ndarray,
    fusion_type: str,
    seed: int,
    device: torch.device,
    max_epochs: int,
    patience: int,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
    splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=seed
    )
    inner_train_local, validation_local = next(
        splitter.split(
            np.zeros(len(outer_train)), labels[outer_train], groups[outer_train]
        )
    )
    inner_train = outer_train[inner_train_local]
    validation = outer_train[validation_local]
    if set(groups[inner_train]) & set(groups[validation]):
        raise RuntimeError("inner train and validation groups overlap")
    if set(groups[outer_train]) & set(groups[outer_test]):
        raise RuntimeError("outer train and test groups overlap")
    standardized = []
    for view in views:
        train_value, validation_value, test_value = _standardize(
            view[inner_train], view[validation], view[outer_test]
        )
        standardized.append((train_value, validation_value, test_value))
    train_inputs = [torch.from_numpy(item[0]).to(device) for item in standardized]
    validation_inputs = [torch.from_numpy(item[1]).to(device) for item in standardized]
    test_inputs = [torch.from_numpy(item[2]).to(device) for item in standardized]
    train_target = torch.from_numpy(labels[inner_train].astype(np.float32)).to(device)
    validation_target = torch.from_numpy(labels[validation].astype(np.int64)).to(device)
    test_target = torch.from_numpy(labels[outer_test].astype(np.int64)).to(device)
    _seed_everything(seed)
    model = GraphMultiViewDetector([value.shape[1] for value in views], fusion_type).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.0e-4)
    positives = int((train_target == 1).sum().item())
    negatives = int((train_target == 0).sum().item())
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negatives / max(positives, 1), device=device)
    )
    best_rank: Optional[Tuple[float, float, float]] = None
    best_state = None
    stale = 0
    epochs_run = 0
    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(train_inputs), train_target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epochs_run = epoch + 1
        model.eval()
        with torch.no_grad():
            validation_probability = torch.sigmoid(model(validation_inputs))
        metrics = binary_classification_metrics(
            validation_target, validation_probability, 0.5
        )
        rank = (metrics.auprc, metrics.f1, metrics.mcc)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is None:
        raise RuntimeError("graph-level training did not save a model")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        validation_logits = model(validation_inputs)
        test_logits = model(test_inputs)
    calibrated_validation, calibrated_test = _platt_calibrate(
        validation_logits.detach().cpu().numpy(),
        labels[validation].astype(np.int64),
        test_logits.detach().cpu().numpy(),
        seed,
    )
    validation_probability = torch.from_numpy(calibrated_validation).to(device)
    test_probability = torch.from_numpy(calibrated_test).to(device)
    threshold = _validation_threshold(validation_target, validation_probability)
    metrics = binary_classification_metrics(test_target, test_probability, threshold)
    row: Dict[str, object] = asdict(metrics)
    row.update(
        {
            "fusion": fusion_type,
            "train_graphs": int(len(inner_train)),
            "validation_graphs": int(len(validation)),
            "test_graphs": int(len(outer_test)),
            "train_groups": int(len(np.unique(groups[inner_train]))),
            "validation_groups": int(len(np.unique(groups[validation]))),
            "test_groups": int(len(np.unique(groups[outer_test]))),
            "epochs_run": epochs_run,
        }
    )
    prediction = (test_probability.detach().cpu().numpy() >= threshold).astype(np.int64)
    return row, test_probability.detach().cpu().numpy(), prediction


def _write_csv(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _run_dataset(
    name: str,
    frame,
    metadata: Mapping[str, object],
    output: Path,
    fusions: Sequence[str],
    folds: int,
    seed: int,
    device: torch.device,
    max_epochs: int,
    patience: int,
) -> None:
    groups = _feature_groups(frame)
    views = [_matrix(frame, group) for group in groups]
    labels = frame["label"].astype(int).to_numpy()
    replicate_groups, group_definition = _replicate_groups(name, frame)
    splitter = StratifiedGroupKFold(
        n_splits=folds, shuffle=True, random_state=seed
    )
    outer_splits = list(
        splitter.split(views[0], labels, groups=replicate_groups)
    )
    fold_rows: List[Dict[str, object]] = []
    summaries: List[Dict[str, object]] = []
    for fusion in fusions:
        pooled_score = np.zeros(len(labels), dtype=np.float64)
        pooled_prediction = np.zeros(len(labels), dtype=np.int64)
        fusion_rows = []
        for fold, (train_index, test_index) in enumerate(outer_splits, start=1):
            row, score, prediction = _fit_fold(
                views, labels, replicate_groups, train_index, test_index, fusion,
                seed + fold, device, max_epochs, patience,
            )
            row.update({"dataset": name, "fold": fold, "seed": seed})
            fold_rows.append(row)
            fusion_rows.append(row)
            pooled_score[test_index] = score
            pooled_prediction[test_index] = prediction
        pooled = binary_classification_metrics(
            torch.from_numpy(labels), torch.from_numpy(pooled_score), 0.5
        )
        tp = int(((pooled_prediction == 1) & (labels == 1)).sum())
        fp = int(((pooled_prediction == 1) & (labels == 0)).sum())
        tn = int(((pooled_prediction == 0) & (labels == 0)).sum())
        fn = int(((pooled_prediction == 0) & (labels == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        far = fp / (fp + tn) if fp + tn else 0.0
        summaries.append(
            {
                "dataset": name,
                "fusion": fusion,
                "graphs": len(labels),
                "attacks": int(labels.sum()),
                "benign": int((labels == 0).sum()),
                "folds": folds,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "far": far,
                "mean_fold_f1": statistics.fmean(float(row["f1"]) for row in fusion_rows),
                "mean_fold_mcc": statistics.fmean(float(row["mcc"]) for row in fusion_rows),
                "mean_fold_auprc": statistics.fmean(float(row["auprc"]) for row in fusion_rows),
                "pooled_auprc": pooled.auprc,
                "pooled_ece": pooled.ece,
                "pooled_brier": pooled.brier,
                "pooled_nll": pooled.nll,
                "parameters": sum(parameter.numel() for parameter in GraphMultiViewDetector([value.shape[1] for value in views], fusion).parameters()),
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(fold_rows, output / "fold_metrics.csv")
    _write_csv(summaries, output / "summary.csv")
    manifest = {
        "dataset": name,
        "protocol": "nested_stratified_group_graph_level_cross_validation",
        "metadata": dict(metadata),
        "feature_views": {
            "attribute": groups[0], "structure": groups[1], "causal": groups[2]
        },
        "blocked_features": sorted(
            name
            for name in frame.columns
            if name not in set(groups[0]) | set(groups[1]) | set(groups[2])
        ),
        "feature_filter": {
            "exact_identifier_or_missing_modality": [
                "unit_id", "sample_key", "graph_id", "group", "label",
                "content_hash", "object_id_count", "raw_lines", "raw_bytes",
                "max_line_bytes", "log_raw_lines", "log_raw_bytes",
            ],
            "prefixes": ["raw_", "log_raw_"],
            "patterns": ["event_<32-hex-object-id>_rate"],
        },
        "folds": folds,
        "replicate_group_definition": group_definition,
        "replicate_groups": int(len(np.unique(replicate_groups))),
        "outer_test_groups": [
            {
                "fold": fold,
                "groups": sorted(
                    str(value) for value in np.unique(replicate_groups[test_index])
                ),
            }
            for fold, (_, test_index) in enumerate(outer_splits, start=1)
        ],
        "seed": seed,
        "fusions": list(fusions),
        "threshold_selection": "inner-validation class-gap midpoint; max-F1 fallback",
        "checkpoint_selection": "inner-validation AUPRC only",
        "checkpoint_tie_break": "inner-validation F1 then MCC",
        "probability_calibration": "Platt scaling fit on inner-validation logits only",
        "standardization": "fit on inner-train graph fold only",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design10-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--feature-cache-dir", default=None)
    parser.add_argument("--dataset", action="append", default=None)
    parser.add_argument("--fusion", action="append", default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    args = parser.parse_args(argv)
    datasets = args.dataset or ["streamspot", "unicorn_wget"]
    fusions = args.fusion or ["gatedprov", "average"]
    if args.folds < 3 or args.max_epochs <= 0 or args.patience <= 0:
        parser.error("folds must be >=3 and epoch/patience budgets positive")
    allowed_datasets = {"streamspot", "unicorn_wget"}
    if set(datasets) - allowed_datasets:
        parser.error("unknown dataset")
    allowed_fusions = {
        "gatedprov", "standard_mha", "mha_adaptive_ffn", "average",
        "post_softmax_scalar_gate",
    }
    if set(fusions) - allowed_fusions:
        parser.error("unknown fusion")
    scan_streamspot, scan_wget = _load_scanners(Path(args.design10_root))
    output = Path(args.output_dir)
    cache_directory = Path(args.feature_cache_dir) if args.feature_cache_dir else output / "feature_cache"
    cache_directory.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for dataset in datasets:
        cache_csv = cache_directory / (dataset + ".csv")
        cache_json = cache_directory / (dataset + ".manifest.json")
        if cache_csv.is_file() and cache_json.is_file():
            frame = pd.read_csv(cache_csv)
            metadata = json.loads(cache_json.read_text(encoding="utf-8"))
            metadata["feature_cache_reused"] = True
            name = "StreamSpot" if dataset == "streamspot" else "Unicorn-Wget"
        else:
            if dataset == "streamspot":
                frame, metadata = scan_streamspot(0)
                name = "StreamSpot"
            else:
                frame, metadata = scan_wget()
                name = "Unicorn-Wget"
            frame.to_csv(cache_csv, index=False)
            cache_json.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        _run_dataset(
            name, frame, metadata, output / dataset, fusions,
            args.folds, args.seed, device, args.max_epochs, args.patience,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
