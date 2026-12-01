"""Reproduce six provenance IDS baselines on six fixed traffic datasets.

The runner never shuffles across the chronological train/test boundary.  The
tail 20% of training windows is used only for threshold selection, and final
metrics are weighted by the number of original normal/attack flows represented
by each aggregate graph edge.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.traffic_graph_adapter import TRAFFIC_DATASETS, load_paper9_split
from experiments.native_provenance_models import (
    IMPLEMENTATION_AUDIT,
    build_baseline,
    set_seed,
)
from experiments.traffic_baseline_protocol import (
    EmpiricalCDF,
    TrafficFeatureBuilder,
    TrafficPhase,
    flow_metrics,
    merge_windows,
    select_threshold,
)


METHODS: Tuple[str, ...] = (
    "KAIROS", "Flash-IDS", "MAGIC", "ORTHRUS", "ProvX", "ProvFusion"
)
RAW_SCORE_METHODS = {"KAIROS", "MAGIC", "ORTHRUS"}


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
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


def _git_revision(path: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", path, "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout.strip()
    except Exception:
        return "unavailable"


def _parameter_counts(model: object) -> Tuple[int, int]:
    modules = []
    primary = getattr(model, "model", None)
    if isinstance(primary, torch.nn.Module):
        modules.append(primary)
    structure = getattr(model, "structure", None)
    structure_model = getattr(structure, "model", None)
    if isinstance(structure_model, torch.nn.Module):
        modules.append(structure_model)
    unique: Dict[int, torch.nn.Parameter] = {}
    for module in modules:
        for parameter in module.parameters():
            unique[id(parameter)] = parameter
    total = sum(parameter.numel() for parameter in unique.values())
    trainable = sum(
        parameter.numel() for parameter in unique.values() if parameter.requires_grad
    )
    return int(trainable), int(total)


def _fit_behavior_relations(
    phase: TrafficPhase,
    clusters: int = 8,
    iterations: int = 20,
    sample_limit: int = 20000,
) -> Tensor:
    """Fit deterministic, label-free relations when traffic has one edge type."""

    x = phase.flow_features.float()
    if x.size(0) > sample_limit:
        index = torch.linspace(0, x.size(0) - 1, sample_limit).long()
        sample = x.index_select(0, index)
    else:
        sample = x
    # Deterministic farthest-point initialization avoids seed-searching.
    centers = [sample[0]]
    distance = torch.full((sample.size(0),), float("inf"))
    for _ in range(1, clusters):
        distance = torch.minimum(distance, (sample - centers[-1]).square().mean(1))
        centers.append(sample[int(torch.argmax(distance))])
    center = torch.stack(centers)
    for _ in range(iterations):
        assignment = torch.cdist(sample, center).argmin(1)
        updated = []
        for cluster in range(clusters):
            selected = sample[assignment == cluster]
            updated.append(selected.mean(0) if selected.numel() else center[cluster])
        new_center = torch.stack(updated)
        if torch.allclose(new_center, center, atol=1.0e-5, rtol=1.0e-5):
            center = new_center
            break
        center = new_center
    return center


def _assign_relations(phase: TrafficPhase, centers: Tensor) -> TrafficPhase:
    relations = []
    for start in range(0, phase.num_events, 4096):
        relations.append(
            torch.cdist(phase.flow_features[start : start + 4096], centers).argmin(1)
        )
    return replace(phase, edge_type=torch.cat(relations).long())


def _score(model: object, phase: TrafficPhase) -> Tensor:
    score = model.score_events(phase).detach().cpu().float().reshape(-1)
    if score.numel() != phase.num_events:
        raise RuntimeError("model returned %d scores for %d events" % (score.numel(), phase.num_events))
    if not torch.isfinite(score).all().item():
        raise RuntimeError("model returned non-finite anomaly scores")
    return score


def _checkpoint(model: object, path: Path, metadata: Mapping[str, object]) -> None:
    state: Dict[str, object] = {"metadata": dict(metadata)}
    primary = getattr(model, "model", None)
    if isinstance(primary, torch.nn.Module):
        state["model_state_dict"] = primary.state_dict()
    structure = getattr(model, "structure", None)
    structure_model = getattr(structure, "model", None)
    if isinstance(structure_model, torch.nn.Module):
        state["structure_state_dict"] = structure_model.state_dict()
    torch.save(state, str(path))


def run_one(
    dataset: str,
    method: str,
    graph_root: str,
    seed: int,
    device: torch.device,
    run_root: Path,
) -> Dict[str, object]:
    set_seed(seed)
    split = load_paper9_split(graph_root, dataset, validation_fraction=0.2)
    fit = merge_windows(split.fit, 0)
    validation = merge_windows(split.validation, 1)
    test = merge_windows(split.test, 2)
    relation_adapter = "dataset edge types"
    if method == "ORTHRUS" and split.num_edge_types < 2:
        centers = _fit_behavior_relations(fit)
        fit = _assign_relations(fit, centers)
        validation = _assign_relations(validation, centers)
        test = _assign_relations(test, centers)
        relation_adapter = "label-free k-means behavior relations (fit split only)"
    features = TrafficFeatureBuilder((fit, validation, test))
    model = build_baseline(method, features, device, seed)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    model.fit(fit)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_seconds = time.perf_counter() - started

    score_started = time.perf_counter()
    fit_score = _score(model, fit) if method in RAW_SCORE_METHODS else None
    validation_score = _score(model, validation)
    test_score = _score(model, test)
    if method in RAW_SCORE_METHODS:
        assert fit_score is not None
        calibrator = EmpiricalCDF(fit_score)
        validation_score = calibrator(validation_score)
        test_score = calibrator(test_score)
        score_semantics = "fit-score empirical CDF (label-free monotonic calibration)"
    else:
        score_semantics = "model probability/fused percentile"
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - score_started

    threshold, validation_metrics = select_threshold(
        validation.normal_count, validation.attack_count, validation_score
    )
    test_metrics = flow_metrics(
        test.normal_count, test.attack_count, test_score, threshold
    )
    trainable, parameters = _parameter_counts(model)
    peak_mb = float(getattr(model, "peak_gpu_mb", 0.0))
    if device.type == "cuda":
        peak_mb = max(peak_mb, torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))

    audit = next(item for item in IMPLEMENTATION_AUDIT if item.method == method)
    implementation = audit.implementation
    if method == "ORTHRUS" and relation_adapter != "dataset edge types":
        implementation = "native components + core-idea traffic relation adapter"
    row: Dict[str, object] = {
        "dataset": dataset,
        "method": "Flash" if method == "Flash-IDS" else method,
        "internal_method": method,
        "implementation": implementation,
        "imported_components": audit.imported_components,
        "seed": seed,
        "device": str(device),
        "relation_adapter": relation_adapter,
        "score_semantics": score_semantics,
        "threshold_source": "tail-20%-of-train validation only",
        "fit_edges": fit.num_events,
        "validation_edges": validation.num_events,
        "test_edges": test.num_events,
        "fit_flows": float((fit.normal_count + fit.attack_count).sum()),
        "validation_flows": float((validation.normal_count + validation.attack_count).sum()),
        "test_flows": float((test.normal_count + test.attack_count).sum()),
        "threshold": threshold,
        "validation_f1": validation_metrics["f1"],
        "validation_auprc": validation_metrics["auprc"],
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "events_per_second": test.num_events / max(inference_seconds, 1.0e-9),
        "gpu_peak_mb": peak_mb,
        "trainable_parameters": trainable,
        "parameters": parameters,
    }
    row.update(test_metrics)

    key = "%s__%s__seed%d" % (dataset, method.lower().replace("-", "_"), seed)
    torch.save(
        {
            "dataset": dataset,
            "method": method,
            "seed": seed,
            "threshold": threshold,
            "score": test_score,
            "target": test.event_label,
            "normal_count": test.normal_count,
            "attack_count": test.attack_count,
            "window_ranges": test.window_ranges,
        },
        str(run_root / "predictions" / (key + ".pt")),
    )
    _checkpoint(model, run_root / "checkpoints" / (key + ".pt"), row)
    (run_root / "records" / (key + ".json")).write_text(
        json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-root", default=r"D:\dataset\graphs_hv_behavior_multiclass")
    parser.add_argument("--dataset", choices=("all",) + TRAFFIC_DATASETS, default="all")
    parser.add_argument("--method", choices=("all",) + METHODS, default="all")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", default="")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = Path(args.output) if args.output else ROOT / "outputs" / "static_traffic_baselines" / timestamp
    for child in ("predictions", "checkpoints", "records"):
        (run_root / child).mkdir(parents=True, exist_ok=True)

    audit_rows = []
    for audit in IMPLEMENTATION_AUDIT:
        if audit.method not in METHODS:
            continue
        item = asdict(audit)
        item["git_revision"] = _git_revision(audit.repository)
        audit_rows.append(item)
    _write_csv(run_root / "implementation_audit.csv", audit_rows)
    manifest = {
        "created_at": datetime.now().isoformat(),
        "command": " ".join(sys.argv),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "seed_policy": "single predeclared seed; no seed search",
        "seed": args.seed,
        "split_policy": "fixed train/test directories; chronological tail 20% train validation",
        "threshold_policy": "weighted max-F1 on validation only",
        "metric_unit": "original flows via normal_count/attack_count weights",
        "graph_root": args.graph_root,
    }
    (run_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    datasets = TRAFFIC_DATASETS if args.dataset == "all" else (args.dataset,)
    methods = METHODS if args.method == "all" else (args.method,)
    rows: List[Dict[str, object]] = []
    for record in sorted((run_root / "records").glob("*.json")):
        rows.append(json.loads(record.read_text(encoding="utf-8")))
    completed = {(str(row["dataset"]), str(row["internal_method"])) for row in rows}
    failures: List[Dict[str, object]] = []
    for dataset in datasets:
        for method in methods:
            if args.resume and (dataset, method) in completed:
                print("SKIP", dataset, method, flush=True)
                continue
            print("RUN", dataset, method, flush=True)
            try:
                row = run_one(dataset, method, args.graph_root, args.seed, device, run_root)
                rows = [
                    item for item in rows
                    if not (item["dataset"] == dataset and item["internal_method"] == method)
                ]
                rows.append(row)
                _write_csv(run_root / "summary.csv", rows)
                print(
                    "DONE %s %s F1=%.6f AUPRC=%.6f" %
                    (dataset, method, row["f1"], row["auprc"]),
                    flush=True,
                )
            except Exception as error:
                failure = {
                    "dataset": dataset, "method": method,
                    "error_type": type(error).__name__, "error": str(error),
                }
                failures.append(failure)
                _write_csv(run_root / "failures.csv", failures)
                print("FAILED", dataset, method, repr(error), flush=True)
            finally:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    _write_csv(run_root / "summary.csv", rows)
    print("RESULT_DIR", run_root.resolve(), flush=True)


if __name__ == "__main__":
    main()

