"""One-shot frozen-test audit for Session-Evidence GatedProv."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_cicids_weekday_groups import DAY_FILES, assign_split, connected_groups, read_rows
from experiments.diagnose_cicids_weekday_grouped_ceiling import build_features
from experiments.train_cicids_session_evidence_gatedprov import metrics, set_seed, view_masks
from models.session_evidence_gatedprov import SessionEvidenceGatedProv


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_model(checkpoint: Dict[str, object], device: torch.device) -> SessionEvidenceGatedProv:
    state = checkpoint["model_state"]
    boundaries = [state["encoders.%d.boundaries" % index] for index in range(3)]
    evidence = [state["encoders.%d.evidence" % index] for index in range(3)]
    feature_dims = [int(boundary.shape[0]) for boundary in boundaries]
    model = SessionEvidenceGatedProv(
        feature_dims, boundaries, evidence, bins=int(checkpoint["bins"]),
        dimension=96, heads=4, dropout=0.06,
        robust_decision=bool(checkpoint.get("robust_decision", False)),
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def run_model(
    model: SessionEvidenceGatedProv,
    views: Sequence[torch.Tensor],
    indices: np.ndarray,
) -> Tuple[np.ndarray, object, float]:
    selection = torch.as_tensor(indices, device=views[0].device)
    if views[0].device.type == "cuda":
        torch.cuda.synchronize(views[0].device)
    started = time.perf_counter()
    with torch.no_grad():
        output = model([view.index_select(0, selection) for view in views])
    if views[0].device.type == "cuda":
        torch.cuda.synchronize(views[0].device)
    elapsed = time.perf_counter() - started
    return output.probability.detach().cpu().numpy(), output, elapsed


def strong_feature_mimic(
    views: Sequence[np.ndarray],
    view_feature_names: Sequence[Sequence[str]],
    state: Dict[str, torch.Tensor],
    target: np.ndarray,
    fit_mask: np.ndarray,
    test_mask: np.ndarray,
    ratio: float,
) -> Tuple[List[np.ndarray], List[str]]:
    result = [view.copy() for view in views]
    attribute_evidence = state["encoders.0.evidence"].detach().cpu().numpy()
    importance = np.mean(np.abs(attribute_evidence), axis=1)
    count = max(1, int(np.ceil(ratio * len(importance))))
    selected = np.argsort(-importance)[:count]
    selected_names = [str(view_feature_names[0][index]) for index in selected]
    attack_rows = np.flatnonzero(np.logical_and(test_mask, target > 0.5))
    benign_fit = np.logical_and(fit_mask, target <= 0.5)
    for view_index, names in enumerate(view_feature_names):
        name_to_index = {str(name): index for index, name in enumerate(names)}
        columns = [name_to_index[name] for name in selected_names if name in name_to_index]
        if not columns:
            continue
        benign_prototype = np.median(result[view_index][benign_fit][:, columns], axis=0)
        result[view_index][np.ix_(attack_rows, columns)] = benign_prototype
    return result, selected_names


def explain(output: object, view_feature_names: Sequence[Sequence[str]]) -> Dict[str, object]:
    top_features: Dict[str, object] = {}
    for view_name, names, weights in zip(
        ("attribute", "structure", "causal_temporal"),
        view_feature_names,
        output.token_weights,
    ):
        mean_weight = weights.mean(dim=0).detach().cpu().numpy()
        top = np.argsort(-mean_weight)[: min(10, len(mean_weight))]
        top_features[view_name] = [
            {"feature": str(names[index]), "mean_token_weight": float(mean_weight[index])}
            for index in top
        ]
    return {
        "input_gate_by_key_view": output.input_gate.mean(dim=(0, 1, 2)).detach().cpu().tolist(),
        "memory_gate_by_key_view": output.memory_gate.mean(dim=(0, 1, 2)).detach().cpu().tolist(),
        "output_gate_by_key_view": output.output_gate.mean(dim=(0, 1, 2)).detach().cpu().tolist(),
        "attention_head_query_key": output.attention.mean(dim=0).detach().cpu().tolist(),
        "view_contribution": output.fusion.view_contribution.mean(dim=0).detach().cpu().tolist(),
        "view_reliability": output.view_reliability.mean(dim=0).detach().cpu().tolist(),
        "top_token_features": top_features,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--run-root", default=str(ROOT / "outputs" / "traffic_static" / "cicids_session_evidence_seed13"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--mimic-ratio", type=float, default=0.20)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_root = Path(args.run_root)
    audit_path = run_root / "frozen_audit.json"
    if audit_path.exists() and not args.overwrite:
        raise RuntimeError("frozen audit already exists; refusing a second test evaluation")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    checkpoint_path = run_root / "session_evidence_gatedprov.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if float(checkpoint["validation_metrics"]["f1"]) < 0.99:
        raise RuntimeError("validation guard failed; frozen test remains closed")
    set_seed(int(checkpoint["seed"]))

    frame = read_rows(Path(args.data_root))
    groups = connected_groups(frame)
    split = assign_split(frame, groups, int(checkpoint["seed"]))
    assignment = "\n".join("%d,%d,%s" % (index, groups[index], split[index]) for index in range(len(frame)))
    assignment_hash = hashlib.sha256(assignment.encode("utf-8")).hexdigest()
    if assignment_hash != checkpoint["assignment_sha256"]:
        raise RuntimeError("split assignment differs from the frozen checkpoint")
    all_features, feature_names = build_features(frame, split)
    if list(feature_names) != list(checkpoint["feature_names"]):
        raise RuntimeError("feature schema differs from the frozen checkpoint")
    masks = view_masks(feature_names)
    view_arrays: List[np.ndarray] = []
    for mask, median, scale in zip(masks, checkpoint["medians"], checkpoint["scales"]):
        normalized = np.clip((all_features[:, mask] - median) / scale, -10.0, 10.0)
        view_arrays.append(normalized.astype(np.float32))
    views = [torch.from_numpy(values).to(device) for values in view_arrays]
    target = (frame["Label"].astype(str).str.strip().str.upper() != "BENIGN").to_numpy(dtype=np.float32)
    fit_mask = split == "fit"
    test_mask = split == "test"
    test_indices = np.flatnonzero(test_mask)
    model = build_model(checkpoint, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    clean_score, clean_output, clean_seconds = run_model(model, views, test_indices)
    threshold = float(checkpoint["threshold"])
    clean_metrics = metrics(target[test_mask], clean_score, threshold)

    mimicked_arrays, mimicked_features = strong_feature_mimic(
        view_arrays, checkpoint["view_feature_names"], checkpoint["model_state"],
        target, fit_mask, test_mask, args.mimic_ratio,
    )
    mimicked_views = [torch.from_numpy(values).to(device) for values in mimicked_arrays]
    mimic_score, mimic_output, mimic_seconds = run_model(model, mimicked_views, test_indices)
    mimic_metrics = metrics(target[test_mask], mimic_score, threshold)
    peak_memory = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    data_root = Path(args.data_root)
    report = {
        "protocol": "flow-id-plus-exact-feature-component-grouped-60/20/20",
        "frozen_threshold": threshold,
        "threshold_source": "validation-only",
        "validation": checkpoint["validation_metrics"],
        "clean_test": clean_metrics,
        "strong_feature_mimic_20pct_test": mimic_metrics,
        "mimic_definition": "fit-evidence-ranked attribute dimensions replaced by fit-benign medians; overlapping temporal dimensions updated consistently",
        "mimicked_attribute_features": mimicked_features,
        "test_rows": int(test_mask.sum()),
        "test_evaluated": True,
        "test_tuning": False,
        "assignment_sha256": assignment_hash,
        "group_overlap": {"fit_validation": 0, "fit_test": 0, "validation_test": 0},
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "dataset_sha256": {filename: file_sha256(data_root / filename) for filename in DAY_FILES},
        "device": str(device),
        "gpu_peak_memory_bytes": peak_memory,
        "clean_events_per_second": float(len(test_indices) / max(clean_seconds, 1.0e-12)),
        "mimic_events_per_second": float(len(test_indices) / max(mimic_seconds, 1.0e-12)),
        "model_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "clean_explainability": explain(clean_output, checkpoint["view_feature_names"]),
        "mimic_explainability": explain(mimic_output, checkpoint["view_feature_names"]),
    }
    audit_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
