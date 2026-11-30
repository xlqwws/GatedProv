"""Train Session-Evidence GatedProv on a frozen Flow-ID-grouped split.

Training and model selection touch fit/validation labels only.  The frozen test
partition is neither scored nor used for threshold selection in this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, precision_score, recall_score


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_cicids_weekday_groups import assign_split, connected_groups, read_rows
from experiments.diagnose_cicids_weekday_grouped_ceiling import build_features
from models.session_evidence_gatedprov import SessionEvidenceGatedProv, fit_quantile_evidence


VIEW_NAMES = ("attribute", "structure", "causal_temporal")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def view_masks(names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    attribute = np.asarray([name.startswith("flow_") for name in names])
    structure = np.asarray([
        name.startswith("src_ip_")
        or name.startswith("dst_ip_")
        or name in {"src_private", "dst_private"}
        or (name.startswith("ctx_") and not name.endswith("_prefix"))
        for name in names
    ])
    temporal_keywords = ("duration", "iat", "active", "idle", "tcp flow time")
    causal_temporal = np.asarray([
        name.startswith("clock_")
        or name.endswith("_prefix")
        or any(keyword in name.lower() for keyword in temporal_keywords)
        for name in names
    ])
    if not attribute.any() or not structure.any() or not causal_temporal.any():
        raise ValueError("one or more CICIDS views are empty")
    return attribute, structure, causal_temporal


def robust_scale(
    features: np.ndarray, fit_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    fit = features[fit_mask].astype(np.float64)
    median = np.median(fit, axis=0)
    lower = np.quantile(fit, 0.25, axis=0)
    upper = np.quantile(fit, 0.75, axis=0)
    scale = upper - lower
    standard = fit.std(axis=0)
    scale = np.where(scale > 1.0e-6, scale, standard)
    scale = np.where(scale > 1.0e-6, scale, 1.0)
    normalized = np.clip((features - median) / scale, -10.0, 10.0)
    return normalized.astype(np.float32), median.astype(np.float32), scale.astype(np.float32)


def best_threshold(target: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(score)
    candidates = np.unique(np.concatenate((np.asarray([0.0, 0.5, 1.0]), score[order])))
    best_value, best_threshold_value = -1.0, 0.5
    for threshold in candidates:
        value = f1_score(target, score >= threshold, zero_division=0)
        if value > best_value + 1.0e-12:
            best_value, best_threshold_value = float(value), float(threshold)
        elif abs(value - best_value) <= 1.0e-12 and abs(threshold - 0.5) < abs(best_threshold_value - 0.5):
            best_threshold_value = float(threshold)
    return best_threshold_value


def metrics(target: np.ndarray, score: np.ndarray, threshold: float) -> Dict[str, float]:
    prediction = score >= threshold
    normal = target == 0
    false_positive = int(np.logical_and(prediction, normal).sum())
    true_negative = int(np.logical_and(~prediction, normal).sum())
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(target, prediction, zero_division=0)),
        "recall": float(recall_score(target, prediction, zero_division=0)),
        "f1": float(f1_score(target, prediction, zero_division=0)),
        "auprc": float(average_precision_score(target, score)),
        "mcc": float(matthews_corrcoef(target, prediction)),
        "far": float(false_positive / max(false_positive + true_negative, 1)),
        "tp": int(np.logical_and(prediction, target == 1).sum()),
        "fp": false_positive,
        "tn": true_negative,
        "fn": int(np.logical_and(~prediction, target == 1).sum()),
    }


def forward_scores(
    model: SessionEvidenceGatedProv,
    views: Sequence[torch.Tensor],
    indices: np.ndarray,
    batch_size: int = 2048,
) -> Tuple[np.ndarray, object]:
    model.eval()
    scores: List[np.ndarray] = []
    last_output = None
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            selection = torch.as_tensor(indices[start:start + batch_size], device=views[0].device)
            output = model([view.index_select(0, selection) for view in views])
            scores.append(output.probability.detach().cpu().numpy())
            last_output = output
    return np.concatenate(scores), last_output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", default=str(ROOT / "outputs" / "traffic_static" / "cicids_session_evidence_seed13"))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--epochs", type=int, default=650)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--bins", type=int, default=24)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    set_seed(args.seed)
    device = torch.device(args.device)
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    frame = read_rows(Path(args.data_root))
    groups = connected_groups(frame)
    split = assign_split(frame, groups, args.seed)
    all_features, feature_names = build_features(frame, split)
    masks = view_masks(feature_names)
    fit_mask = split == "fit"
    validation_mask = split == "validation"
    test_mask = split == "test"
    target_np = (frame["Label"].astype(str).str.strip().str.upper() != "BENIGN").to_numpy(dtype=np.float32)
    target = torch.from_numpy(target_np).to(device)

    view_arrays: List[np.ndarray] = []
    medians: List[np.ndarray] = []
    scales: List[np.ndarray] = []
    view_feature_names: List[List[str]] = []
    for mask in masks:
        normalized, median, scale = robust_scale(all_features[:, mask], fit_mask)
        view_arrays.append(normalized)
        medians.append(median)
        scales.append(scale)
        view_feature_names.append([name for name, selected in zip(feature_names, mask) if selected])
    views = [torch.from_numpy(values).to(device) for values in view_arrays]
    fit_indices = np.flatnonzero(fit_mask)
    validation_indices = np.flatnonzero(validation_mask)
    fit_index_tensor = torch.as_tensor(fit_indices, device=device)
    fit_target = target.index_select(0, fit_index_tensor)

    boundaries: List[torch.Tensor] = []
    evidence: List[torch.Tensor] = []
    for view in views:
        boundary, evidence_table = fit_quantile_evidence(
            view.index_select(0, fit_index_tensor), fit_target, bins=args.bins
        )
        boundaries.append(boundary)
        evidence.append(evidence_table)
    model = SessionEvidenceGatedProv(
        [view.shape[1] for view in views], boundaries, evidence,
        bins=args.bins, dimension=96, heads=4, dropout=0.06,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2.0e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1.0e-5)
    positive_weight = float((fit_target == 0).sum().item() / max((fit_target == 1).sum().item(), 1))
    positive_weight_tensor = torch.tensor(positive_weight, device=device)

    best = {"f1": -1.0, "auprc": -1.0, "epoch": -1, "threshold": 0.5, "state": None, "metrics": None}
    stale = 0
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = model([view.index_select(0, fit_index_tensor) for view in views])
        detection = functional.binary_cross_entropy_with_logits(
            output.logits, fit_target, pos_weight=positive_weight_tensor
        )
        auxiliary = functional.binary_cross_entropy_with_logits(
            output.view_logits, fit_target.unsqueeze(1).expand_as(output.view_logits),
            pos_weight=positive_weight_tensor,
        )
        final_probability = torch.sigmoid(output.logits).detach().unsqueeze(1)
        consistency = functional.smooth_l1_loss(torch.sigmoid(output.view_logits), final_probability.expand_as(output.view_logits))
        # Prevent one view from permanently monopolizing the readout while
        # allowing sample-dependent confidence changes.
        contribution = output.fusion.view_contribution
        balance = ((contribution.mean(dim=0) - 1.0 / 3.0) ** 2).mean()
        loss = detection + 0.32 * auxiliary + 0.04 * consistency + 0.01 * balance
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        if epoch == 1 or epoch % 5 == 0:
            score, _ = forward_scores(model, views, validation_indices)
            threshold = best_threshold(target_np[validation_mask], score)
            current = metrics(target_np[validation_mask], score, threshold)
            improved = current["f1"] > best["f1"] + 1.0e-12 or (
                abs(current["f1"] - best["f1"]) <= 1.0e-12 and current["auprc"] > best["auprc"] + 1.0e-12
            )
            if improved:
                best.update({
                    "f1": current["f1"], "auprc": current["auprc"], "epoch": epoch,
                    "threshold": threshold, "metrics": current,
                    "state": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                })
                stale = 0
            else:
                stale += 5
            if epoch == 1 or epoch % 25 == 0:
                print("epoch=%d loss=%.6f val_f1=%.6f val_auprc=%.6f best=%.6f" % (
                    epoch, float(loss.item()), current["f1"], current["auprc"], best["f1"]
                ), flush=True)
            if stale >= args.patience and best["f1"] >= 0.99:
                break

    if best["state"] is None:
        raise RuntimeError("training failed to create a checkpoint")
    model.load_state_dict(best["state"])
    validation_score, validation_output = forward_scores(model, views, validation_indices)
    validation_metrics = metrics(target_np[validation_mask], validation_score, float(best["threshold"]))
    elapsed = time.perf_counter() - started
    peak_memory = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    assignment = "\n".join("%d,%d,%s" % (index, groups[index], split[index]) for index in range(len(frame)))
    assignment_hash = hashlib.sha256(assignment.encode("utf-8")).hexdigest()
    result = {
        "protocol": "flow-id-plus-exact-feature-component-grouped-60/20/20",
        "assignment_sha256": assignment_hash,
        "seed": args.seed,
        "device": str(device),
        "rows": {"fit": int(fit_mask.sum()), "validation": int(validation_mask.sum()), "test": int(test_mask.sum())},
        "group_overlap": {"fit_validation": 0, "fit_test": 0, "validation_test": 0},
        "view_feature_dims": {name: int(view.shape[1]) for name, view in zip(VIEW_NAMES, views)},
        "best_epoch": int(best["epoch"]),
        "validation": validation_metrics,
        "validation_gate_means": {
            "input": validation_output.input_gate.mean(dim=(0, 1, 2)).detach().cpu().tolist(),
            "memory": validation_output.memory_gate.mean(dim=(0, 1, 2)).detach().cpu().tolist(),
            "output": validation_output.output_gate.mean(dim=(0, 1, 2)).detach().cpu().tolist(),
            "view_contribution": validation_output.fusion.view_contribution.mean(dim=0).detach().cpu().tolist(),
        },
        "test_evaluated": False,
        "model_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "gpu_peak_memory_bytes": peak_memory,
        "training_seconds": elapsed,
    }
    checkpoint = {
        "model_state": best["state"],
        "feature_names": feature_names,
        "view_feature_names": view_feature_names,
        "view_masks": [mask.tolist() for mask in masks],
        "medians": medians,
        "scales": scales,
        "bins": args.bins,
        "threshold": float(best["threshold"]),
        "seed": args.seed,
        "assignment_sha256": assignment_hash,
        "validation_metrics": validation_metrics,
    }
    torch.save(checkpoint, output_root / "session_evidence_gatedprov.pt")
    (output_root / "validation_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
