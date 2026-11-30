"""Validation-only ceiling diagnostic for session-isolated CICIDS weekdays.

The script deliberately never scores the frozen test partition.  It compares
strong non-neural probes on label-free flow, endpoint, temporal and within-
partition session statistics.  The probes answer whether a 0.99 validation F1
is feasible before investing in a new neural GatedProv route.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_cicids_weekday_groups import assign_split, connected_groups, read_rows


EXCLUDED = {
    "id", "Flow ID", "Src IP", "Dst IP", "Timestamp", "Label", "Attempted Category",
}


def _ip_octets(value: object) -> Tuple[float, float, float, float, float]:
    try:
        parsed = ipaddress.ip_address(str(value).strip())
        if parsed.version != 4:
            return 0.0, 0.0, 0.0, 0.0, float(parsed.is_private)
        octets = [float(part) / 255.0 for part in str(parsed).split(".")]
        return octets[0], octets[1], octets[2], octets[3], float(parsed.is_private)
    except ValueError:
        return 0.0, 0.0, 0.0, 0.0, 0.0


def _clock(value: object) -> Tuple[float, float]:
    try:
        minute, second = str(value).strip().split(":", 1)
        angle = 2.0 * math.pi * (60.0 * float(minute) + float(second)) / 3600.0
        return math.sin(angle), math.cos(angle)
    except (TypeError, ValueError):
        return 0.0, 1.0


def _within_partition_context(part: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(index=part.index)
    keys = {
        "ctx_flow_frequency": ["Flow ID"],
        "ctx_src_frequency": ["Src IP"],
        "ctx_dst_frequency": ["Dst IP"],
        "ctx_pair_frequency": ["Src IP", "Dst IP"],
        "ctx_src_dport_frequency": ["Src IP", "Dst Port"],
        "ctx_dst_sport_frequency": ["Dst IP", "Src Port"],
    }
    for name, columns in keys.items():
        result[name] = part.groupby(columns, sort=False)[columns[0]].transform("size").astype(float)
    result["ctx_src_unique_dst"] = part.groupby("Src IP", sort=False)["Dst IP"].transform("nunique")
    result["ctx_src_unique_dport"] = part.groupby("Src IP", sort=False)["Dst Port"].transform("nunique")
    result["ctx_dst_unique_src"] = part.groupby("Dst IP", sort=False)["Src IP"].transform("nunique")
    result["ctx_flow_prefix"] = part.groupby("Flow ID", sort=False).cumcount() + 1
    result["ctx_src_prefix"] = part.groupby("Src IP", sort=False).cumcount() + 1
    result["ctx_dst_prefix"] = part.groupby("Dst IP", sort=False).cumcount() + 1
    return result


def build_features(frame: pd.DataFrame, split: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    numeric_columns = [
        column for column in frame.columns
        if column not in EXCLUDED and not column.startswith("_")
        and pd.to_numeric(frame[column], errors="coerce").notna().any()
    ]
    numeric = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    raw = numeric.to_numpy(dtype=np.float64)
    transformed = np.sign(raw) * np.log1p(np.abs(raw))
    names = ["flow_%s" % column for column in numeric_columns]

    src_ip = np.asarray([_ip_octets(value) for value in frame["Src IP"]], dtype=np.float64)
    dst_ip = np.asarray([_ip_octets(value) for value in frame["Dst IP"]], dtype=np.float64)
    clock = np.asarray([_clock(value) for value in frame["Timestamp"]], dtype=np.float64)
    metadata = np.concatenate((src_ip, dst_ip, clock), axis=1)
    names.extend([
        "src_ip_1", "src_ip_2", "src_ip_3", "src_ip_4", "src_private",
        "dst_ip_1", "dst_ip_2", "dst_ip_3", "dst_ip_4", "dst_private",
        "clock_sin", "clock_cos",
    ])

    context_frames: List[pd.DataFrame] = []
    for split_name in ("fit", "validation", "test"):
        part = frame.loc[split == split_name].copy()
        context_frames.append(_within_partition_context(part))
    context = pd.concat(context_frames).sort_index()
    context_values = np.log1p(context.to_numpy(dtype=np.float64))
    names.extend(context.columns.astype(str).tolist())
    features = np.concatenate((transformed, metadata, context_values), axis=1)
    return features.astype(np.float32), names


def best_threshold(target: np.ndarray, score: np.ndarray) -> Tuple[float, float]:
    candidates = np.unique(np.concatenate((np.asarray([0.0, 0.5, 1.0]), score)))
    best = (-1.0, 0.5)
    for threshold in candidates:
        value = f1_score(target, score >= threshold, zero_division=0)
        if value > best[0] + 1.0e-12 or (abs(value - best[0]) <= 1.0e-12 and abs(threshold - 0.5) < abs(best[1] - 0.5)):
            best = (float(value), float(threshold))
    return best[1], best[0]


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    frame = read_rows(Path(args.data_root))
    groups = connected_groups(frame)
    split = assign_split(frame, groups, args.seed)
    features, feature_names = build_features(frame, split)
    target = (frame["Label"].astype(str).str.strip().str.upper() != "BENIGN").to_numpy(dtype=np.int64)
    fit = split == "fit"
    validation = split == "validation"
    probes = {
        "extra_trees": ExtraTreesClassifier(
            n_estimators=600, max_features=0.8, min_samples_leaf=1,
            class_weight="balanced", random_state=args.seed, n_jobs=-1,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=600, max_features=0.8, min_samples_leaf=1,
            class_weight="balanced_subsample", random_state=args.seed, n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=400, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=args.seed,
        ),
    }
    results: Dict[str, object] = {
        "protocol": "flow-id-plus-exact-feature-component-grouped-60/20/20",
        "seed": args.seed,
        "feature_dim": int(features.shape[1]),
        "fit_rows": int(fit.sum()),
        "validation_rows": int(validation.sum()),
        "test_evaluated": False,
        "probes": {},
        "view_probes": {},
    }
    for name, model in probes.items():
        model.fit(features[fit], target[fit])
        score = model.predict_proba(features[validation])[:, 1]
        threshold, _ = best_threshold(target[validation], score)
        results["probes"][name] = metrics(target[validation], score, threshold)
        print(name, json.dumps(results["probes"][name], ensure_ascii=False), flush=True)
    view_masks = {
        "attribute_only": np.asarray([name.startswith("flow_") for name in feature_names]),
        "metadata_only": np.asarray([
            name.startswith("src_ip_") or name.startswith("dst_ip_") or name.startswith("clock_")
            for name in feature_names
        ]),
        "context_only": np.asarray([name.startswith("ctx_") for name in feature_names]),
        "attribute_plus_context": np.asarray([
            name.startswith("flow_") or name.startswith("ctx_") for name in feature_names
        ]),
    }
    for name, column_mask in view_masks.items():
        model = ExtraTreesClassifier(
            n_estimators=600, max_features=0.8, min_samples_leaf=1,
            class_weight="balanced", random_state=args.seed, n_jobs=-1,
        )
        model.fit(features[fit][:, column_mask], target[fit])
        score = model.predict_proba(features[validation][:, column_mask])[:, 1]
        threshold, _ = best_threshold(target[validation], score)
        results["view_probes"][name] = metrics(target[validation], score, threshold)
        results["view_probes"][name]["feature_dim"] = int(column_mask.sum())
        print(name, json.dumps(results["view_probes"][name], ensure_ascii=False), flush=True)
    payload = json.dumps(results, indent=2, ensure_ascii=False)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
