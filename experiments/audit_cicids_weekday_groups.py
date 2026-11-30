"""Audit leakage-resistant grouping for the compact CICIDS weekday exports.

This script is intentionally label-aware only for reporting split coverage.  It
never uses labels to construct features.  A union-find component joins rows
that share either a Flow ID or an exact label-free flow-statistics signature,
so near-duplicate sessions cannot straddle train, validation and test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


DAY_FILES = ("monday.csv", "tuesday.csv", "wednesday.csv", "thursday.csv", "friday.csv")
NON_FEATURE_COLUMNS = {
    "id", "Flow ID", "Src IP", "Dst IP", "Timestamp", "Label", "Attempted Category"
}


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.int8)

    def find(self, item: int) -> int:
        parent = int(self.parent[item])
        if parent != item:
            self.parent[item] = self.find(parent)
        return int(self.parent[item])

    def union(self, left: int, right: int) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def read_rows(root: Path) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for day_index, filename in enumerate(DAY_FILES):
        frame = pd.read_csv(root / filename, low_memory=False)
        frame.columns = frame.columns.astype(str).str.strip()
        frame = frame.dropna(subset=["Flow ID", "Src IP", "Dst IP", "Timestamp", "Label"])
        frame = frame.reset_index(drop=True)
        frame["_day"] = filename[:-4] if filename.endswith(".csv") else filename
        frame["_day_index"] = day_index
        frame["_row_in_day"] = np.arange(len(frame), dtype=np.int64)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def exact_feature_signature(frame: pd.DataFrame) -> np.ndarray:
    columns = [column for column in frame.columns if column not in NON_FEATURE_COLUMNS and not column.startswith("_")]
    # String canonicalization preserves exact duplicates without floating-point
    # rounding choices. Endpoint and port identity are already represented by
    # Flow ID grouping and are excluded from this second duplicate safeguard.
    canonical = frame.loc[:, columns].astype(str).apply(lambda column: column.str.strip())
    hashes = pd.util.hash_pandas_object(canonical, index=False).to_numpy(dtype=np.uint64)
    return hashes


def connected_groups(frame: pd.DataFrame) -> np.ndarray:
    union_find = UnionFind(len(frame))
    first_flow: Dict[str, int] = {}
    first_signature: Dict[int, int] = {}
    signatures = exact_feature_signature(frame)
    for index, (flow_id, signature) in enumerate(zip(frame["Flow ID"].astype(str), signatures)):
        previous = first_flow.setdefault(flow_id.strip(), index)
        union_find.union(index, previous)
        previous_signature = first_signature.setdefault(int(signature), index)
        union_find.union(index, previous_signature)
    roots = np.asarray([union_find.find(index) for index in range(len(frame))], dtype=np.int64)
    _, dense = np.unique(roots, return_inverse=True)
    return dense.astype(np.int64)


def assign_split(frame: pd.DataFrame, groups: np.ndarray, seed: int) -> np.ndarray:
    target = (frame["Label"].astype(str).str.strip().str.upper() != "BENIGN").to_numpy(dtype=np.int64)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fit_val_index, test_index = next(outer.split(np.zeros(len(frame)), target, groups))
    inner_groups = groups[fit_val_index]
    inner_target = target[fit_val_index]
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + 1)
    fit_rel, validation_rel = next(
        inner.split(np.zeros(len(fit_val_index)), inner_target, inner_groups)
    )
    split = np.full(len(frame), "test", dtype=object)
    split[fit_val_index[fit_rel]] = "fit"
    split[fit_val_index[validation_rel]] = "validation"
    split[test_index] = "test"
    return split


def summarize(frame: pd.DataFrame, groups: np.ndarray, split: np.ndarray) -> Dict[str, object]:
    result: Dict[str, object] = {
        "rows": int(len(frame)),
        "flow_ids": int(frame["Flow ID"].astype(str).nunique()),
        "connected_groups": int(np.unique(groups).size),
        "mixed_label_groups": 0,
        "splits": {},
    }
    label_per_group = frame.assign(_group=groups).groupby("_group", sort=False)["Label"].nunique()
    result["mixed_label_groups"] = int((label_per_group > 1).sum())
    for name in ("fit", "validation", "test"):
        mask = split == name
        labels = frame.loc[mask, "Label"].astype(str).str.strip()
        result["splits"][name] = {
            "rows": int(mask.sum()),
            "groups": int(np.unique(groups[mask]).size),
            "benign": int(labels.str.upper().eq("BENIGN").sum()),
            "attack": int((~labels.str.upper().eq("BENIGN")).sum()),
            "classes": {str(key): int(value) for key, value in labels.value_counts().sort_index().items()},
        }
    split_sets = {
        name: set(groups[split == name].tolist()) for name in ("fit", "validation", "test")
    }
    result["group_overlap"] = {
        "fit_validation": len(split_sets["fit"] & split_sets["validation"]),
        "fit_test": len(split_sets["fit"] & split_sets["test"]),
        "validation_test": len(split_sets["validation"] & split_sets["test"]),
    }
    assignment = "\n".join(f"{index},{groups[index]},{split[index]}" for index in range(len(frame)))
    result["assignment_sha256"] = hashlib.sha256(assignment.encode("utf-8")).hexdigest()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    frame = read_rows(Path(args.data_root))
    groups = connected_groups(frame)
    split = assign_split(frame, groups, args.seed)
    report = summarize(frame, groups, split)
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
