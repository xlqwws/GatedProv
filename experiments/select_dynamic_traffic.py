"""Validation-only safe activation of dynamic consistency/fusion checkpoints."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List


def read_rows(path: Path) -> Dict[str, Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return {row["dataset"]: row for row in csv.DictReader(stream)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--dynamic", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    baseline = read_rows(Path(args.baseline))
    dynamic = read_rows(Path(args.dynamic))
    selected: List[Dict[str, str]] = []
    for dataset, base_row in baseline.items():
        dynamic_row = dynamic[dataset]
        use_dynamic = float(dynamic_row["validation_auprc"]) > float(
            base_row["validation_auprc"]
        )
        chosen = dict(dynamic_row if use_dynamic else base_row)
        chosen["selected_variant"] = "dynamic_joint" if use_dynamic else "baseline"
        chosen["selection_criterion"] = "higher_validation_auprc"
        for metric in ("f1", "auprc", "mcc", "far"):
            chosen["delta_test_" + metric] = str(
                float(dynamic_row["test_" + metric])
                - float(base_row["test_" + metric])
            )
        selected.append(chosen)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected[0].keys()))
        writer.writeheader()
        writer.writerows(selected)
    print("selected results: %s" % output)


if __name__ == "__main__":
    main()
