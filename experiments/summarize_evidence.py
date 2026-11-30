"""Create one auditable table from completed phase-wise experiment CSVs."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


KEYS = ("seed", "method", "strategy", "ablation")


def _finite(values: Iterable[str]) -> List[float]:
    result = []
    for value in values:
        number = float(value)
        if math.isfinite(number):
            result.append(number)
    return result


def _mean(rows: Sequence[Mapping[str, str]], column: str) -> float:
    values = _finite(row[column] for row in rows)
    return mean(values) if values else float("nan")


def _sum_true(rows: Sequence[Mapping[str, str]], column: str) -> int:
    return sum(float(row.get(column, "nan")) == 1.0 for row in rows)


def summarize(label: str, directory: Path) -> List[Dict[str, object]]:
    with (directory / "phase_metrics.csv").open(newline="", encoding="utf-8") as handle:
        phase_rows = list(csv.DictReader(handle))
    with (directory / "continual_summary.csv").open(newline="", encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))
    summary_by_key = {
        tuple(row[key] for key in KEYS): row for row in summary_rows
    }
    grouped: Dict[Tuple[str, ...], List[Mapping[str, str]]] = defaultdict(list)
    for row in phase_rows:
        if row["split"] == "evaluation" and row["pre_or_post"] == "post_update":
            grouped[tuple(row[key] for key in KEYS)].append(row)
    multiple = len(grouped) > 1
    output = []
    for key, rows in sorted(grouped.items()):
        summary = summary_by_key[key]
        method_label = label + ("__" + key[1] if multiple else "")
        output.append(
            {
                "experiment": method_label,
                "seed": key[0],
                "method": key[1],
                "strategy": key[2],
                "ablation": key[3],
                "precision": _mean(rows, "precision"),
                "recall": _mean(rows, "recall"),
                "average_continual_f1": float(summary["average_continual_f1"]),
                "worst_phase_f1": float(summary["worst_phase_f1"]),
                "mcc": _mean(rows, "mcc"),
                "far": _mean(rows, "far"),
                "average_adaptation_gain": float(summary["average_adaptation_gain"]),
                "final_forgetting": float(summary["final_forgetting"]),
                "average_forgetting": float(summary["average_forgetting"]),
                "detection_delay": _mean(rows, "detection_delay"),
                "gpu_peak_mb": max(_finite(row["gpu_peak_mb"] for row in rows)),
                "events_per_second": _mean(rows, "events_per_second"),
                "end_to_end_events_per_second": _mean(
                    rows, "end_to_end_events_per_second"
                ),
                "adaptation_seconds_per_phase": _mean(rows, "adaptation_seconds"),
                "trainable_parameters": max(
                    int(row["trainable_parameters"]) for row in rows
                ),
                "accepted_model_updates": _sum_true(rows, "model_update_accepted"),
                "accepted_prototype_adapter_updates": _sum_true(
                    rows, "prototype_adapter_update_accepted"
                ),
                "num_phases": int(summary["num_phases"]),
                "source_directory": str(directory.resolve()),
            }
        )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="LABEL=completed_output_directory",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    records: List[Dict[str, object]] = []
    for item in args.run:
        if "=" not in item:
            parser.error("--run must be LABEL=directory")
        label, raw_directory = item.split("=", 1)
        records.extend(summarize(label, Path(raw_directory)))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
