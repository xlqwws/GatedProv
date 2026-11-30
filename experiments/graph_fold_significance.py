"""Paired fold-level statistics for graph-level external experiments."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from experiments.paired_significance import exact_sign_flip_pvalue, paired_bootstrap_ci


def _holm(rows: List[Dict[str, object]]) -> None:
    order = sorted(range(len(rows)), key=lambda index: float(rows[index]["p_exact"]))
    running = 0.0
    for rank, index in enumerate(order):
        adjusted = min(1.0, (len(rows) - rank) * float(rows[index]["p_exact"]))
        running = max(running, adjusted)
        rows[index]["p_holm"] = running


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-metrics", action="append", required=True)
    parser.add_argument("--reference", default="gatedprov")
    parser.add_argument("--competitor", action="append", default=None)
    parser.add_argument("--metric", action="append", default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    competitors = args.competitor or ["average"]
    metrics = args.metric or ["f1", "auprc"]
    values: Dict[Tuple[str, str, int, str], float] = {}
    for path in args.fold_metrics:
        with Path(path).open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                for metric in metrics:
                    value = float(row[metric])
                    if math.isfinite(value):
                        values[(row["dataset"], row["fusion"], int(row["fold"]), metric)] = value
    datasets = sorted({key[0] for key in values})
    rows: List[Dict[str, object]] = []
    for dataset in datasets:
        for metric in metrics:
            reference = {
                fold: value for (name, fusion, fold, field), value in values.items()
                if name == dataset and fusion == args.reference and field == metric
            }
            for competitor in competitors:
                comparison = {
                    fold: value for (name, fusion, fold, field), value in values.items()
                    if name == dataset and fusion == competitor and field == metric
                }
                folds = sorted(set(reference) & set(comparison))
                differences = [reference[fold] - comparison[fold] for fold in folds]
                if not differences:
                    raise ValueError("no paired folds for %s/%s" % (dataset, competitor))
                lower, upper = paired_bootstrap_ci(
                    differences, args.bootstrap_samples, args.seed + len(rows)
                )
                mean = statistics.fmean(differences)
                std = statistics.stdev(differences) if len(differences) > 1 else 0.0
                rows.append(
                    {
                        "dataset": dataset,
                        "metric": metric,
                        "reference": args.reference,
                        "competitor": competitor,
                        "paired_folds": len(folds),
                        "reference_mean": statistics.fmean(reference[fold] for fold in folds),
                        "competitor_mean": statistics.fmean(comparison[fold] for fold in folds),
                        "mean_difference": mean,
                        "ci95_low": lower,
                        "ci95_high": upper,
                        "cohen_dz": mean / std if std > 0.0 else 0.0,
                        "wins": sum(value > 0.0 for value in differences),
                        "ties": sum(value == 0.0 for value in differences),
                        "losses": sum(value < 0.0 for value in differences),
                        "p_exact": exact_sign_flip_pvalue(differences),
                        "p_holm": float("nan"),
                    }
                )
    _holm(rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
