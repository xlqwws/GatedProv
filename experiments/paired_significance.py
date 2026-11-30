"""Lightweight paired significance analysis for continual phase metrics.

The unit of analysis is a chronological evaluation phase.  The script uses an
exact two-sided sign-flip randomization test when at most 20 paired phases are
available, a deterministic paired bootstrap confidence interval, and Holm's
correction across the requested comparisons.  It deliberately does not treat
individual nodes/events as independent replicates.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import random
import statistics
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


PairKey = Tuple[int, int]


def _read_metric(path: str, metric: str) -> Dict[PairKey, float]:
    values: Dict[PairKey, float] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("split") != "evaluation":
                continue
            if row.get("pre_or_post") != "post_update":
                continue
            raw = row.get(metric, "")
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                values[(int(row["seed"]), int(row["phase"]))] = value
    if not values:
        raise ValueError("no finite post-update %s values in %s" % (metric, path))
    return values


def exact_sign_flip_pvalue(differences: Sequence[float]) -> float:
    """Return an exact two-sided paired randomization p-value."""

    if not differences:
        raise ValueError("differences cannot be empty")
    if len(differences) > 20:
        raise ValueError("exact test supports at most 20 paired observations")
    observed = abs(statistics.fmean(differences))
    tolerance = 1.0e-15
    exceed = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(differences)):
        permuted = abs(
            statistics.fmean(
                sign * difference
                for sign, difference in zip(signs, differences)
            )
        )
        exceed += int(permuted + tolerance >= observed)
        total += 1
    return exceed / total


def paired_bootstrap_ci(
    differences: Sequence[float],
    samples: int = 2000,
    seed: int = 2027,
) -> Tuple[float, float]:
    if not differences or samples <= 0:
        raise ValueError("differences and samples must be non-empty/positive")
    generator = random.Random(seed)
    size = len(differences)
    means = sorted(
        statistics.fmean(differences[generator.randrange(size)] for _ in range(size))
        for _ in range(samples)
    )
    lower = means[max(0, int(math.floor(0.025 * (samples - 1))))]
    upper = means[min(samples - 1, int(math.ceil(0.975 * (samples - 1))))]
    return lower, upper


def _holm_adjust(rows: List[Dict[str, object]]) -> None:
    ordered = sorted(range(len(rows)), key=lambda index: float(rows[index]["p_exact"]))
    running = 0.0
    count = len(rows)
    for rank, index in enumerate(ordered):
        adjusted = min(1.0, (count - rank) * float(rows[index]["p_exact"]))
        running = max(running, adjusted)
        rows[index]["p_holm"] = running


def compare(
    reference_path: str,
    competitors: Mapping[str, str],
    metrics: Iterable[str],
    bootstrap_samples: int,
    seed: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for metric in metrics:
        reference = _read_metric(reference_path, metric)
        for competitor_name, competitor_path in competitors.items():
            competitor = _read_metric(competitor_path, metric)
            keys = sorted(set(reference) & set(competitor))
            if not keys:
                raise ValueError("reference and %s have no paired phases" % competitor_name)
            differences = [reference[key] - competitor[key] for key in keys]
            lower, upper = paired_bootstrap_ci(
                differences, bootstrap_samples, seed + len(rows)
            )
            mean = statistics.fmean(differences)
            std = statistics.stdev(differences) if len(differences) > 1 else 0.0
            effect = (
                mean / std
                if std > 0.0
                else math.copysign(math.inf, mean) if mean != 0.0 else 0.0
            )
            rows.append(
                {
                    "metric": metric,
                    "competitor": competitor_name,
                    "paired_units": len(keys),
                    "reference_mean": statistics.fmean(reference[key] for key in keys),
                    "competitor_mean": statistics.fmean(competitor[key] for key in keys),
                    "mean_difference": mean,
                    "ci95_low": lower,
                    "ci95_high": upper,
                    "cohen_dz": effect,
                    "wins": sum(difference > 0.0 for difference in differences),
                    "ties": sum(difference == 0.0 for difference in differences),
                    "losses": sum(difference < 0.0 for difference in differences),
                    "p_exact": exact_sign_flip_pvalue(differences),
                    "p_holm": float("nan"),
                }
            )
    _holm_adjust(rows)
    return rows


def _write_csv(rows: Sequence[Mapping[str, object]], output: str) -> None:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument(
        "--competitor",
        action="append",
        required=True,
        help="NAME=phase_metrics.csv; repeat for each preregistered comparison",
    )
    parser.add_argument("--metric", action="append", default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    competitors: Dict[str, str] = {}
    for item in args.competitor:
        if "=" not in item:
            parser.error("--competitor must be NAME=PATH")
        name, path = item.split("=", 1)
        competitors[name] = path
    rows = compare(
        args.reference,
        competitors,
        args.metric or ["f1", "auprc"],
        args.bootstrap_samples,
        args.seed,
    )
    _write_csv(rows, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
