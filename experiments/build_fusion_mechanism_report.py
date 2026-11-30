"""Build paper-facing fusion mechanism tables without altering audit CSVs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable, Mapping, Sequence


EXCLUDED_PRESENTATION_CONTROLS = {"standard mha", "standard_mha"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty mechanism table: %s" % path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def is_presentation_control(value: str) -> bool:
    return value.strip().lower() in EXCLUDED_PRESENTATION_CONTROLS


def select_columns(
    rows: Iterable[Mapping[str, str]], columns: Sequence[str]
) -> list[dict[str, str]]:
    return [{column: row[column] for column in columns} for row in rows]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/continual"),
    )
    args = parser.parse_args(argv)
    directory = args.results_dir

    fusion = [
        row
        for row in read_rows(directory / "formal_fusion_baselines.csv")
        if not is_presentation_control(row["method"])
    ]
    write_rows(directory / "fusion_baselines_main.csv", fusion)

    ablation_columns = (
        "ablation",
        "average_continual_f1",
        "delta_f1_vs_full",
        "average_continual_auprc",
        "delta_auprc_vs_full",
        "worst_phase_f1",
        "worst_phase_auprc",
        "average_ece",
    )
    ablations = [
        row
        for row in read_rows(directory / "intervention_ablation_results.csv")
        if not is_presentation_control(row["ablation"])
    ]
    write_rows(
        directory / "mechanism_ablation_main.csv",
        select_columns(ablations, ablation_columns),
    )

    drift = [
        row
        for row in read_rows(directory / "gate_drift_reliability_results.csv")
        if not is_presentation_control(row["variant"])
    ]
    write_rows(directory / "gate_drift_mechanism_main.csv", drift)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
