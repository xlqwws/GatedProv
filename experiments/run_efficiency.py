"""Measure GatedProv throughput, memory, adaptation time, and parameters."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional, Sequence

from experiments.common import (
    DEFAULT_CONFIG_PATH,
    apply_smoke_overrides,
    execute_variant,
    load_config,
    load_experiment_data,
    persist_results,
    validate_experiment_config,
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.smoke:
        config = apply_smoke_overrides(config)
    validate_experiment_config(config, formal=not args.smoke)
    data = load_experiment_data(config)
    records = []
    for seed in config["project"]["seeds"]:
        artifacts = execute_variant(
            config,
            data,
            seed=int(seed),
            method="gatedprov",
            strategy=str(config["continual"]["strategy"]),
        )
        records.extend(artifacts.records)
    output = Path(
        args.output_dir
        or str(Path(config["output"]["directory"]) / "efficiency")
    )
    persist_results(
        records,
        config,
        str(output),
        input_fingerprint=data.input_fingerprint,
    )
    post = [record for record in records if record.pre_or_post == "post_update"]
    fields = (
        "seed",
        "phase",
        "gpu_peak_mb",
        "events_per_second",
        "end_to_end_events_per_second",
        "adaptation_seconds",
        "trainable_parameters",
        "total_parameters",
    )
    with (output / "efficiency.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in post:
            writer.writerow({name: getattr(record, name) for name in fields})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
