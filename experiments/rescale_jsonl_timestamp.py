"""Stream a canonical JSONL file while applying a positive timestamp scale."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--timestamp-field", default="timestamp")
    parser.add_argument("--divisor", type=float, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--report", default=None)
    args = parser.parse_args(argv)
    if args.divisor <= 0.0:
        parser.error("--divisor must be positive")
    source = Path(args.input)
    destination = Path(args.output)
    if destination.exists() and not args.overwrite:
        parser.error("output exists; pass --overwrite to replace it")
    destination.parent.mkdir(parents=True, exist_ok=True)
    records = 0
    minimum = None
    maximum = None
    inversions = 0
    previous = None
    with source.open("r", encoding="utf-8") as input_stream, destination.open(
        "w", encoding="utf-8"
    ) as output_stream:
        for line_number, line in enumerate(input_stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if args.timestamp_field not in row:
                raise ValueError(
                    "missing %s at line %d" % (args.timestamp_field, line_number)
                )
            timestamp = float(row[args.timestamp_field]) / args.divisor
            row[args.timestamp_field] = timestamp
            if previous is not None and timestamp < previous:
                inversions += 1
            previous = timestamp
            minimum = timestamp if minimum is None else min(minimum, timestamp)
            maximum = timestamp if maximum is None else max(maximum, timestamp)
            output_stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            records += 1
    report = {
        "input": str(source.resolve()),
        "output": str(destination.resolve()),
        "records": records,
        "divisor": args.divisor,
        "timestamp_unit": "seconds" if args.divisor == 1_000_000_000.0 else "scaled",
        "min_timestamp": minimum,
        "max_timestamp": maximum,
        "timestamp_inversions": inversions,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.report is not None:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
