"""Convert DARPA TC CDM18 JSON or tar.gz archives to GatedProv JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from data.adapters import convert_cdm18


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ground-truth", action="append", default=[])
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--timestamp-scale", type=float, default=1.0e-9)
    parser.add_argument("--keep-subject-direction", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--report", default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argument_parser().parse_args(argv)
    stats = convert_cdm18(
        input_paths=args.input,
        output_path=args.output,
        ground_truth_paths=args.ground_truth,
        max_events=args.max_events,
        timestamp_scale=args.timestamp_scale,
        normalize_direction=not args.keep_subject_direction,
        overwrite=args.overwrite,
    )
    rendered = json.dumps(stats.to_dict(), indent=2, sort_keys=True)
    print(rendered)
    if args.report is not None:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
