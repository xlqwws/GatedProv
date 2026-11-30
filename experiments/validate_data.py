"""Validate a real audit-event JSONL file before launching experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from data import event_schema_from_mapping, validate_jsonl
from experiments.common import DEFAULT_CONFIG_PATH, load_config


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument(
        "--input",
        default=None,
        help="Override data.input_path from the YAML configuration.",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Optional path for the machine-readable JSON report.",
    )
    parser.add_argument("--max-errors", type=int, default=20)
    parser.add_argument(
        "--fail-on-order",
        action="store_true",
        help="Return a failure code when the source file is not chronological.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argument_parser().parse_args(argv)
    config = load_config(args.config)
    data_config = config["data"]
    input_path = args.input or data_config["input_path"]
    schema = event_schema_from_mapping(data_config.get("schema"))
    report = validate_jsonl(input_path, schema=schema, max_errors=args.max_errors)
    rendered = json.dumps(report.to_dict(), indent=2, sort_keys=True)
    print(rendered)
    if args.report is not None:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered + "\n", encoding="utf-8")
    if not report.is_valid:
        return 2
    if args.fail_on_order and report.timestamp_inversions:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
