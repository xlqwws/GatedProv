"""Stably sort canonical audit-event JSONL with bounded memory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from data.external_sort import stable_sort_jsonl


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--timestamp-field", default="timestamp")
    parser.add_argument("--chunk-events", type=int, default=250000)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--report", default=None)
    args = parser.parse_args(argv)
    stats = stable_sort_jsonl(
        args.input,
        args.output,
        timestamp_field=args.timestamp_field,
        chunk_events=args.chunk_events,
        overwrite=args.overwrite,
    )
    rendered = json.dumps(stats.to_dict(), indent=2, sort_keys=True)
    print(rendered)
    if args.report is not None:
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
