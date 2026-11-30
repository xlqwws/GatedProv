"""Run connection-aware GatedProv on CICIDS2017-improved weekday flows."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.cicids_improved_adapter import load_cicids_improved_split
from experiments.run_traffic_six import run_one, save_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "gatedprov_cicids_improved.yaml"),
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--variant", default="raw_dynamic_joint")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    protocol = config["data"]["blocked_static"]
    split = load_cicids_improved_split(
        args.data_root,
        block_size=int(protocol["block_size"]),
        fit_blocks=int(protocol["fit_blocks"]),
        validation_blocks=int(protocol["validation_blocks"]),
        test_blocks=int(protocol["test_blocks"]),
    )
    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = ROOT / str(config["output"]["root"]) / run_name
    run_root.mkdir(parents=True, exist_ok=True)
    resolved = dict(config)
    resolved["resolved_data_root"] = str(Path(args.data_root).resolve())
    (run_root / "resolved_config.json").write_text(
        json.dumps(resolved, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    result = run_one(
        "cicids2017",
        args.variant,
        config,
        torch.device(args.device),
        run_root,
        epochs_override=args.epochs,
        quick=args.quick,
        split_override=split,
        protocol_override=(
            "label_independent_blocked_static_3fit_1validation_1test_no_shuffle"
            "_block%d" % int(protocol["block_size"])
        ),
    )
    save_csv(run_root / "summary.csv", [result])
    print("Results: %s" % (run_root / "summary.csv"), flush=True)


if __name__ == "__main__":
    main()
