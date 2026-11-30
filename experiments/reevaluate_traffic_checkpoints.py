"""Re-evaluate trained traffic checkpoints with the current validation protocol."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.traffic_graph_adapter import TRAFFIC_DATASETS, load_paper9_split
from experiments.run_traffic_six import (
    build_model,
    evaluate,
    flow_classification_metrics,
    save_csv,
    select_threshold,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "gatedprov_traffic_six.yaml")
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device(args.device)
    rows = []
    for dataset in config["data"]["datasets"]:
        if dataset not in TRAFFIC_DATASETS:
            raise ValueError("unknown traffic dataset: %s" % dataset)
        split = load_paper9_split(
            str(config["data"]["graph_root"]),
            dataset,
            float(config["data"]["validation_fraction"]),
        )
        model = build_model(split, config, args.variant).to(device)
        checkpoint = (
            Path(args.checkpoint_root) / dataset / args.variant / "best_model.pt"
        )
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        val_score, _, val_normal, val_attack, _, _ = evaluate(
            model, split.validation, device
        )
        threshold, val_metrics = select_threshold(
            val_normal, val_attack, val_score
        )
        test_score, _, test_normal, test_attack, _, statistics = evaluate(
            model, split.test, device
        )
        test_metrics = flow_classification_metrics(
            test_normal, test_attack, test_score, threshold
        )
        row = {
            "dataset": dataset,
            "variant": args.variant,
            "validation_threshold": threshold,
            **{"validation_" + key: value for key, value in val_metrics.items()},
            **{"test_" + key: value for key, value in test_metrics.items()},
            **{"test_" + key: value for key, value in statistics.items()},
        }
        rows.append(row)
        print(
            "%s: F1=%.6f AUPRC=%.6f MCC=%.6f FAR=%.6f"
            % (
                dataset,
                test_metrics["f1"],
                test_metrics["auprc"],
                test_metrics["mcc"],
                test_metrics["far"],
            ),
            flush=True,
        )
    save_csv(Path(args.output), rows)


if __name__ == "__main__":
    main()
