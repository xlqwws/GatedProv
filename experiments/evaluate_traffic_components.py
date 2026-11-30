"""Evaluate graph, raw-expert, and joint traffic scores without test tuning."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
import yaml
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.traffic_graph_adapter import TrafficWindow, load_paper9_split
from experiments.run_traffic_six import (
    build_model,
    flow_classification_metrics,
    select_threshold,
)
from models.dual_timescale_tgn import DHTTGNState


@torch.no_grad()
def collect(model, windows: Sequence[TrafficWindow], device: torch.device):
    model.eval()
    state: Optional[DHTTGNState] = None
    joint: List[Tensor] = []
    graph: List[Tensor] = []
    raw: List[Tensor] = []
    normal: List[Tensor] = []
    attack: List[Tensor] = []
    for cpu_window in windows:
        window = cpu_window.to(device)
        output = model(window, temporal_state=state)
        state = None if output.temporal_state is None else output.temporal_state.detached()
        joint.append(output.probability.cpu())
        graph.append(torch.sigmoid(output.base_logits).cpu())
        if output.raw_logits is not None:
            raw.append(torch.sigmoid(output.raw_logits).cpu())
        normal.append(window.normal_count.cpu())
        attack.append(window.attack_count.cpu())
    scores: Dict[str, Tensor] = {
        "joint": torch.cat(joint),
        "graph": torch.cat(graph),
    }
    if raw:
        scores["raw"] = torch.cat(raw)
    return scores, torch.cat(normal), torch.cat(attack)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="cicids2017")
    parser.add_argument("--variant", default="raw_dynamic_joint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "gatedprov_traffic_six.yaml")
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    split = load_paper9_split(
        str(config["data"]["graph_root"]),
        args.dataset,
        float(config["data"]["validation_fraction"]),
    )
    device = torch.device(args.device)
    model = build_model(split, config, args.variant).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    val_scores, val_normal, val_attack = collect(model, split.validation, device)
    test_scores, test_normal, test_attack = collect(model, split.test, device)
    result = {}
    for component, val_score in val_scores.items():
        threshold, validation = select_threshold(
            val_normal, val_attack, val_score
        )
        test = flow_classification_metrics(
            test_normal, test_attack, test_scores[component], threshold
        )
        oracle_threshold, oracle = select_threshold(
            test_normal, test_attack, test_scores[component]
        )
        result[component] = {
            "validation_threshold": threshold,
            "validation": validation,
            "test": test,
            "oracle_test_threshold_diagnostic": oracle_threshold,
            "oracle_test_f1_diagnostic": oracle["f1"],
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
