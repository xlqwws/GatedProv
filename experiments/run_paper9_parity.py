"""Sequential paper9-category experiment suite for TrafficGatedProv.

The runner intentionally processes one dataset at a time.  It writes a
manifest before training so interrupted long suites remain auditable and can
be resumed without changing the protocol.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.traffic_graph_adapter import TRAFFIC_DATASETS
from experiments.run_traffic_six import run_one, save_csv


COMPONENT_LADDER: Tuple[Tuple[str, Optional[int]], ...] = (
    ("paper9_topo", 1),
    ("paper9_tempo", 1),
    ("paper9_axiom", 1),
    ("paper9_consistency_fusion", 5),
    ("paper9_topo_tempo", 2),
    ("paper9_topo_tempo_axiom", 5),
    ("paper9_topo_tempo_axiom_consistency", 5),
    ("paper9_full", None),
)

FUSION_BASELINES: Tuple[Tuple[str, Optional[int]], ...] = (
    ("no_relation_router", None),
    ("standard_mha", None),
    ("average", None),
    ("legacy_like", None),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "gatedprov_traffic_six.yaml")
    )
    parser.add_argument("--dataset", choices=TRAFFIC_DATASETS, required=True)
    parser.add_argument(
        "--group", choices=("main", "components", "fusion", "all_train"),
        default="all_train",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def _schedule(group: str) -> List[Tuple[str, Optional[int]]]:
    if group == "main":
        return [("paper9_full", None)]
    if group == "components":
        return list(COMPONENT_LADDER)
    if group == "fusion":
        return list(FUSION_BASELINES)
    merged: List[Tuple[str, Optional[int]]] = []
    for item in COMPONENT_LADDER + FUSION_BASELINES:
        if item[0] not in {name for name, _ in merged}:
            merged.append(item)
    return merged


def main() -> None:
    args = _parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = ROOT / "outputs" / "paper9_parity" / run_name
    run_root.mkdir(parents=True, exist_ok=True)
    schedule = _schedule(args.group)
    manifest = {
        "dataset": args.dataset,
        "group": args.group,
        "seed": int(config["training"]["seed"]),
        "device": args.device,
        "graph_root": str(config["data"]["graph_root"]),
        "schedule": [
            {"variant": variant, "epoch_override": epochs}
            for variant, epochs in schedule
        ],
        "protocol": "design_paper9_category_parity_gatedprov",
    }
    (run_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    rows: List[Mapping[str, object]] = []
    for variant, epoch_override in schedule:
        result_path = run_root / args.dataset / variant / "result.json"
        if args.skip_existing and result_path.is_file():
            rows.append(json.loads(result_path.read_text(encoding="utf-8")))
            print("[skip] %s %s" % (args.dataset, variant), flush=True)
        else:
            rows.append(
                run_one(
                    args.dataset,
                    variant,
                    config,
                    torch.device(args.device),
                    run_root,
                    epochs_override=epoch_override,
                    quick=False,
                    protocol_override="design_paper9_fixed_split_category_parity",
                )
            )
        save_csv(run_root / "training_summary.csv", rows)
    print("Results: %s" % (run_root / "training_summary.csv"), flush=True)


if __name__ == "__main__":
    main()

