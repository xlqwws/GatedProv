"""Run the preregistered lightweight one-factor sensitivity experiment."""

from __future__ import annotations

import copy
import csv
import json
import traceback
from pathlib import Path
from typing import Dict, List, Mapping

import torch
import yaml

try:  # Support both direct script execution and ``python -m experiments...``.
    from .run_traffic_six import run_one
except ImportError:  # pragma: no cover - direct-script compatibility
    from run_traffic_six import run_one


ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "configs" / "gatedprov_traffic_six.yaml"
PROTOCOL_CONFIG = ROOT / "configs" / "gatedprov_scio_aligned.yaml"
OUTPUT = (
    ROOT
    / "outputs"
    / "traffic_static"
    / "scio_aligned"
    / "formal_sensitivity_unsw_seed13"
)


def _write_csv(path: Path, rows: List[Mapping[str, object]]) -> None:
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the locked sensitivity run")
    base = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    protocol = yaml.safe_load(PROTOCOL_CONFIG.read_text(encoding="utf-8"))
    for section, key in (
        ("model", "model_overrides"),
        ("training", "training_overrides"),
        ("loss", "loss_overrides"),
    ):
        base[section].update(protocol.get(key, {}))
    base["training"]["raw_pretrain_epochs"] = 3
    base["dataset_overrides"]["cic_unsw_nb15"]["raw_pretrain_epochs"] = 3
    settings = [
        ("reference", {}),
        ("dimension_64", {"model.dimension": 64}),
        ("dimension_128", {"model.dimension": 128}),
        ("mask_ratio_0.05", {"mask_ratio": 0.05}),
        ("mask_ratio_0.25", {"mask_ratio": 0.25}),
        ("consistency_0", {"loss.lambda_dynamic_consistency": 0.0}),
        ("consistency_0.01", {"loss.lambda_dynamic_consistency": 0.01}),
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []
    for name, overrides in settings:
        config = copy.deepcopy(base)
        for key, value in overrides.items():
            if key == "mask_ratio":
                config["training"]["node_mask_ratio"] = value
                config["training"]["edge_mask_ratio"] = value
                config["training"]["feature_mask_ratio"] = value
            else:
                section, field = key.split(".", 1)
                config[section][field] = value
        setting_root = OUTPUT / name
        setting_root.mkdir(parents=True, exist_ok=True)
        (setting_root / "resolved_config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("[sensitivity] %s" % name, flush=True)
        try:
            result = dict(
                run_one(
                    dataset="cic_unsw_nb15",
                    variant="paper9_full",
                    config=config,
                    device=torch.device("cuda"),
                    run_root=setting_root,
                    epochs_override=5,
                    quick=False,
                    protocol_override=(
                        "scio_aligned_preregistered_one_factor_sensitivity"
                    ),
                )
            )
            result["setting"] = name
            result["dimension"] = config["model"]["dimension"]
            result["node_mask_ratio"] = config["training"]["node_mask_ratio"]
            result["edge_mask_ratio"] = config["training"]["edge_mask_ratio"]
            result["feature_mask_ratio"] = config["training"]["feature_mask_ratio"]
            result["lambda_dynamic_consistency"] = config["loss"][
                "lambda_dynamic_consistency"
            ]
            rows.append(result)
            _write_csv(OUTPUT / "summary.csv", rows)
        except Exception as error:
            failures.append(
                {
                    "setting": name,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                }
            )
            (OUTPUT / "failures.json").write_text(
                json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8"
            )
    (OUTPUT / "failures.json").write_text(
        json.dumps(failures, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("summary=%s" % (OUTPUT / "summary.csv"), flush=True)


if __name__ == "__main__":
    main()
