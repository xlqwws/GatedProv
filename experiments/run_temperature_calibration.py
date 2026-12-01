"""Fit temperature on validation counts and evaluate frozen test calibration."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import torch

try:  # Support both direct script execution and ``python -m experiments...``.
    from .run_paper9_posthoc import _load_model
    from .run_traffic_six import evaluate, flow_classification_metrics, set_seed
except ImportError:  # pragma: no cover - direct-script compatibility
    from run_paper9_posthoc import _load_model
    from run_traffic_six import evaluate, flow_classification_metrics, set_seed


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = (
    ROOT
    / "outputs"
    / "traffic_static"
    / "scio_aligned"
    / "formal_main_seed13_20261130"
)
DATASETS = (
    "cicids2017",
    "cic_unsw_nb15",
    "bccc_darknet",
    "cic_encrypted",
    "hikari",
    "mendeley_encrypted",
)


def _scaled_probability(score: torch.Tensor, temperature: float) -> torch.Tensor:
    epsilon = torch.finfo(torch.float64).eps
    score = score.double().clamp(epsilon, 1.0 - epsilon)
    logit = torch.log(score) - torch.log1p(-score)
    return torch.sigmoid(logit / float(temperature))


def _weighted_nll(
    normal: torch.Tensor,
    attack: torch.Tensor,
    score: torch.Tensor,
) -> float:
    epsilon = torch.finfo(torch.float64).eps
    score = score.double().clamp(epsilon, 1.0 - epsilon)
    normal = normal.double()
    attack = attack.double()
    total = float((normal + attack).sum().item())
    return float(
        (-(attack * score.log()) - normal * (1.0 - score).log()).sum().item()
        / max(total, 1.0)
    )


def _fit_temperature(
    normal: torch.Tensor,
    attack: torch.Tensor,
    score: torch.Tensor,
) -> Dict[str, float]:
    candidates = torch.unique(
        torch.cat(
            (
                torch.exp(
                    torch.linspace(math.log(0.25), math.log(20.0), steps=161)
                ),
                torch.ones(1),
            )
        ),
        sorted=True,
    )
    losses = [
        _weighted_nll(normal, attack, _scaled_probability(score, float(value)))
        for value in candidates
    ]
    index = min(range(len(losses)), key=losses.__getitem__)
    return {
        "temperature": float(candidates[index].item()),
        "validation_nll_before": _weighted_nll(normal, attack, score),
        "validation_nll_after": losses[index],
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", default=str(DEFAULT_RUN))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    run_root = Path(args.run_root)
    config = json.loads(
        (run_root / "resolved_base_config.json").read_text(encoding="utf-8")
    )
    set_seed(int(config["training"]["seed"]))
    rows: List[Dict[str, object]] = []
    for dataset in DATASETS:
        model_root = run_root / dataset / "paper9_full"
        result = json.loads((model_root / "result.json").read_text(encoding="utf-8"))
        split, model = _load_model(
            dataset,
            "paper9_full",
            config,
            model_root / "best_model.pt",
            device,
        )
        validation_score, _, validation_normal, validation_attack, _, _ = evaluate(
            model, split.validation, device
        )
        fit = _fit_temperature(
            validation_normal, validation_attack, validation_score
        )
        test_score, _, test_normal, test_attack, _, _ = evaluate(
            model, split.test, device
        )
        temperature = float(fit["temperature"])
        calibrated = _scaled_probability(test_score, temperature)
        old_threshold = float(result["validation_threshold"])
        new_threshold = float(
            _scaled_probability(torch.tensor([old_threshold]), temperature)[0]
        )
        before = flow_classification_metrics(
            test_normal, test_attack, test_score, old_threshold
        )
        after = flow_classification_metrics(
            test_normal, test_attack, calibrated, new_threshold
        )
        row = {
            "dataset": dataset,
            **fit,
            "threshold_before": old_threshold,
            "threshold_after": new_threshold,
            "test_ece_before": before["ece"],
            "test_ece_after": after["ece"],
            "test_brier_before": before["brier"],
            "test_brier_after": after["brier"],
            "test_nll_before": before["nll"],
            "test_nll_after": after["nll"],
            "test_f1_before": before["f1"],
            "test_f1_after": after["f1"],
            "selection_scope": "temperature_fit_on_validation_only",
        }
        rows.append(row)
        output = run_root / dataset / "paper9_posthoc" / "temperature_calibration.json"
        output.write_text(json.dumps(row, indent=2), encoding="utf-8")
        print("[calibration] %s T=%.6f" % (dataset, temperature), flush=True)
    _write_csv(run_root / "temperature_calibration_summary.csv", rows)
    print("summary=%s" % (run_root / "temperature_calibration_summary.csv"), flush=True)


if __name__ == "__main__":
    main()
