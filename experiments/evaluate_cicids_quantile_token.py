"""Audit the validation-selected CICIDS2017 quantile-token checkpoint.

This script performs no fitting or model selection.  It reloads the frozen
GatedProv and quantile-token checkpoints, applies the saved validation
threshold, and reports clean, multiclass, efficiency, and semantic-robustness
measurements on the fixed test split.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import yaml
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.traffic_graph_adapter import TrafficWindow, load_paper9_split
from experiments.run_paper9_posthoc import (
    ATTACKS,
    _attack_window,
    _benign_profile,
    _multiclass_rows,
)
from experiments.run_traffic_six import (
    build_model,
    flow_classification_metrics,
    set_seed,
)
from models.dual_timescale_tgn import DHTTGNState
from models.quantile_token_expert import QuantileTokenExpert


def _save_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def _collect(
    base,
    expert: QuantileTokenExpert,
    windows: Sequence[TrafficWindow],
    device: torch.device,
    mean: Tensor,
    std: Tensor,
) -> Dict[str, object]:
    base.eval()
    expert.eval()
    state: Optional[DHTTGNState] = None
    scores: List[Tensor] = []
    scores_by_window: List[Tensor] = []
    multiclass: List[Tensor] = []
    normal: List[Tensor] = []
    attack: List[Tensor] = []
    class_counts: List[Tensor] = []
    mean = mean.to(device)
    std = std.to(device)
    for cpu_window in windows:
        window = cpu_window.to(device)
        output = base(window, temporal_state=state)
        state = (
            None if output.temporal_state is None
            else output.temporal_state.detached()
        )
        raw = torch.nan_to_num(
            (window.flow_features.float() - mean) / std
        ).clamp(-10.0, 10.0)
        final, _, class_logit = expert(raw, output.logits.float())
        score = torch.sigmoid(final).cpu()
        scores.append(score)
        scores_by_window.append(score)
        multiclass.append(class_logit.float().cpu())
        normal.append(cpu_window.normal_count.float())
        attack.append(cpu_window.attack_count.float())
        if cpu_window.class_counts is None:
            raise RuntimeError("CICIDS class_counts are required")
        class_counts.append(cpu_window.class_counts.float())
    return {
        "score": torch.cat(scores),
        "score_by_window": scores_by_window,
        "multiclass": multiclass,
        "normal": torch.cat(normal),
        "attack": torch.cat(attack),
        "class_counts": class_counts,
    }


def _efficiency(
    base,
    expert,
    windows,
    device,
    mean,
    std,
    repeats: int,
) -> Dict[str, float]:
    # Warm-up is outside the timed region and no state is reused across runs.
    _collect(base, expert, windows, device, mean, std)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for _ in range(repeats):
        _collect(base, expert, windows, device, mean, std)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    edges = sum(window.num_edges for window in windows)
    flows = sum(
        float((window.normal_count + window.attack_count).sum().item())
        for window in windows
    )
    peak = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        if device.type == "cuda" else 0.0
    )
    return {
        "timed_repeats": repeats,
        "seconds_total": elapsed,
        "milliseconds_per_test_pass": 1000.0 * elapsed / repeats,
        "aggregated_edges_per_second": repeats * edges / max(elapsed, 1e-12),
        "original_flows_per_second": repeats * flows / max(elapsed, 1e-12),
        "gpu_peak_memory_mb": peak,
    }


def _robustness(
    base,
    expert,
    split,
    clean,
    device,
    mean,
    std,
    threshold: float,
    budgets: Sequence[float],
    severity: float,
) -> List[Dict[str, object]]:
    clean_metrics = flow_classification_metrics(
        clean["normal"], clean["attack"], clean["score"], threshold
    )
    rows: List[Dict[str, object]] = [{
        "attack": "clean", "budget": 0.0, "severity": 0.0,
        **clean_metrics, "f1_retention": 1.0, "auprc_retention": 1.0,
        "selected_attack_evasion_rate": 0.0,
    }]
    profile = _benign_profile(split.fit)
    for attack_name in ATTACKS:
        for budget in budgets:
            attacked_windows: List[TrafficWindow] = []
            selected_parts: List[Tensor] = []
            for window, clean_score in zip(
                split.test, clean["score_by_window"]
            ):
                attacked, selected = _attack_window(
                    window, clean_score, attack_name, budget, severity, profile
                )
                attacked_windows.append(attacked)
                selected_parts.append(selected)
            adversarial = _collect(
                base, expert, attacked_windows, device, mean, std
            )
            metrics = flow_classification_metrics(
                adversarial["normal"], adversarial["attack"],
                adversarial["score"], threshold,
            )
            selected = torch.cat(selected_parts)
            selected_attack = adversarial["attack"].double() * selected.double()
            evaded = selected & (adversarial["score"] < threshold)
            evaded_weight = float(
                adversarial["attack"].double()[evaded].sum().item()
            )
            selected_weight = float(selected_attack.sum().item())
            rows.append({
                "attack": attack_name, "budget": budget,
                "severity": severity, **metrics,
                "f1_retention": metrics["f1"] / max(clean_metrics["f1"], 1e-12),
                "auprc_retention": metrics["auprc"] / max(clean_metrics["auprc"], 1e-12),
                "selected_edges": int(selected.sum().item()),
                "selected_attack_evasion_rate": (
                    evaded_weight / max(selected_weight, 1e-12)
                ),
            })
            print(
                "[%s budget=%.2f] f1=%.6f auprc=%.6f" % (
                    attack_name, budget, metrics["f1"], metrics["auprc"]
                ),
                flush=True,
            )
    return rows


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--budgets", type=float, nargs="+", default=(0.05, 0.10, 0.20))
    parser.add_argument("--severity", type=float, default=0.65)
    parser.add_argument(
        "--output",
        default=str(
            ROOT / "outputs" / "traffic_static"
            / "cicids_quantile_token_seed13" / "posthoc"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    set_seed(13)
    config = yaml.safe_load(
        (ROOT / "configs" / "gatedprov_traffic_six.yaml").read_text(
            encoding="utf-8"
        )
    )
    split = load_paper9_split(
        str(config["data"]["graph_root"]), "cicids2017",
        float(config["data"]["validation_fraction"]),
    )
    base = build_model(split, config, "paper9_full").to(device)
    base_checkpoint = (
        ROOT / "outputs" / "paper9_parity" / "cicids2017_seed13"
        / "cicids2017" / "paper9_full" / "best_model.pt"
    )
    base.load_state_dict(
        torch.load(str(base_checkpoint), map_location=device), strict=True
    )
    expert_checkpoint = (
        ROOT / "outputs" / "traffic_static" / "cicids_quantile_token_seed13"
        / "quantile_token_expert.pt"
    )
    saved = torch.load(str(expert_checkpoint), map_location=device)
    candidate = str(saved["candidate"])
    if candidate != "q32_e12_h512":
        raise RuntimeError("unexpected selected candidate: %s" % candidate)
    class_dim = int(split.fit[0].class_counts.shape[1])
    expert = QuantileTokenExpert(
        feature_dim=split.feature_dim,
        num_classes=class_dim,
        bins=32,
        embedding_dim=12,
        hidden=512,
        dropout=0.06,
        boundaries=torch.zeros(split.feature_dim, 31, device=device),
    ).to(device)
    expert.load_state_dict(saved["model"], strict=True)
    mean = saved["feature_mean"].float()
    std = saved["feature_std"].float()
    threshold = float(saved["threshold"])

    clean = _collect(base, expert, split.test, device, mean, std)
    clean_metrics = flow_classification_metrics(
        clean["normal"], clean["attack"], clean["score"], threshold
    )
    class_rows, class_summary = _multiclass_rows(
        clean["multiclass"], clean["class_counts"]
    )
    efficiency = _efficiency(
        base, expert, split.test, device, mean, std, args.repeats
    )
    base_parameters = sum(parameter.numel() for parameter in base.parameters())
    expert_parameters = sum(parameter.numel() for parameter in expert.parameters())
    size_mb = (
        base_checkpoint.stat().st_size + expert_checkpoint.stat().st_size
    ) / (1024.0 ** 2)
    efficiency.update({
        "base_parameters": base_parameters,
        "expert_parameters": expert_parameters,
        "combined_parameters": base_parameters + expert_parameters,
        "combined_checkpoint_mb": size_mb,
    })
    robustness = _robustness(
        base, expert, split, clean, device, mean, std, threshold,
        args.budgets, args.severity,
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    _save_csv(output / "multiclass_per_class.csv", class_rows)
    _save_csv(output / "semantic_evasion_robustness.csv", robustness)
    payload = {
        "protocol": (
            "frozen checkpoints; saved validation threshold; no fitting or "
            "test-set model selection"
        ),
        "checkpoint": str(expert_checkpoint),
        "threshold": threshold,
        "clean_test": clean_metrics,
        "multiclass": class_summary,
        "efficiency": efficiency,
        "robustness": {
            "attacks": list(ATTACKS),
            "budgets": list(args.budgets),
            "severity": args.severity,
            "worst_f1": min(float(row["f1"]) for row in robustness),
            "worst_auprc": min(float(row["auprc"]) for row in robustness),
            "mean_perturbed_f1": sum(float(row["f1"]) for row in robustness[1:]) / max(len(robustness) - 1, 1),
            "mean_perturbed_auprc": sum(float(row["auprc"]) for row in robustness[1:]) / max(len(robustness) - 1, 1),
        },
    }
    (output / "audit_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
