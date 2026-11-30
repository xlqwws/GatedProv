"""Validation-guarded feature-mimicry robust adapter for CICIDS2017."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import torch
import yaml
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.traffic_graph_adapter import TrafficWindow, load_paper9_split
from experiments.run_paper9_posthoc import _attack_window, _benign_profile
from experiments.run_traffic_six import (
    build_model,
    flow_classification_metrics,
    select_threshold,
    set_seed,
)
from models.dual_timescale_tgn import DHTTGNState
from models.quantile_token_expert import QuantileTokenExpert
from models.robust_view_adapter import RobustViewAdapter


@dataclass(frozen=True)
class ContextData:
    raw: Tensor
    base_logit: Tensor
    view_embedding: Tensor
    view_logit: Tensor
    normal_count: Tensor
    attack_count: Tensor
    class_counts: Tensor
    adversarial: bool = False

    @property
    def size(self) -> int:
        return int(self.raw.shape[0])


def _save_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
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
def collect_context(base, windows, device, mean, std, adversarial=False):
    base.eval()
    state: Optional[DHTTGNState] = None
    fields: Dict[str, List[Tensor]] = {
        "raw": [], "base_logit": [], "view_embedding": [], "view_logit": [],
        "normal_count": [], "attack_count": [], "class_counts": [],
    }
    mean = mean.to(device)
    std = std.to(device)
    for cpu_window in windows:
        window = cpu_window.to(device)
        output = base(window, temporal_state=state)
        state = None if output.temporal_state is None else output.temporal_state.detached()
        if output.view_logits is None or cpu_window.class_counts is None:
            raise RuntimeError("view logits and class counts are required")
        raw = torch.nan_to_num(
            (window.flow_features.float() - mean) / std
        ).clamp(-10.0, 10.0)
        fields["raw"].append(raw.cpu())
        fields["base_logit"].append(output.logits.detach().float().cpu())
        fields["view_embedding"].append(output.view_embeddings.detach().float().cpu())
        fields["view_logit"].append(output.view_logits.detach().float().cpu())
        fields["normal_count"].append(cpu_window.normal_count.float())
        fields["attack_count"].append(cpu_window.attack_count.float())
        fields["class_counts"].append(cpu_window.class_counts.float())
    return ContextData(
        **{key: torch.cat(value) for key, value in fields.items()},
        adversarial=adversarial,
    )


@torch.no_grad()
def score(model, data: ContextData, device: torch.device, batch_size=1024):
    model.eval()
    scores, gates, reliabilities = [], [], []
    for start in range(0, data.size, batch_size):
        end = min(start + batch_size, data.size)
        final, gate, reliability, _, _ = model(
            data.raw[start:end].to(device),
            data.base_logit[start:end].to(device),
            data.view_embedding[start:end].to(device),
            data.view_logit[start:end].to(device),
        )
        scores.append(torch.sigmoid(final).cpu())
        gates.append(gate.cpu())
        reliabilities.append(reliability.cpu())
    return torch.cat(scores), torch.cat(gates), torch.cat(reliabilities)


def _window_parts(score_tensor: Tensor, windows: Sequence[TrafficWindow]):
    parts, start = [], 0
    for window in windows:
        end = start + window.num_edges
        parts.append(score_tensor[start:end])
        start = end
    if start != score_tensor.numel():
        raise RuntimeError("window score partition mismatch")
    return parts


def attacked_windows(windows, scores, budget, severity, profile):
    result = []
    for window, window_score in zip(windows, _window_parts(scores, windows)):
        attacked, _ = _attack_window(
            window, window_score, "feature_mimicry", budget, severity, profile
        )
        result.append(attacked)
    return tuple(result)


def binary_loss(logit, normal, attack):
    positive = -nn.functional.logsigmoid(logit)
    negative = -nn.functional.logsigmoid(-logit)
    natural = (attack * positive + normal * negative).sum() / (
        attack + normal
    ).sum().clamp_min(1.0)
    balanced = 0.5 * (
        (attack * positive).sum() / attack.sum().clamp_min(1.0)
        + (normal * negative).sum() / normal.sum().clamp_min(1.0)
    )
    return 0.55 * natural + 0.45 * balanced


def joint_threshold(clean: ContextData, clean_score, robust: ContextData, robust_score):
    candidates = [0.5]
    for data, values in ((clean, clean_score), (robust, robust_score)):
        threshold, _ = select_threshold(data.normal_count, data.attack_count, values)
        candidates.append(float(threshold))
    union_threshold, _ = select_threshold(
        torch.cat((clean.normal_count, robust.normal_count)),
        torch.cat((clean.attack_count, robust.attack_count)),
        torch.cat((clean_score, robust_score)),
    )
    candidates.append(float(union_threshold))
    best = None
    for threshold in candidates:
        clean_metrics = flow_classification_metrics(
            clean.normal_count, clean.attack_count, clean_score, threshold
        )
        robust_metrics = flow_classification_metrics(
            robust.normal_count, robust.attack_count, robust_score, threshold
        )
        key = (
            min(clean_metrics["f1"], robust_metrics["f1"]),
            0.5 * (clean_metrics["f1"] + robust_metrics["f1"]),
            min(clean_metrics["auprc"], robust_metrics["auprc"]),
        )
        if best is None or key > best[0]:
            best = (key, threshold, clean_metrics, robust_metrics)
    return best[1], best[2], best[3], best[0]


def train(model, fit_sets, validation, validation_robust, device, epochs, patience):
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=4e-4, weight_decay=1e-4)
    best_state = copy.deepcopy(model.state_dict())
    best_key = (-math.inf, -math.inf, -math.inf)
    best_epoch, best_threshold = 0, 0.5
    best_clean, best_robust = {}, {}
    rows, stale = [], 0
    for epoch in range(1, epochs + 1):
        model.train()
        running, observed = 0.0, 0
        for data in fit_sets:
            variant_weight = 1.35 if data.adversarial else 1.0
            for start in range(0, data.size, 768):
                end = min(start + 768, data.size)
                optimizer.zero_grad(set_to_none=True)
                final, gate, reliability, auxiliary, teacher = model(
                    data.raw[start:end].to(device),
                    data.base_logit[start:end].to(device),
                    data.view_embedding[start:end].to(device),
                    data.view_logit[start:end].to(device),
                )
                normal = data.normal_count[start:end].to(device)
                attack = data.attack_count[start:end].to(device)
                loss = variant_weight * binary_loss(final, normal, attack)
                auxiliary_loss = sum(
                    binary_loss(auxiliary[:, index], normal, attack)
                    for index in range(3)
                ) / 3.0
                loss = loss + 0.10 * auxiliary_loss
                if not data.adversarial:
                    # The adapter may correct clean errors but should not
                    # gratuitously rewrite confident teacher predictions.
                    teacher_probability = torch.sigmoid(teacher)
                    confident = (teacher_probability - 0.5).abs() > 0.35
                    if confident.any():
                        preservation = nn.functional.smooth_l1_loss(
                            torch.sigmoid(final[confident]),
                            teacher_probability[confident],
                        )
                        loss = loss + 0.04 * preservation
                loss.backward()
                nn.utils.clip_grad_norm_(trainable, 3.0)
                optimizer.step()
                running += float(loss.detach().item()) * (end - start)
                observed += end - start
        clean_score, clean_gate, clean_rel = score(model, validation, device)
        robust_score, robust_gate, robust_rel = score(model, validation_robust, device)
        threshold, clean_metrics, robust_metrics, key = joint_threshold(
            validation, clean_score, validation_robust, robust_score
        )
        improved = key > best_key
        if improved:
            best_key = key
            best_state = copy.deepcopy(model.state_dict())
            best_epoch, best_threshold = epoch, threshold
            best_clean, best_robust = clean_metrics, robust_metrics
            stale = 0
        else:
            stale += 1
        rows.append({
            "epoch": epoch, "train_loss": running / max(observed, 1),
            "validation_clean_f1": clean_metrics["f1"],
            "validation_robust_f1": robust_metrics["f1"],
            "validation_clean_auprc": clean_metrics["auprc"],
            "validation_robust_auprc": robust_metrics["auprc"],
            "threshold": threshold,
            "clean_gate_mean": float(clean_gate.mean()),
            "robust_gate_mean": float(robust_gate.mean()),
            "clean_structure_reliability": float(clean_rel[:, 1].mean()),
            "robust_structure_reliability": float(robust_rel[:, 1].mean()),
            "checkpoint": int(improved),
        })
        print(
            "epoch=%03d clean_f1=%.6f robust_f1=%.6f clean_ap=%.6f robust_ap=%.6f%s" % (
                epoch, clean_metrics["f1"], robust_metrics["f1"],
                clean_metrics["auprc"], robust_metrics["auprc"],
                " *" if improved else "",
            ), flush=True,
        )
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    return {
        "best_epoch": best_epoch, "threshold": best_threshold,
        "validation_clean": best_clean, "validation_robust": best_robust,
        "history": rows,
    }


def load_models(split, config, device):
    base = build_model(split, config, "paper9_full").to(device)
    base_path = (
        ROOT / "outputs" / "paper9_parity" / "cicids2017_seed13"
        / "cicids2017" / "paper9_full" / "best_model.pt"
    )
    base.load_state_dict(torch.load(str(base_path), map_location=device), strict=True)
    saved_path = (
        ROOT / "outputs" / "traffic_static" / "cicids_quantile_token_seed13"
        / "quantile_token_expert.pt"
    )
    saved = torch.load(str(saved_path), map_location=device)
    feature = QuantileTokenExpert(
        split.feature_dim, int(split.fit[0].class_counts.shape[1]),
        32, 12, 512, 0.06, torch.zeros(split.feature_dim, 31, device=device),
    ).to(device)
    feature.load_state_dict(saved["model"], strict=True)
    feature.eval()
    model = RobustViewAdapter(feature, int(config["model"]["dimension"])).to(device)
    return base, model, saved, base_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--required-clean-f1", type=float, default=0.970)
    parser.add_argument("--required-robust-f1", type=float, default=0.950)
    parser.add_argument(
        "--output", default=str(
            ROOT / "outputs" / "traffic_static"
            / "cicids_robust_view_adapter_seed13"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    set_seed(13)
    config = yaml.safe_load(
        (ROOT / "configs" / "gatedprov_traffic_six.yaml").read_text(encoding="utf-8")
    )
    split = load_paper9_split(
        str(config["data"]["graph_root"]), "cicids2017",
        float(config["data"]["validation_fraction"]),
    )
    base, model, saved, base_path = load_models(split, config, device)
    mean, std = saved["feature_mean"].float(), saved["feature_std"].float()
    fit_clean = collect_context(base, split.fit, device, mean, std)
    validation_clean = collect_context(base, split.validation, device, mean, std)
    teacher_fit, _, _ = score(model, fit_clean, device)
    teacher_validation, _, _ = score(model, validation_clean, device)
    profile = _benign_profile(split.fit)
    fit_sets = [fit_clean]
    for budget, severity in ((0.20, 0.65), (0.50, 0.65), (1.00, 0.65), (0.30, 0.80)):
        windows = attacked_windows(split.fit, teacher_fit, budget, severity, profile)
        fit_sets.append(
            collect_context(base, windows, device, mean, std, adversarial=True)
        )
    validation_attacked_windows = attacked_windows(
        split.validation, teacher_validation, 0.20, 0.65, profile
    )
    validation_robust = collect_context(
        base, validation_attacked_windows, device, mean, std, adversarial=True
    )
    selected = train(
        model, fit_sets, validation_clean, validation_robust,
        device, args.epochs, args.patience,
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    history = selected.pop("history")
    _save_csv(output / "training_history.csv", history)
    payload = {
        "protocol": (
            "frozen base and quantile teacher; fit-only multi-strength mimicry "
            "augmentation; validation joint clean/20%-mimic selection"
        ),
        "selected": selected,
        "required_clean_f1": args.required_clean_f1,
        "required_robust_f1": args.required_robust_f1,
        "test_evaluated": False,
    }
    passed = (
        float(selected["validation_clean"]["f1"]) >= args.required_clean_f1
        and float(selected["validation_robust"]["f1"]) >= args.required_robust_f1
    )
    if passed:
        test_clean = collect_context(base, split.test, device, mean, std)
        test_clean_score, test_clean_gate, test_clean_rel = score(model, test_clean, device)
        test_attacked_windows = attacked_windows(
            split.test, test_clean_score, 0.20, 0.65, profile
        )
        test_robust = collect_context(
            base, test_attacked_windows, device, mean, std, adversarial=True
        )
        test_robust_score, test_robust_gate, test_robust_rel = score(
            model, test_robust, device
        )
        threshold = float(selected["threshold"])
        payload["test_evaluated"] = True
        payload["test_clean"] = flow_classification_metrics(
            test_clean.normal_count, test_clean.attack_count,
            test_clean_score, threshold,
        )
        payload["test_feature_mimicry_20"] = flow_classification_metrics(
            test_robust.normal_count, test_robust.attack_count,
            test_robust_score, threshold,
        )
        payload["gate_audit"] = {
            "clean_gate_mean": float(test_clean_gate.mean()),
            "robust_gate_mean": float(test_robust_gate.mean()),
            "clean_view_reliability_mean": test_clean_rel.mean(0).tolist(),
            "robust_view_reliability_mean": test_robust_rel.mean(0).tolist(),
        }
        torch.save({
            "model": model.state_dict(), "threshold": threshold,
            "feature_mean": mean, "feature_std": std,
            "base_checkpoint": str(base_path),
        }, output / "robust_view_adapter.pt")
    (output / "result.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
