"""Quantile-token neural expert for threshold-like CICIDS feature structure."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
from pathlib import Path
from typing import List, Mapping, Sequence, Tuple

import torch
import yaml
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.traffic_graph_adapter import load_paper9_split
from experiments.run_cicids_feature_transformer import (
    ExpertData,
    collect_base,
    normalize,
)
from experiments.run_traffic_six import (
    build_model,
    flow_classification_metrics,
    select_threshold,
    set_seed,
)
from models.quantile_token_expert import QuantileTokenExpert, quantile_boundaries


CANDIDATES: Tuple[Mapping[str, object], ...] = (
    {"name": "q16_e8_h384", "bins": 16, "embedding": 8, "hidden": 384, "dropout": 0.04, "lr": 6e-4},
    {"name": "q32_e8_h512", "bins": 32, "embedding": 8, "hidden": 512, "dropout": 0.05, "lr": 5e-4},
    {"name": "q32_e12_h512", "bins": 32, "embedding": 12, "hidden": 512, "dropout": 0.06, "lr": 5e-4},
    {"name": "q48_e8_h512", "bins": 48, "embedding": 8, "hidden": 512, "dropout": 0.05, "lr": 4e-4},
)


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    if not fields:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_boundaries(raw: Tensor, bins: int) -> Tensor:
    return quantile_boundaries(raw, bins)


def binary_loss(logit, normal, attack):
    positive = -nn.functional.logsigmoid(logit)
    negative = -nn.functional.logsigmoid(-logit)
    natural = (attack * positive + normal * negative).sum() / (attack + normal).sum().clamp_min(1.0)
    balanced = 0.5 * (
        (attack * positive).sum() / attack.sum().clamp_min(1.0)
        + (normal * negative).sum() / normal.sum().clamp_min(1.0)
    )
    return 0.70 * natural + 0.30 * balanced


@torch.no_grad()
def score(model, data: ExpertData, device: torch.device) -> Tensor:
    model.eval()
    result = []
    for start in range(0, data.size, 1024):
        end = min(start + 1024, data.size)
        final, _, _ = model(
            data.raw[start:end].to(device), data.base_logit[start:end].to(device)
        )
        result.append(torch.sigmoid(final).cpu())
    return torch.cat(result)


def train_candidate(candidate, fit, validation, device, epochs, patience):
    set_seed(13)
    bins = int(candidate["bins"])
    boundaries = make_boundaries(fit.raw, bins).to(device)
    model = QuantileTokenExpert(
        int(fit.raw.shape[1]), int(fit.class_counts.shape[1]), bins,
        int(candidate["embedding"]), int(candidate["hidden"]),
        float(candidate["dropout"]), boundaries,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(candidate["lr"]), weight_decay=8e-5
    )
    class_total = fit.class_counts.sum(dim=0).clamp_min(1.0)
    class_weight = torch.sqrt(class_total.sum() / class_total).clamp(max=6.0)
    class_weight = (class_weight / class_weight.mean()).to(device)
    best_key = (-math.inf, -math.inf, -math.inf)
    best_state = copy.deepcopy(model.state_dict())
    best_epoch, best_threshold, best_metrics = 0, 0.5, {}
    history, stale = [], 0
    for epoch in range(1, epochs + 1):
        model.train()
        total, observed = 0.0, 0
        for start in range(0, fit.size, 512):
            end = min(start + 512, fit.size)
            optimizer.zero_grad(set_to_none=True)
            final, raw_binary, multiclass = model(
                fit.raw[start:end].to(device), fit.base_logit[start:end].to(device)
            )
            normal = fit.normal_count[start:end].to(device)
            attack = fit.attack_count[start:end].to(device)
            class_count = fit.class_counts[start:end].to(device)
            weighted_class = class_count * class_weight.view(1, -1)
            multiclass_loss = -(
                weighted_class * nn.functional.log_softmax(multiclass, dim=-1)
            ).sum() / weighted_class.sum().clamp_min(1.0)
            loss = (
                binary_loss(final, normal, attack)
                + 0.15 * binary_loss(raw_binary, normal, attack)
                + 0.30 * multiclass_loss
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            total += float(loss.detach().item()) * (end - start)
            observed += end - start
        validation_score = score(model, validation, device)
        threshold, metrics = select_threshold(
            validation.normal_count, validation.attack_count, validation_score
        )
        key = (float(metrics["f1"]), float(metrics["auprc"]), -float(metrics["ece"]))
        improved = key > best_key
        if improved:
            best_key, best_state = key, copy.deepcopy(model.state_dict())
            best_epoch, best_threshold, best_metrics = epoch, threshold, metrics
            stale = 0
        else:
            stale += 1
        history.append({
            "candidate": candidate["name"], "epoch": epoch,
            "train_loss": total / max(observed, 1),
            "validation_f1": metrics["f1"], "validation_auprc": metrics["auprc"],
            "validation_ece": metrics["ece"], "threshold": threshold,
            "checkpoint": int(improved),
        })
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    return model, {
        "candidate": candidate["name"], "bins": bins,
        "embedding_dim": candidate["embedding"], "hidden": candidate["hidden"],
        "dropout": candidate["dropout"], "learning_rate": candidate["lr"],
        "best_epoch": best_epoch, "threshold": best_threshold,
        "validation": best_metrics, "history": history,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--required-validation-f1", type=float, default=0.9745)
    parser.add_argument(
        "--output", default=str(ROOT / "outputs" / "traffic_static" / "cicids_quantile_token_seed13")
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
    base = build_model(split, config, "paper9_full").to(device)
    checkpoint = (
        ROOT / "outputs" / "paper9_parity" / "cicids2017_seed13"
        / "cicids2017" / "paper9_full" / "best_model.pt"
    )
    base.load_state_dict(torch.load(str(checkpoint), map_location=device), strict=True)
    base.eval()
    fit_raw = collect_base(base, split.fit, device)
    validation_raw = collect_base(base, split.validation, device)
    fit, validation, feature_mean, feature_std = normalize(fit_raw, validation_raw)

    rows, histories, trained = [], [], []
    for candidate in CANDIDATES:
        model, result = train_candidate(candidate, fit, validation, device, args.epochs, args.patience)
        histories.extend(result.pop("history"))
        rows.append({
            **{key: value for key, value in result.items() if key != "validation"},
            **{"validation_" + key: value for key, value in result["validation"].items()},
        })
        trained.append((model, result))
        print("[%s] epoch=%d f1=%.6f auprc=%.6f" % (
            result["candidate"], result["best_epoch"],
            result["validation"]["f1"], result["validation"]["auprc"]
        ), flush=True)
    best_index = max(range(len(trained)), key=lambda index: (
        trained[index][1]["validation"]["f1"],
        trained[index][1]["validation"]["auprc"],
        -trained[index][1]["validation"]["ece"],
    ))
    selected_model, selected = trained[best_index]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "candidate_selection.csv", rows)
    _write_csv(output / "training_history.csv", histories)
    payload = {
        "protocol": "fit-only unsupervised quantile tokens; validation guard before test",
        "selected": selected,
        "required_validation_f1": args.required_validation_f1,
        "test_evaluated": False,
    }
    if float(selected["validation"]["f1"]) >= args.required_validation_f1:
        test_raw = collect_base(base, split.test, device)
        test = ExpertData(
            raw=torch.nan_to_num((test_raw.raw - feature_mean) / feature_std).clamp(-10.0, 10.0),
            base_logit=test_raw.base_logit,
            normal_count=test_raw.normal_count,
            attack_count=test_raw.attack_count,
            class_counts=test_raw.class_counts,
        )
        test_score = score(selected_model, test, device)
        payload["test_evaluated"] = True
        payload["test"] = flow_classification_metrics(
            test.normal_count, test.attack_count, test_score,
            float(selected["threshold"]),
        )
        torch.save({
            "model": selected_model.state_dict(), "feature_mean": feature_mean,
            "feature_std": feature_std, "threshold": selected["threshold"],
            "candidate": selected["candidate"],
        }, output / "quantile_token_expert.pt")
    (output / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
