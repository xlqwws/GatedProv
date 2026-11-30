"""Frozen-checkpoint audit for the selected CICIDS robust view adapter."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.traffic_graph_adapter import load_paper9_split
from experiments.run_cicids_robust_view_adapter import (
    attacked_windows,
    collect_context,
    score,
)
from experiments.run_paper9_posthoc import _benign_profile
from experiments.run_traffic_six import (
    build_model,
    flow_classification_metrics,
    set_seed,
)
from models.quantile_token_expert import QuantileTokenExpert
from models.robust_view_adapter import RobustViewAdapter


def main():
    device = torch.device("cuda")
    if not torch.cuda.is_available():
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
    base_path = (
        ROOT / "outputs" / "paper9_parity" / "cicids2017_seed13"
        / "cicids2017" / "paper9_full" / "best_model.pt"
    )
    base.load_state_dict(torch.load(str(base_path), map_location=device), strict=True)
    quantile_path = (
        ROOT / "outputs" / "traffic_static" / "cicids_quantile_token_seed13"
        / "quantile_token_expert.pt"
    )
    quantile_saved = torch.load(str(quantile_path), map_location=device)
    feature = QuantileTokenExpert(
        split.feature_dim, int(split.fit[0].class_counts.shape[1]),
        32, 12, 512, 0.06, torch.zeros(split.feature_dim, 31, device=device),
    ).to(device)
    feature.load_state_dict(quantile_saved["model"], strict=True)
    adapter = RobustViewAdapter(
        feature, int(config["model"]["dimension"])
    ).to(device)
    checkpoint_path = (
        ROOT / "outputs" / "traffic_static"
        / "cicids_robust_view_adapter_seed13" / "robust_view_adapter.pt"
    )
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    adapter.load_state_dict(checkpoint["model"], strict=True)
    mean = checkpoint["feature_mean"].float()
    std = checkpoint["feature_std"].float()
    threshold = float(checkpoint["threshold"])
    clean = collect_context(base, split.test, device, mean, std)
    clean_score, clean_gate, clean_reliability = score(adapter, clean, device)
    profile = _benign_profile(split.fit)
    attacked = attacked_windows(split.test, clean_score, 0.20, 0.65, profile)
    robust = collect_context(base, attacked, device, mean, std, adversarial=True)
    robust_score, robust_gate, robust_reliability = score(adapter, robust, device)
    payload = {
        "protocol": "frozen checkpoints; no fitting or threshold selection",
        "threshold": threshold,
        "clean": flow_classification_metrics(
            clean.normal_count, clean.attack_count, clean_score, threshold
        ),
        "feature_mimicry_20": flow_classification_metrics(
            robust.normal_count, robust.attack_count, robust_score, threshold
        ),
        "gate_audit": {
            "clean_gate_mean": float(clean_gate.mean()),
            "robust_gate_mean": float(robust_gate.mean()),
            "clean_view_reliability_mean": clean_reliability.mean(0).tolist(),
            "robust_view_reliability_mean": robust_reliability.mean(0).tolist(),
        },
    }
    output = checkpoint_path.parent / "frozen_audit.json"
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
