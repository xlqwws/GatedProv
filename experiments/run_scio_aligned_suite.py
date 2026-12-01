"""Run the preregistered SCIO-aligned GatedProv experiment groups.

The script deliberately keeps model selection inside the fit/validation split.
It is an orchestration layer over :mod:`run_traffic_six`; it does not inspect a
test metric to choose a variant, threshold, epoch, or random seed.
"""

from __future__ import annotations

import argparse
import csv
import json
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import torch
import yaml

try:  # Support both direct script execution and ``python -m experiments...``.
    from .run_traffic_six import TRAFFIC_DATASETS, run_one
except ImportError:  # pragma: no cover - direct-script compatibility
    from run_traffic_six import TRAFFIC_DATASETS, run_one


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT / "configs" / "gatedprov_traffic_six.yaml"
DEFAULT_PROTOCOL = ROOT / "configs" / "gatedprov_scio_aligned.yaml"
TRAINABLE_GROUPS = ("main", "leave_one_out", "component_ladder", "fusion")


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _load_yaml(path: str) -> Dict[str, object]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("configuration root must be a mapping: %s" % path)
    return value


def _variants(protocol: Mapping[str, object], group: str) -> List[str]:
    groups = protocol.get("groups")
    if not isinstance(groups, Mapping) or group not in groups:
        raise KeyError("missing experiment group: %s" % group)
    specification = groups[group]
    if not isinstance(specification, Mapping):
        raise TypeError("group specification must be a mapping")
    variants = specification.get("variants")
    if not isinstance(variants, list) or not variants:
        raise ValueError("group has no variants: %s" % group)
    values = [str(value) for value in variants]
    if group == "fusion" and "standard_mha" in values:
        raise ValueError("the preregistered public fusion table excludes Standard MHA")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", default=str(DEFAULT_BASE))
    parser.add_argument("--protocol-config", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--group", choices=TRAINABLE_GROUPS, default="main")
    parser.add_argument("--only-variant", default=None)
    parser.add_argument("--dataset", choices=("all",) + TRAFFIC_DATASETS, default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--raw-pretrain-epochs", type=int, default=None)
    parser.add_argument("--inject-raw-attribute", action="store_true")
    parser.add_argument("--disable-raw-logit-residual", action="store_true")
    parser.add_argument("--dynamic-average-anchor", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    base = _load_yaml(args.base_config)
    protocol = _load_yaml(args.protocol_config)
    # Protocol-level overrides are applied before any data are loaded.  They
    # are stored in the resolved config and cannot depend on test outcomes.
    for section, override_key in (
        ("model", "model_overrides"),
        ("training", "training_overrides"),
        ("loss", "loss_overrides"),
    ):
        overrides = protocol.get(override_key, {})
        if not isinstance(overrides, Mapping):
            raise TypeError("%s must be a mapping" % override_key)
        base[section].update(overrides)
    if args.inject_raw_attribute:
        base["model"]["raw_expert_inject_attribute"] = True
    if args.disable_raw_logit_residual:
        base["model"]["raw_expert_logit_residual"] = False
    if args.dynamic_average_anchor:
        base["model"]["dynamic_average_anchor"] = True
    datasets = list(base["data"]["datasets"]) if args.dataset == "all" else [args.dataset]
    variants = _variants(protocol, args.group)
    if args.only_variant is not None:
        if args.only_variant not in variants:
            raise ValueError("variant is not registered for group %s: %s" % (
                args.group, args.only_variant
            ))
        variants = [args.only_variant]
    group_specification = protocol["groups"][args.group]
    if not isinstance(group_specification, Mapping):
        raise TypeError("group specification must be a mapping")
    epochs_override = (
        args.epochs
        if args.epochs is not None
        else group_specification.get("epochs")
    )
    raw_pretrain_epochs = (
        args.raw_pretrain_epochs
        if args.raw_pretrain_epochs is not None
        else group_specification.get("raw_pretrain_epochs")
    )
    if raw_pretrain_epochs is not None:
        raw_pretrain_epochs = int(raw_pretrain_epochs)
        base["training"]["raw_pretrain_epochs"] = raw_pretrain_epochs
        for dataset_override in base.get("dataset_overrides", {}).values():
            dataset_override["raw_pretrain_epochs"] = raw_pretrain_epochs
    run_name = args.run_name or (
        "%s_%s" % (args.group, datetime.now().strftime("%Y%m%d_%H%M%S"))
    )
    run_root = ROOT / str(base["output"]["root"]) / "scio_aligned" / run_name
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "resolved_base_config.json").write_text(
        json.dumps(base, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (run_root / "resolved_protocol_config.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest = {
        "group": args.group,
        "datasets": datasets,
        "variants": variants,
        "device": args.device,
        "quick": bool(args.quick),
        "epochs_override": epochs_override,
        "raw_pretrain_epochs": raw_pretrain_epochs,
        "raw_expert_inject_attribute": bool(args.inject_raw_attribute),
        "raw_expert_logit_residual_disabled": bool(args.disable_raw_logit_residual),
        "dynamic_average_anchor": bool(args.dynamic_average_anchor),
        "selection_scope": "fit_and_validation_only",
    }
    (run_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    rows: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []
    device = torch.device(args.device)
    for dataset in datasets:
        for variant in variants:
            print("[suite] group=%s dataset=%s variant=%s" % (
                args.group, dataset, variant
            ), flush=True)
            try:
                result = run_one(
                    dataset=dataset,
                    variant=variant,
                    config=base,
                    device=device,
                    run_root=run_root,
                    epochs_override=(
                        None if epochs_override is None else int(epochs_override)
                    ),
                    quick=args.quick,
                    protocol_override="scio_aligned_fixed_split_validation_locked_test",
                )
                rows.append(dict(result))
                _write_csv(run_root / "summary.csv", rows)
            except Exception as error:
                failure = {
                    "dataset": dataset,
                    "variant": variant,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                }
                failures.append(failure)
                (run_root / "failures.json").write_text(
                    json.dumps(failures, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                if args.fail_fast:
                    raise
    if not failures:
        (run_root / "failures.json").write_text("[]\n", encoding="utf-8")
    print("Results: %s" % (run_root / "summary.csv"), flush=True)
    print("Failures: %s" % (run_root / "failures.json"), flush=True)


if __name__ == "__main__":
    main()
