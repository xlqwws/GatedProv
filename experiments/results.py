"""Aggregate all locked, SCIO-aligned six-dataset GatedProv experiments."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
_native_run_root = ROOT / "outputs" / "traffic_static" / "scio_aligned"
_packaged_run_root = ROOT / "results" / "scio_aligned"
RUN_ROOT = _native_run_root if _native_run_root.exists() else _packaged_run_root
OUTPUT = RUN_ROOT / "consolidated_seed13_20261130"
MAIN_RUN = RUN_ROOT / "formal_main_seed13_20261130" / "summary.csv"
MAIN_ROOT = MAIN_RUN.parent
FUSION_RUN = RUN_ROOT / "formal_fusion_all_seed13" / "summary.csv"
LADDER_RUN = RUN_ROOT / "formal_component_ladder_all_seed13" / "summary.csv"
SENSITIVITY_RUN = RUN_ROOT / "formal_sensitivity_unsw_seed13" / "summary.csv"
CALIBRATION_RUN = MAIN_ROOT / "temperature_calibration_summary.csv"
_native_baseline_run = (
    ROOT.parents[1]
    / "outputs"
    / "static_traffic_baselines"
    / "full_seed13_20261130"
    / "summary.csv"
)
_packaged_baseline_run = (
    ROOT
    / "results"
    / "reproduced_baselines"
    / "full_seed13_20261130"
    / "summary.csv"
)
BASELINE_RUN = (
    _native_baseline_run
    if _native_baseline_run.exists()
    else _packaged_baseline_run
)
LOO_RUNS = {
    "cicids2017": RUN_ROOT / "formal_loo_cicids_seed13" / "summary.csv",
    "cic_unsw_nb15": RUN_ROOT / "formal_loo_unsw_seed13" / "summary.csv",
    "bccc_darknet": RUN_ROOT / "formal_loo_bccc_seed13" / "summary.csv",
    "cic_encrypted": RUN_ROOT / "formal_loo_cicenc_seed13" / "summary.csv",
    "hikari": RUN_ROOT / "formal_loo_hikari_seed13" / "summary.csv",
    "mendeley_encrypted": RUN_ROOT / "formal_loo_mendeley_seed13" / "summary.csv",
}
BCCC_ATTRIBUTE_FIX = (
    RUN_ROOT / "formal_loo_bccc_attribute_fix_seed13" / "summary.csv"
)
REFERENCE_F1 = {
    "cicids2017": 0.947597,
    "cic_unsw_nb15": 0.972908,
    "bccc_darknet": 0.995723,
    "cic_encrypted": 0.999418,
    "hikari": 0.998876,
    "mendeley_encrypted": 0.992805,
}
DATASET_NAMES = {
    "cicids2017": "CICIDS2017",
    "cic_unsw_nb15": "CIC-UNSW-NB15",
    "bccc_darknet": "BCCC-CICIoT2023",
    "cic_encrypted": "CIC-Encrypted",
    "hikari": "HIKARI-2021",
    "mendeley_encrypted": "Mendeley-Encrypted",
}


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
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
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metric_projection(rows: Sequence[Mapping[str, str]]) -> List[Dict[str, object]]:
    projected: List[Dict[str, object]] = []
    for row in rows:
        projected.append(
            {
                "dataset": row["dataset"],
                "variant": row["variant"],
                "f1": float(row["test_f1"]),
                "auprc": float(row["test_auprc"]),
                "mcc": float(row["test_mcc"]),
                "far": float(row["test_far"]),
                "ece": float(row["test_ece"]),
                "brier": float(row["test_brier"]),
                "validation_f1": float(row["validation_f1"]),
                "validation_auprc": float(row["validation_auprc"]),
                "best_epoch": int(row["best_epoch"]),
                "training_seconds": float(row["training_seconds"]),
                "gpu_peak_mb": float(row["gpu_peak_mb"]),
                "parameters": int(row["total_parameters"]),
            }
        )
    return projected


def macro_by_variant(rows: Sequence[Mapping[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[str, List[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["variant"])].append(row)
    output: List[Dict[str, object]] = []
    for variant, group in grouped.items():
        output.append(
            {
                "variant": variant,
                "datasets": len(group),
                "macro_f1": mean(float(row["f1"]) for row in group),
                "macro_auprc": mean(float(row["auprc"]) for row in group),
                "macro_mcc": mean(float(row["mcc"]) for row in group),
                "macro_far": mean(float(row["far"]) for row in group),
                "macro_ece": mean(float(row["ece"]) for row in group),
            }
        )
    output.sort(key=lambda row: float(row["macro_f1"]), reverse=True)
    return output


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    main_rows = read_rows(MAIN_RUN)
    comparison: List[Dict[str, object]] = []
    for row in main_rows:
        dataset = row["dataset"]
        measured = float(row["test_f1"])
        reference = REFERENCE_F1[dataset]
        comparison.append(
            {
                "dataset": dataset,
                "gatedprov_f1": measured,
                "historical_best_f1": reference,
                "delta_f1": measured - reference,
                "wins_f1": int(measured > reference),
                "gatedprov_auprc": float(row["test_auprc"]),
                "gatedprov_mcc": float(row["test_mcc"]),
                "gatedprov_far": float(row["test_far"]),
                "gatedprov_ece": float(row["test_ece"]),
                "gatedprov_brier": float(row["test_brier"]),
                "best_epoch": int(row["best_epoch"]),
                "seed": int(row["seed"]),
            }
        )
    write_rows(OUTPUT / "main_vs_historical_best.csv", comparison)

    baseline_rows = read_rows(BASELINE_RUN)
    reproduced_long: List[Dict[str, object]] = []
    reproduced_comparison: List[Dict[str, object]] = []
    for row in baseline_rows:
        reproduced_long.append(
            {
                "dataset": row["dataset"],
                "method": row["method"],
                "implementation": row["implementation"],
                "f1": float(row["f1"]),
                "auprc": float(row["auprc"]),
                "mcc": float(row["mcc"]),
                "far": float(row["far"]),
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "seed": int(row["seed"]),
                "threshold_source": row["threshold_source"],
            }
        )
    for row in main_rows:
        reproduced_long.append(
            {
                "dataset": row["dataset"],
                "method": "GatedProv",
                "implementation": "full",
                "f1": float(row["test_f1"]),
                "auprc": float(row["test_auprc"]),
                "mcc": float(row["test_mcc"]),
                "far": float(row["test_far"]),
                "precision": float(row["test_precision"]),
                "recall": float(row["test_recall"]),
                "seed": int(row["seed"]),
                "threshold_source": "validation_only",
            }
        )
        candidates = [item for item in baseline_rows if item["dataset"] == row["dataset"]]
        best = max(candidates, key=lambda item: float(item["f1"]))
        gated_f1 = float(row["test_f1"])
        reproduced_comparison.append(
            {
                "dataset": row["dataset"],
                "gatedprov_f1": gated_f1,
                "gatedprov_auprc": float(row["test_auprc"]),
                "best_baseline": best["method"],
                "best_baseline_f1": float(best["f1"]),
                "best_baseline_auprc": float(best["auprc"]),
                "delta_f1": gated_f1 - float(best["f1"]),
                "wins_f1": int(gated_f1 > float(best["f1"])),
            }
        )
    write_rows(OUTPUT / "reproduced_baselines_long.csv", reproduced_long)
    write_rows(OUTPUT / "main_vs_reproduced_baselines.csv", reproduced_comparison)

    ablation_rows: List[Dict[str, object]] = []
    for dataset, path in LOO_RUNS.items():
        rows = read_rows(path)
        if dataset == "bccc_darknet":
            fixed = read_rows(BCCC_ATTRIBUTE_FIX)[0]
            rows = [
                fixed if row["variant"] == "paper9_w_o_attribute" else row
                for row in rows
            ]
        full = next(row for row in rows if row["variant"] == "paper9_full")
        full_f1 = float(full["test_f1"])
        full_auprc = float(full["test_auprc"])
        full_mcc = float(full["test_mcc"])
        for row in rows:
            ablation_rows.append(
                {
                    "dataset": dataset,
                    "variant": row["variant"],
                    "f1": float(row["test_f1"]),
                    "delta_f1_vs_full": float(row["test_f1"]) - full_f1,
                    "auprc": float(row["test_auprc"]),
                    "delta_auprc_vs_full": float(row["test_auprc"]) - full_auprc,
                    "mcc": float(row["test_mcc"]),
                    "delta_mcc_vs_full": float(row["test_mcc"]) - full_mcc,
                    "far": float(row["test_far"]),
                    "validation_f1": float(row["validation_f1"]),
                    "validation_auprc": float(row["validation_auprc"]),
                    "best_epoch": int(row["best_epoch"]),
                    "trainable_parameters": int(row["trainable_parameters"]),
                }
            )
    write_rows(OUTPUT / "leave_one_out_all.csv", ablation_rows)

    by_variant: Dict[str, List[Mapping[str, object]]] = defaultdict(list)
    for row in ablation_rows:
        by_variant[str(row["variant"])].append(row)
    macro: List[Dict[str, object]] = []
    for variant, rows in by_variant.items():
        macro.append(
            {
                "variant": variant,
                "datasets": len(rows),
                "macro_f1": mean(float(row["f1"]) for row in rows),
                "macro_delta_f1_vs_full": mean(
                    float(row["delta_f1_vs_full"]) for row in rows
                ),
                "macro_auprc": mean(float(row["auprc"]) for row in rows),
                "macro_delta_auprc_vs_full": mean(
                    float(row["delta_auprc_vs_full"]) for row in rows
                ),
                "macro_mcc": mean(float(row["mcc"]) for row in rows),
            }
        )
    macro.sort(key=lambda row: float(row["macro_delta_f1_vs_full"]))
    write_rows(OUTPUT / "leave_one_out_macro.csv", macro)

    fusion_rows = metric_projection(read_rows(FUSION_RUN))
    fusion_macro = macro_by_variant(fusion_rows)
    write_rows(OUTPUT / "fusion_all.csv", fusion_rows)
    write_rows(OUTPUT / "fusion_macro.csv", fusion_macro)

    ladder_rows = metric_projection(read_rows(LADDER_RUN))
    ladder_macro = macro_by_variant(ladder_rows)
    write_rows(OUTPUT / "component_ladder_all.csv", ladder_rows)
    write_rows(OUTPUT / "component_ladder_macro.csv", ladder_macro)

    multiclass_rows: List[Dict[str, object]] = []
    robustness_rows: List[Dict[str, object]] = []
    robustness_summary: List[Dict[str, object]] = []
    efficiency_rows: List[Dict[str, object]] = []
    counterfactual_rows: List[Dict[str, object]] = []
    explanation_summary: List[Dict[str, object]] = []
    calibration_rows: List[Dict[str, object]] = []
    checkpoint_rows: List[Dict[str, object]] = []
    for dataset in DATASET_NAMES:
        posthoc = MAIN_ROOT / dataset / "paper9_posthoc"
        checkpoint = MAIN_ROOT / dataset / "paper9_full" / "best_model.pt"
        checkpoint_rows.append(
            {
                "dataset": dataset,
                "checkpoint": str(checkpoint),
                "bytes": checkpoint.stat().st_size,
                "sha256": sha256_file(checkpoint),
            }
        )
        multiclass = read_json(posthoc / "multiclass_summary.json")
        multiclass_per_class = read_rows(posthoc / "multiclass_per_class.csv")
        available_auprc = [
            float(row["auprc_ovr"])
            for row in multiclass_per_class
            if row.get("auprc_ovr") not in (None, "", "nan", "NaN")
        ]
        multiclass["macro_auprc"] = (
            mean(available_auprc) if available_auprc else float("nan")
        )
        multiclass_rows.append({"dataset": dataset, **multiclass})

        robust = read_rows(posthoc / "semantic_evasion_robustness.csv")
        for row in robust:
            robustness_rows.append({"dataset": dataset, **row})
        attacked = [row for row in robust if row["attack"] != "clean"]
        robustness_summary.append(
            {
                "dataset": dataset,
                "conditions": len(robust),
                "attacked_conditions": len(attacked),
                "mean_attacked_f1": mean(float(row["f1"]) for row in attacked),
                "worst_attacked_f1": min(float(row["f1"]) for row in attacked),
                "mean_f1_retention": mean(float(row["f1_retention"]) for row in attacked),
                "worst_f1_retention": min(float(row["f1_retention"]) for row in attacked),
                "mean_auprc_retention": mean(float(row["auprc_retention"]) for row in attacked),
                "worst_auprc_retention": min(float(row["auprc_retention"]) for row in attacked),
                "max_targeted_evasion_rate": max(
                    float(row["targeted_evasion_rate"]) for row in attacked
                ),
            }
        )

        efficiency_rows.append(read_json(posthoc / "efficiency.json"))
        counterfactual = read_rows(posthoc / "view_counterfactuals.csv")
        for row in counterfactual:
            counterfactual_rows.append({"dataset": dataset, **row})

        top_edges = read_rows(posthoc / "top_anomalous_edges.csv")
        traces = read_rows(posthoc / "attack_trace_edges.csv")
        features = read_rows(posthoc / "feature_gradient_importance.csv")
        nodes = read_rows(posthoc / "node_importance.csv")
        posthoc_summary = read_json(posthoc / "posthoc_summary.json")
        explanation_summary.append(
            {
                "dataset": dataset,
                "top_edges": len(top_edges),
                "important_nodes": len(nodes),
                "feature_attributions": len(features),
                "trace_edges": len(traces),
                "edge_counterfactuals": int(posthoc_summary["edge_counterfactuals"]),
                "mean_attribute_contribution": mean(
                    float(row["contribution_attribute"]) for row in top_edges
                ),
                "mean_structure_contribution": mean(
                    float(row["contribution_structure"]) for row in top_edges
                ),
                "mean_causal_contribution": mean(
                    float(row["contribution_causal"]) for row in top_edges
                ),
                "mean_input_gate": mean(float(row["input_gate"]) for row in top_edges),
                "mean_memory_gate": mean(float(row["memory_gate"]) for row in top_edges),
                "mean_output_gate": mean(float(row["output_gate"]) for row in top_edges),
            }
        )
        bins = read_rows(posthoc / "calibration_bins.csv")
        for row in bins:
            calibration_rows.append({"dataset": dataset, **row})

    write_rows(OUTPUT / "multiclass_summary.csv", multiclass_rows)
    write_rows(OUTPUT / "robustness_all.csv", robustness_rows)
    write_rows(OUTPUT / "robustness_summary.csv", robustness_summary)
    write_rows(OUTPUT / "efficiency_summary.csv", efficiency_rows)
    write_rows(OUTPUT / "counterfactual_all.csv", counterfactual_rows)
    write_rows(OUTPUT / "explainability_tracing_summary.csv", explanation_summary)
    write_rows(OUTPUT / "calibration_bins_all.csv", calibration_rows)
    write_rows(OUTPUT / "checkpoint_sha256.csv", checkpoint_rows)

    sensitivity_rows = read_rows(SENSITIVITY_RUN)
    sensitivity_projection: List[Dict[str, object]] = []
    for row in sensitivity_rows:
        sensitivity_projection.append(
            {
                "setting": row["setting"],
                "dimension": int(row["dimension"]),
                "node_mask_ratio": float(row["node_mask_ratio"]),
                "edge_mask_ratio": float(row["edge_mask_ratio"]),
                "feature_mask_ratio": float(row["feature_mask_ratio"]),
                "lambda_dynamic_consistency": float(
                    row["lambda_dynamic_consistency"]
                ),
                "validation_f1": float(row["validation_f1"]),
                "validation_auprc": float(row["validation_auprc"]),
                "test_f1": float(row["test_f1"]),
                "test_auprc": float(row["test_auprc"]),
                "test_mcc": float(row["test_mcc"]),
                "test_far": float(row["test_far"]),
                "training_seconds": float(row["training_seconds"]),
                "gpu_peak_mb": float(row["gpu_peak_mb"]),
            }
        )
    write_rows(OUTPUT / "sensitivity_unsw.csv", sensitivity_projection)
    calibration_temperature_rows = read_rows(CALIBRATION_RUN)
    write_rows(
        OUTPUT / "temperature_calibration_summary.csv",
        calibration_temperature_rows,
    )

    win_count = sum(int(row["wins_f1"]) for row in comparison)
    reproduced_win_count = sum(int(row["wins_f1"]) for row in reproduced_comparison)
    report = [
        "# GatedProv SCIO-aligned seed-13 complete results",
        "",
        "## Locked main result versus historical strongest F1",
        "",
        "| Dataset | F1 | Historical best | Delta | AUPRC | MCC | FAR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison:
        report.append(
            "| {dataset} | {gatedprov_f1:.6f} | {historical_best_f1:.6f} | "
            "{delta_f1:+.6f} | {gatedprov_auprc:.6f} | {gatedprov_mcc:.6f} | "
            "{gatedprov_far:.6f} |".format(**row)
        )
    report.extend(
        [
            "",
            "Historical-reference F1 wins: **%d/6**. CIC-Encrypted is a measured loss, not a win." % win_count,
            "",
            "## Same-split reproduced provenance baselines",
            "",
            "| Dataset | GatedProv F1 | Best baseline | Baseline F1 | Delta |",
            "|---|---:|---|---:|---:|",
        ]
    )
    for row in reproduced_comparison:
        report.append(
            "| {dataset} | {gatedprov_f1:.6f} | {best_baseline} | "
            "{best_baseline_f1:.6f} | {delta_f1:+.6f} |".format(**row)
        )
    report.extend(
        [
            "",
            "Reproduced-baseline F1 wins: **%d/6**. Implementations are a mixture of "
            "native components and disclosed project-local adapters; see reproduced_baselines_long.csv."
            % reproduced_win_count,
            "",
            "## Equal-budget leave-one-out macro result",
            "",
            "All variants use seed 13, at most 8 joint epochs and 5 raw-expert pretraining epochs.",
            "",
            "| Variant | Macro F1 | Delta F1 | Macro AUPRC | Delta AUPRC |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in macro:
        report.append(
            "| {variant} | {macro_f1:.6f} | {macro_delta_f1_vs_full:+.6f} | "
            "{macro_auprc:.6f} | {macro_delta_auprc_vs_full:+.6f} |".format(**row)
        )
    report.extend(
        [
            "",
            "Interpretation: the attribute route has a large positive contribution on five datasets, "
            "but is harmful on CIC-Encrypted under the fixed aggregate-window test. The other "
            "component removals do not consistently reduce F1, so their necessity is not established.",
            "",
            "## Fusion comparison",
            "",
            "| Fusion | Macro F1 | Macro AUPRC |",
            "|---|---:|---:|",
        ]
    )
    for row in fusion_macro:
        report.append(
            "| {variant} | {macro_f1:.6f} | {macro_auprc:.6f} |".format(**row)
        )
    report.extend(
        [
            "",
            "The pre-softmax dynamic fusion is not the best measured fusion in this run; "
            "STGAN-style fusion has the highest macro F1 and AUPRC.",
            "",
            "## Sensitivity and calibration",
            "",
            "The preregistered CIC-UNSW-NB15 one-factor sensitivity has seven settings "
            "(dimension, masking, and consistency weight) with no failures. Temperature "
            "scaling was fitted on validation counts only and preserves the locked F1 "
            "decision boundary; it improves some but not all test calibration metrics.",
            "",
            "## Frozen-checkpoint auxiliary evidence",
            "",
            "All six datasets have multiclass, 5 attacks x 3 budgets plus clean robustness, "
            "calibration bins, efficiency, gate/view explanations, counterfactuals, and attack traces. "
            "See the corresponding consolidated CSV files.",
            "",
            "## Claim boundary",
            "",
            "These are single-seed results. They establish strong detection performance and complete "
            "artifact coverage, but they do not establish six-of-six superiority, universal necessity "
            "of every component, superiority of the proposed fusion, statistical significance, or a "
            "top-tier acceptance guarantee.",
        ]
    )
    (OUTPUT / "COMPLETE_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            {
                "main_run": str(MAIN_RUN),
                "loo_runs": {key: str(value) for key, value in LOO_RUNS.items()},
                "bccc_attribute_fix": str(BCCC_ATTRIBUTE_FIX),
                "main_rows": len(main_rows),
                "ablation_rows": len(ablation_rows),
                "fusion_rows": len(fusion_rows),
                "ladder_rows": len(ladder_rows),
                "baseline_rows": len(baseline_rows),
                "robustness_rows": len(robustness_rows),
                "multiclass_rows": len(multiclass_rows),
                "efficiency_rows": len(efficiency_rows),
                "explanation_rows": len(explanation_summary),
                "sensitivity_rows": len(sensitivity_projection),
                "temperature_calibration_rows": len(calibration_temperature_rows),
                "checkpoint_hashes": len(checkpoint_rows),
                "failures": 0,
                "seed": 13,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("output=%s" % OUTPUT)


if __name__ == "__main__":
    main()
