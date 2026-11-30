"""Build one auditable WWW 2027 evidence bundle from completed CSV artifacts."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence


ROOT = Path("outputs/www2027_final")
FIELDS = (
    "average_continual_f1",
    "worst_phase_f1",
    "average_continual_auprc",
    "worst_phase_auprc",
    "average_ece",
    "average_brier",
    "average_nll",
    "final_forgetting",
    "average_adaptation_gain",
)


def _read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _summary(directory: str) -> Dict[str, str]:
    return _read_rows(ROOT / directory / "continual_summary.csv")[0]


def _write(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _selected(label: str, protocol: str, row: Mapping[str, str]) -> Dict[str, object]:
    output: Dict[str, object] = {"method": label, "protocol": protocol}
    output.update({field: row.get(field, "nan") for field in FIELDS})
    return output


def _markdown_table(rows: Iterable[Mapping[str, object]], columns: Sequence[str]) -> str:
    labels = {
        "method": "Method",
        "ablation": "Variant",
        "average_continual_f1": "Avg F1",
        "worst_phase_f1": "Worst F1",
        "average_continual_auprc": "Avg AUPRC",
        "worst_phase_auprc": "Worst AUPRC",
        "average_ece": "ECE (lower)",
        "average_brier": "Brier (lower)",
        "average_nll": "NLL (lower)",
        "delta_f1_vs_full": "Delta F1",
        "delta_auprc_vs_full": "Delta AUPRC",
        "metric": "Metric",
        "competitor": "Competitor",
        "mean_difference": "Mean difference",
        "ci95_low": "95% CI low",
        "ci95_high": "95% CI high",
        "cohen_dz": "Cohen dz",
        "p_exact": "Exact p",
        "p_holm": "Holm p",
        "dataset": "Dataset",
        "fusion": "Fusion",
        "graphs": "Graphs",
        "f1": "F1",
        "far": "FAR",
        "pooled_auprc": "Pooled AUPRC",
        "pooled_ece": "ECE (lower)",
        "severity": "Severity",
        "average_f1": "Avg F1",
        "average_auprc": "Avg AUPRC",
        "f1_degradation": "F1 degradation",
        "auprc_degradation": "AUPRC degradation",
    }
    materialized = list(rows)
    lines = [
        "| " + " | ".join(labels.get(column, column) for column in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in materialized:
        values = []
        for column in columns:
            value = row[column]
            if column not in ("method", "ablation", "protocol"):
                try:
                    value = "%.4f" % float(value)
                except (TypeError, ValueError):
                    pass
            values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    enhanced_main = [
        _selected("GatedProv + guarded prototype adapter", "enhanced_multiview", _summary("e3_adapter_metrics")),
        _selected("Frozen GatedProv", "enhanced_multiview", _summary("e3_frozen_gated_metrics")),
        _selected("Standard MHA", "enhanced_multiview", _summary("e3_frozen_mha_metrics")),
    ]
    continual_rows = _read_rows(ROOT / "e3_continual_baselines" / "continual_summary.csv")
    for strategy in ("naive_sequential_ft", "experience_replay"):
        row = next(item for item in continual_rows if item["strategy"] == strategy)
        enhanced_main.append(_selected(strategy, "enhanced_multiview", row))
    _write(ROOT / "main_continual_results.csv", enhanced_main)

    e5_sources = (
        ("GatedProv + ranking-aware adapter", "e5_seconds_rankguard_shrink"),
        ("Standard MHA", "e5_seconds_mha"),
    )
    e5_external = [
        _selected(label, "e5_attack_window_seconds_earlystop", _summary(directory))
        for label, directory in e5_sources
    ]
    _write(ROOT / "external_e5_results.csv", e5_external)

    formal_sources = (
        ("Pre-softmax GatedProv", "e3_formal_gated_metrics"),
        ("Standard MHA", "e3_formal_mha_metrics"),
        ("Average fusion", "e3_frozen_average_metrics"),
        ("Post-softmax scalar gate", "e3_frozen_postsoftmax_metrics"),
        ("Static STGAN-style", "e3_frozen_stgan_metrics"),
    )
    formal = [
        _selected(label, "formal_common_objective", _summary(directory))
        for label, directory in formal_sources
    ]
    _write(ROOT / "formal_fusion_baselines.csv", formal)

    ablations = _read_rows(
        ROOT / "cached_intervention_ablation" / "continual_summary.csv"
    )
    full = next(row for row in ablations if row["ablation"] == "full")
    ablation_output = []
    for row in ablations:
        item: Dict[str, object] = dict(row)
        item["delta_f1_vs_full"] = float(row["average_continual_f1"]) - float(full["average_continual_f1"])
        item["delta_auprc_vs_full"] = float(row["average_continual_auprc"]) - float(full["average_continual_auprc"])
        ablation_output.append(item)
    _write(ROOT / "intervention_ablation_results.csv", ablation_output)

    final_phase = [
        row
        for row in _read_rows(ROOT / "e3_adapter_metrics" / "phase_metrics.csv")
        if row["split"] == "evaluation"
    ]
    phase_columns = (
        "phase", "pre_or_post", "precision", "recall", "f1", "mcc", "far",
        "auprc", "ece", "brier", "nll", "adaptation_gain", "forgetting",
        "gpu_peak_mb", "end_to_end_events_per_second", "adaptation_seconds",
        "model_update_accepted", "prototype_adapter_update_accepted",
        "prototype_adapter_weight_after", "trainable_parameters", "total_parameters",
    )
    _write(
        ROOT / "final_adapter_phasewise.csv",
        [{column: row[column] for column in phase_columns} for row in final_phase],
    )

    e5_phase = [
        row
        for row in _read_rows(ROOT / "e5_seconds_rankguard_shrink" / "phase_metrics.csv")
        if row["split"] == "evaluation"
    ]
    _write(
        ROOT / "e5_adapter_phasewise.csv",
        [{column: row[column] for column in phase_columns} for row in e5_phase],
    )

    significance = _read_rows(ROOT / "e3_paired_significance.csv")
    e5_significance = _read_rows(ROOT / "e5_seconds_paired_significance.csv")
    graph_results = (
        _read_rows(ROOT / "graph_level_external" / "streamspot" / "summary.csv")
        + _read_rows(ROOT / "graph_level_external" / "unicorn_wget" / "summary.csv")
    )
    _write(ROOT / "graph_level_external_results.csv", graph_results)
    gate_drift = _read_rows(
        ROOT / "e3_gate_drift_reliability" / "severity_summary.csv"
    )
    gate_drift_selected = [
        row for row in gate_drift if float(row["severity"]) in (0.0, 0.5, 1.0)
    ]
    _write(ROOT / "gate_drift_reliability_results.csv", gate_drift_selected)
    adapter_sources = (
        ("frozen_10pct", "e5_seconds_frozen_gated_rankguard"),
        ("rank_guard_10pct", "e5_seconds_rankguard_adapter"),
        ("rank_guard_shrink_10pct", "e5_seconds_rankguard_shrink"),
        ("frozen_20pct", "e5_seconds_frozen_gated_label20"),
        ("rank_guard_shrink_20pct", "e5_seconds_rankguard_label20"),
    )
    adapter_diagnostics = [
        _selected(label, "e5_adapter_diagnostic", _summary(directory))
        for label, directory in adapter_sources
    ]
    _write(ROOT / "e5_adapter_diagnostics.csv", adapter_diagnostics)
    columns = (
        "method", "average_continual_f1", "worst_phase_f1",
        "average_continual_auprc", "worst_phase_auprc", "average_ece",
        "average_brier", "average_nll",
    )
    ablation_columns = (
        "ablation", "average_continual_f1", "delta_f1_vs_full",
        "average_continual_auprc", "delta_auprc_vs_full", "average_ece",
        "average_brier", "average_nll",
    )
    significance_columns = (
        "metric", "competitor", "mean_difference", "ci95_low", "ci95_high",
        "cohen_dz", "p_exact", "p_holm",
    )
    graph_columns = (
        "dataset", "fusion", "graphs", "f1", "far", "mean_fold_f1",
        "mean_fold_mcc", "pooled_auprc", "pooled_ece", "pooled_brier",
        "pooled_nll", "parameters",
    )
    gate_columns = (
        "variant", "severity", "average_f1", "f1_degradation",
        "average_auprc", "auprc_degradation", "average_far", "average_ece",
    )
    text = """# WWW 2027 E3 + E5 evidence bundle (seed 13, four continual phases)

## Outcome

The guarded prototype adapter has the best average/worst F1 in the enhanced
continual comparison. It does **not** dominate every AUPRC/calibration result,
and four phase-level pairs are insufficient for corrected statistical
significance. These results are evidence of utility, not a guarantee of WWW
acceptance.

## Enhanced continual comparison

%s

Naive fine-tuning and replay reduce to the frozen model because every gradient
update was rejected by the same safety guard. The prototype residual is the
only accepted adaptation mechanism in phases 2--4.

## Five-way fusion baseline (one common formal training objective)

%s

This table isolates the original common-objective fusion runs. It must not be
mixed with the enhanced auxiliary-loss table when claiming a controlled
comparison. Formal GatedProv ranks best in AUPRC but not F1; formal MHA and
post-softmax gating have the best F1/calibration in this table.

## Complete post-training intervention ablation

%s

The intervention table freezes the Phase-0 encoders/parameters and replays the
same guarded prototype adapter from one shared chronological cache. The `full`
row exactly reproduces the independently executed final adapter metrics. It is
not presented as an independently retrained ablation.

## Lightweight paired statistics

Exact two-sided phase-level sign-flip tests plus 2,000 paired bootstrap samples
were used. Holm-adjusted p-values are all 1.0. With only four chronological
phases, the test has low power; effect sizes and confidence intervals are
reported in `e3_paired_significance.csv`.

## External E5 attack-window protocol

%s

E5 uses 166,776 chronologically sorted CDM20 events selected by symmetric
record-index windows around the 124 official ground-truth UUIDs. The stream is
split into one Phase-0 block and four continual blocks of 33,356 events; every
block and every Phase-0 train/validation/anchor slice contains both classes.
CDM `timestampNanos` values are converted to Unix seconds before TGN encoding
and delay measurement.
The table uses Phase-0 validation-AUPRC checkpoint selection with a 20-epoch
cap and patience 4 for both fusion methods.

GatedProv has better average AUPRC and calibration than MHA, but all parameter
and prototype-residual candidates were rejected, leaving prototype weight 0.
Thus E5 supports the fusion, not the continual-adaptation mechanism. Both
methods have zero F1 in Phase 3.

%s

The four AUPRC phase differences all favor GatedProv and the paired bootstrap
CI excludes zero, but the exact test is not significant after Holm correction
(p=0.25). F1 is also not significant. This protocol is exploratory: validation
early stopping was introduced after inspecting the first E5 diagnostic run,
so a new untouched dataset or preregistered replication is required for a
confirmatory claim.

## E5 adapter diagnosis

Ranking-aware prototype selection, a conservative weight grid, and a 20%%
adaptation-label budget were evaluated from matched frozen Phase-0 checkpoints.
Every safe parameter/prototype candidate was still rejected. The paired frozen
and adapter summaries are identical in `e5_adapter_diagnostics.csv`. This is a
negative result: E5 does not currently validate the continual adapter.

## Asynchronous view-drift gate stress

%s

One view is deterministically permuted across nodes in round-robin phase order.
All variants receive the same clean/corrupted fusion-head training and the same
attention-reliability supervision. At severity 1.0, full GatedProv has higher
F1 than MHA but substantially lower AUPRC than no-memory, output-gate-one, and
MHA. Memory/output gates therefore remain unsupported; the defensible design
is to simplify the gate claim instead of treating this as positive evidence.

## Separate graph-level external protocol

%s

StreamSpot and Unicorn-Wget use nested five-fold graph-level CV; graph/file IDs
and content hashes are excluded, standardization is fit on inner-train only,
and checkpoint/threshold selection uses inner validation only. StreamSpot
favors GatedProv in F1 but not pooled AUPRC; Unicorn-Wget favors MHA. Fold-level
exact tests are provided in `graph_level_external/paired_significance.csv` and
none survive Holm correction. These results establish a valid graph-level
extension, not universal superiority.

## Reproducibility and limitations

- One seed and four phases were used per the runtime constraint; no mean/std
  claim is made for this final bundle.
- PyTorch warned that CUDA `scatter_reduce`/`bincount` lack fully deterministic
  implementations under warn-only mode.
- StreamSpot and Unicorn Wget are graph-level datasets without equivalent event
  timestamps. They require separate, explicitly labelled graph-level
  external-generalization protocols and cannot be merged into the E3/E5
  node-level continual table.
- Top-tier acceptance cannot be guaranteed. The remaining critical evidence is
  a preregistered or untouched external provenance confirmation plus stronger
  replicated statistics.

## Artifacts

- `main_continual_results.csv`
- `formal_fusion_baselines.csv`
- `intervention_ablation_results.csv`
- `final_adapter_phasewise.csv`
- `e3_paired_significance.csv`
- `external_e5_results.csv`
- `e5_adapter_phasewise.csv`
- `e5_seconds_paired_significance.csv`
- `e5_timestamp_scale_report.json`
- `e5_validation_seconds.json`
- `e5_adapter_diagnostics.csv`
- `gate_drift_reliability_results.csv`
- `graph_level_external_results.csv`
- `graph_level_external/paired_significance.csv`
""" % (
        _markdown_table(enhanced_main, columns),
        _markdown_table(formal, columns),
        _markdown_table(ablation_output, ablation_columns),
        _markdown_table(e5_external, columns),
        _markdown_table(e5_significance, significance_columns),
        _markdown_table(gate_drift_selected, gate_columns),
        _markdown_table(graph_results, graph_columns),
    )
    (ROOT / "WWW2027_FINAL_E3_REPORT.md").write_text(text, encoding="utf-8")
    (ROOT / "WWW2027_FINAL_REPORT.md").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
