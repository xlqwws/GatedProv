# WWW 2027 E3 + E5 evidence bundle (seed 13, four continual phases)

## Outcome

The guarded prototype adapter has the best average/worst F1 in the enhanced
continual comparison. It does **not** dominate every AUPRC/calibration result,
and four phase-level pairs are insufficient for corrected statistical
significance. These results are evidence of utility, not a guarantee of WWW
acceptance.

## Enhanced continual comparison

| Method | Avg F1 | Worst F1 | Avg AUPRC | Worst AUPRC | ECE (lower) | Brier (lower) | NLL (lower) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GatedProv + guarded prototype adapter | 0.7750 | 0.7500 | 0.7216 | 0.6463 | 0.0010 | 0.0009 | 0.0039 |
| Frozen GatedProv | 0.7640 | 0.7059 | 0.7183 | 0.6338 | 0.0010 | 0.0009 | 0.0040 |
| Standard MHA | 0.6359 | 0.4615 | 0.7115 | 0.6167 | 0.0009 | 0.0008 | 0.0040 |
| naive_sequential_ft | 0.7640 | 0.7059 | 0.7183 | 0.6338 | 0.0010 | 0.0009 | 0.0040 |
| experience_replay | 0.7640 | 0.7059 | 0.7183 | 0.6338 | 0.0010 | 0.0009 | 0.0040 |

Naive fine-tuning and replay reduce to the frozen model because every gradient
update was rejected by the same safety guard. The prototype residual is the
only accepted adaptation mechanism in phases 2--4.

## Five-way fusion baseline (one common formal training objective)

| Method | Avg F1 | Worst F1 | Avg AUPRC | Worst AUPRC | ECE (lower) | Brier (lower) | NLL (lower) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pre-softmax GatedProv | 0.6348 | 0.5455 | 0.8017 | 0.7189 | 0.0011 | 0.0010 | 0.0046 |
| Standard MHA | 0.7181 | 0.6667 | 0.7418 | 0.6231 | 0.0003 | 0.0003 | 0.0018 |
| Average fusion | 0.6262 | 0.5882 | 0.6126 | 0.5099 | 0.0020 | 0.0011 | 0.0043 |
| Post-softmax scalar gate | 0.7181 | 0.6667 | 0.7416 | 0.6225 | 0.0003 | 0.0003 | 0.0018 |
| Static STGAN-style | 0.5727 | 0.5455 | 0.7951 | 0.6865 | 0.0009 | 0.0008 | 0.0032 |

This table isolates the original common-objective fusion runs. It must not be
mixed with the enhanced auxiliary-loss table when claiming a controlled
comparison. Formal GatedProv ranks best in AUPRC but not F1; formal MHA and
post-softmax gating have the best F1/calibration in this table.

## Complete post-training intervention ablation

| Variant | Avg F1 | Delta F1 | Avg AUPRC | Delta AUPRC | ECE (lower) | Brier (lower) | NLL (lower) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full | 0.7750 | 0.0000 | 0.7216 | 0.0000 | 0.0010 | 0.0009 | 0.0039 |
| no_attribute | 0.4830 | -0.2920 | 0.5539 | -0.1677 | 0.0214 | 0.0051 | 0.0303 |
| no_structure | 0.6709 | -0.1041 | 0.7185 | -0.0031 | 0.0011 | 0.0009 | 0.0044 |
| no_causal | 0.6575 | -0.1175 | 0.6009 | -0.1207 | 0.0006 | 0.0006 | 0.0033 |
| standard_mha | 0.7750 | 0.0000 | 0.7219 | 0.0003 | 0.0027 | 0.0009 | 0.0058 |
| no_input_gate | 0.7640 | -0.0110 | 0.7182 | -0.0034 | 0.0010 | 0.0009 | 0.0041 |
| no_memory_gate | 0.7750 | 0.0000 | 0.7204 | -0.0012 | 0.0012 | 0.0009 | 0.0043 |
| output_gate_one | 0.7750 | 0.0000 | 0.7202 | -0.0014 | 0.0011 | 0.0010 | 0.0043 |
| no_adaptive_feedforward | 0.7327 | -0.0423 | 0.7631 | 0.0415 | 0.0009 | 0.0007 | 0.0033 |
| no_prototype_distillation | 0.7640 | -0.0110 | 0.7183 | -0.0033 | 0.0010 | 0.0009 | 0.0040 |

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

| Method | Avg F1 | Worst F1 | Avg AUPRC | Worst AUPRC | ECE (lower) | Brier (lower) | NLL (lower) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GatedProv + ranking-aware adapter | 0.1964 | 0.0000 | 0.2751 | 0.1364 | 0.0434 | 0.0304 | 0.0893 |
| Standard MHA | 0.1881 | 0.0000 | 0.2415 | 0.1259 | 0.1318 | 0.0642 | 0.2067 |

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

| Metric | Competitor | Mean difference | 95% CI low | 95% CI high | Cohen dz | Exact p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| f1 | standard_mha | 0.0083 | -0.0694 | 0.0734 | 0.0935 | 1.0000 | 1.0000 |
| auprc | standard_mha | 0.0336 | 0.0135 | 0.0508 | 1.6380 | 0.1250 | 0.2500 |

The four AUPRC phase differences all favor GatedProv and the paired bootstrap
CI excludes zero, but the exact test is not significant after Holm correction
(p=0.25). F1 is also not significant. This protocol is exploratory: validation
early stopping was introduced after inspecting the first E5 diagnostic run,
so a new untouched dataset or preregistered replication is required for a
confirmatory claim.

## E5 adapter diagnosis

Ranking-aware prototype selection, a conservative weight grid, and a 20%
adaptation-label budget were evaluated from matched frozen Phase-0 checkpoints.
Every safe parameter/prototype candidate was still rejected. The paired frozen
and adapter summaries are identical in `e5_adapter_diagnostics.csv`. This is a
negative result: E5 does not currently validate the continual adapter.

## Asynchronous view-drift gate stress

| variant | Severity | Avg F1 | F1 degradation | Avg AUPRC | AUPRC degradation | average_far | ECE (lower) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full | 0.0000 | 0.7640 | 0.0000 | 0.7208 | 0.0000 | 0.0001 | 0.0010 |
| full | 0.5000 | 0.6967 | 0.0673 | 0.6679 | 0.0530 | 0.0001 | 0.0011 |
| full | 1.0000 | 0.2659 | 0.4981 | 0.2965 | 0.4244 | 0.0001 | 0.0010 |
| no_input_gate | 0.0000 | 0.7640 | 0.0000 | 0.7208 | 0.0000 | 0.0001 | 0.0011 |
| no_input_gate | 0.5000 | 0.6967 | 0.0673 | 0.6671 | 0.0538 | 0.0001 | 0.0011 |
| no_input_gate | 1.0000 | 0.2659 | 0.4981 | 0.2927 | 0.4281 | 0.0001 | 0.0011 |
| no_memory_gate | 0.0000 | 0.7750 | 0.0000 | 0.7205 | 0.0000 | 0.0001 | 0.0016 |
| no_memory_gate | 0.5000 | 0.6959 | 0.0791 | 0.6797 | 0.0408 | 0.0001 | 0.0016 |
| no_memory_gate | 1.0000 | 0.2500 | 0.5250 | 0.3755 | 0.3450 | 0.0000 | 0.0017 |
| output_gate_one | 0.0000 | 0.7536 | 0.0000 | 0.7203 | 0.0000 | 0.0001 | 0.0013 |
| output_gate_one | 0.5000 | 0.6810 | 0.0726 | 0.6719 | 0.0484 | 0.0001 | 0.0014 |
| output_gate_one | 1.0000 | 0.2659 | 0.4877 | 0.3771 | 0.3431 | 0.0001 | 0.0014 |
| standard_mha | 0.0000 | 0.7750 | 0.0000 | 0.7216 | 0.0000 | 0.0001 | 0.0046 |
| standard_mha | 0.5000 | 0.7167 | 0.0583 | 0.6814 | 0.0401 | 0.0001 | 0.0058 |
| standard_mha | 1.0000 | 0.2364 | 0.5386 | 0.3652 | 0.3564 | 0.0001 | 0.0071 |

One view is deterministically permuted across nodes in round-robin phase order.
All variants receive the same clean/corrupted fusion-head training and the same
attention-reliability supervision. At severity 1.0, full GatedProv has higher
F1 than MHA but substantially lower AUPRC than no-memory, output-gate-one, and
MHA. Memory/output gates therefore remain unsupported; the defensible design
is to simplify the gate claim instead of treating this as positive evidence.

## Separate graph-level external protocol

| Dataset | Fusion | Graphs | F1 | FAR | mean_fold_f1 | mean_fold_mcc | Pooled AUPRC | ECE (lower) | pooled_brier | pooled_nll | parameters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| StreamSpot | gatedprov | 600.0000 | 0.9583 | 0.0000 | 0.9564 | 0.9511 | 0.8691 | 0.3717 | 0.2182 | 0.6288 | 110037.0000 |
| StreamSpot | standard_mha | 600.0000 | 0.9305 | 0.0000 | 0.9268 | 0.9198 | 0.9403 | 0.4151 | 0.2029 | 0.5980 | 109569.0000 |
| StreamSpot | average | 600.0000 | 0.9529 | 0.0000 | 0.9525 | 0.9454 | 0.8589 | 0.3897 | 0.2319 | 0.6568 | 35009.0000 |
| Unicorn-Wget | gatedprov | 175.0000 | 0.9592 | 0.0080 | 0.9589 | 0.9441 | 0.9867 | 0.3369 | 0.1754 | 0.5397 | 117077.0000 |
| Unicorn-Wget | standard_mha | 175.0000 | 0.9796 | 0.0000 | 0.9789 | 0.9721 | 0.9957 | 0.3581 | 0.1597 | 0.5085 | 116609.0000 |
| Unicorn-Wget | average | 175.0000 | 0.9583 | 0.0000 | 0.9567 | 0.9442 | 0.9826 | 0.3756 | 0.2154 | 0.6237 | 42049.0000 |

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
