# GatedProv optimization audit (2026-10-05)

This document records the single-seed, four-phase optimization requested for
E3/E5 and the independent graph-level checks on StreamSpot and Unicorn-Wget.
Outer evaluation labels were not used for adapter selection. These runs are
engineering evidence, not a substitute for the multi-seed confirmatory study
required for a conference claim.

## 1. E3 view-wise prototype adapter

Control: frozen GatedProv initialized from the same Phase-0 checkpoint.
Adapter weights were selected on adaptation-train labels and accepted only by
the disjoint adaptation guard plus the Phase-0 anchor constraint.

| Phase | Frozen F1 | Adapter F1 | Delta F1 | Frozen AUPRC | Adapter AUPRC | Delta AUPRC |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.750000 | 0.750000 | 0.000000 | 0.655150 | 0.655150 | 0.000000 |
| 2 | 0.800000 | 0.800000 | 0.000000 | 0.844104 | 0.844104 | 0.000000 |
| 3 | 0.800000 | 0.800000 | 0.000000 | 0.739986 | 0.742084 | +0.002098 |
| 4 | 0.705882 | 0.750000 | +0.044118 | 0.633849 | 0.646468 | +0.012619 |

Aggregate F1 improves from 0.763971 to 0.775000, aggregate AUPRC from
0.718272 to 0.721951, and worst-phase F1 from 0.705882 to 0.750000. No phase
degrades. Phase 1's harmful candidate is rejected by the guard.

Artifacts:

- `e3_frozen_gated_metrics/phase_metrics.csv`
- `e3_viewwise_proto_adapter_v2/phase_metrics.csv`
- `e3_viewwise_proto_adapter_v2/continual_summary.csv`

## 2. E5 continual adapter

Protocol: four chronological phases, seed 13, 20% adaptation-label budget,
view-wise non-negative prototype weights, hybrid guard, no evaluation-label
selection.

| Phase | Frozen F1 | Adapter F1 | Delta F1 | Frozen AUPRC | Adapter AUPRC | Delta AUPRC |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.250000 | 0.250000 | 0.000000 | 0.279810 | 0.279810 | 0.000000 |
| 2 | 0.285714 | 0.571429 | +0.285714 | 0.340092 | 0.507826 | +0.167734 |
| 3 | 0.000000 | 0.000000 | 0.000000 | 0.173244 | 0.180671 | +0.007426 |
| 4 | 0.250000 | 0.285714 | +0.035714 | 0.344336 | 0.463004 | +0.118667 |

Aggregate F1 improves from 0.196429 to 0.276786 and aggregate AUPRC from
0.284371 to 0.357828. The Phase-2 adapter update is accepted; its residual
continues to improve later phases. No phase degrades.

Artifacts:

- `e5_seconds_frozen_gated_label20/phase_metrics.csv`
- `e5_viewwise_adapter_label20/phase_metrics.csv`
- `e5_viewwise_adapter_label20/continual_summary.csv`

## 3. Independent graph-level datasets

StreamSpot and Unicorn-Wget remain outside the node-level lifelong table. They
use nested graph-level cross-validation, train-fold standardization,
inner-validation checkpoint/threshold selection, and fold-local Platt
calibration. Identifier and content-hash fields are blocked.

### StreamSpot

Frozen protocol result:

| Fusion | F1 | FAR | mean-fold AUPRC | calibrated pooled AUPRC |
|---|---:|---:|---:|---:|
| GatedProv | 0.947368 | 0.000 | 1.000000 | 1.000000 |
| Standard MHA | 0.947368 | 0.000 | 1.000000 | 1.000000 |
| Average | 0.947368 | 0.000 | 1.000000 | 0.999804 |

StreamSpot is an AUPRC ceiling case. GatedProv is non-inferior and exceeds
Average in pooled AUPRC, but it does not strictly exceed MHA. A strict
"AUPRC winner" claim is unsupported.

Artifact: `graph_level_external_v3/streamspot/summary.csv`.

### Unicorn-Wget

With a validation-only class-gap midpoint threshold:

| Fusion | F1 | FAR | mean-fold AUPRC | calibrated pooled AUPRC |
|---|---:|---:|---:|---:|
| GatedProv | 0.989899 | 0.000 | 0.995385 | 0.998519 |
| Standard MHA | 0.980000 | 0.008 | 1.000000 | 1.000000 |
| Average | 1.000000 | 0.000 | 1.000000 | 0.993514 |

GatedProv beats MHA on F1/FAR but not AUPRC, and it does not beat Average on
F1. The dataset is small (175 graphs) and near saturation, so it supports
external generalization but not an across-baseline superiority claim.

Artifact: `graph_level_external_gap_threshold/unicorn_wget/summary.csv`.

## 4. Gate necessity and final architecture decision

The original `no_input_gate` and `no_memory_gate` implementations fixed the
corresponding gate to one, leaving the candidate/raw-score branch intact. The
corrected branch-removal ablations set `I=0` and `M=0`; `output_gate_one`
continues to set `O=1`, exactly as named. Disabled gate networks are no longer
instantiated, so their parameters are genuinely removed.

Retrained fusion-head results under asynchronous view-alignment corruption:

| Variant | Clean F1 | Clean AUPRC | Severity-0.5 F1 | Severity-0.5 AUPRC |
|---|---:|---:|---:|---:|
| Full I/M/O | 0.763971 | 0.720838 | 0.696703 | 0.667853 |
| No memory branch | 0.741667 | 0.706337 | 0.682738 | 0.621724 |
| Output gate fixed to 1 | 0.775000 | 0.720311 | 0.717316 | 0.672723 |

The memory branch is supported: removing it hurts clean and corrupted AUPRC.
The learnable output gate is not supported: fixing it to one is equal or
better. A second run with corruption-validation checkpoint selection and an
explicit output-gate reliability loss reached the same conclusion.

Recommended final architecture: retain the learnable input and memory paths,
fix `O=1`, and remove the unused output-gate network. Do not claim necessity
for all three gates. The triple-gate equation remains implemented for
reproduction, while the evidence-selected model is the simpler I/M variant.

Artifacts:

- `e3_gate_branch_ablation/severity_summary.csv`
- `e3_gate_reliability_v2/severity_summary.csv`

## 5. Verification and claim boundary

- Full unit suite: 117/117 passed.
- Environment was not installed, upgraded, or switched.
- GPU runs used the existing `pytorchgpu11.7` environment.
- All reported optimization runs use seed 13 and at most four continual
  phases, as requested.
- These results materially strengthen the prototype/continual claims, but do
  not by themselves guarantee WWW 2027 acceptance. Confirmatory multi-seed
  evaluation and confidence intervals remain required before a final paper
  submission.

## 6. E5 imbalance and calibration follow-up (2026-10-06)

All runs below use seed 13, the same four chronological phases, and a 20%
adaptation-label budget. Hyperparameters are fitted without continual
evaluation labels. Increasing the automatic positive-class-weight cap from
100 to 500 was transferred from the pre-existing E3 adaptive configuration.
Calibration parameters are fitted only on the Phase-0 validation split.

| Configuration | Mean F1 | Mean AUPRC | Mean MCC | Mean FAR | Mean ECE | Mean NLL |
|---|---:|---:|---:|---:|---:|---:|
| cap=100, uncalibrated | 0.276786 | 0.357828 | 0.324217 | 0.000210 | 0.043685 | 0.089351 |
| cap=500, uncalibrated | 0.325397 | 0.399884 | 0.354117 | 0.000374 | 0.421448 | 0.558309 |
| cap=500, ordered Platt | 0.307576 | 0.388318 | 0.334851 | 0.001545 | 0.004164 | 0.014682 |
| cap=500, ordered Platt + raw guard | **0.325397** | **0.399884** | **0.354117** | **0.000374** | **0.002097** | **0.012843** |
| + full-phase unlabeled self-supervision | 0.325397 | 0.399884 | 0.354117 | 0.000374 | 0.002097 | 0.012843 |
| + guarded adaptation-threshold update | 0.325397 | 0.399884 | 0.354117 | 0.000374 | 0.002097 | 0.012843 |
| top-3 prototype similarity | 0.296465 | 0.338296 | 0.295490 | 0.001599 | 0.003143 | 0.013539 |
| E3 fusion-only transfer | 0.178030 | 0.280610 | 0.176592 | 0.001970 | 0.001344 | 0.009871 |
| E3 fusion + classifier transfer | **0.389141** | **0.404901** | **0.411467** | 0.003893 | 0.003860 | **0.010651** |
| E3 fusion + classifier, validation FAR=0.001 | 0.000000 | 0.404901 | 0.000000 | **0.000000** | 0.003860 | 0.010651 |
| E3 classifier-only transfer | 0.325435 | 0.351509 | 0.374604 | 0.006663 | 0.001897 | 0.009083 |
| E3 fusion + classifier transfer, strength=0.5 | 0.372960 | 0.367601 | 0.406393 | 0.004148 | 0.001872 | 0.013661 |

The raw cap=500 model improves detection but is severely miscalibrated. The
selected configuration applies the prototype residual before a
validation-only monotonic Platt transform, while adapter/model guard
continuous utilities are computed from the inverse-calibrated raw score.
This prevents probability calibration from changing representation-update
acceptance. It exactly preserves the cap=500 detection metrics while reducing
ECE from 0.421448 to 0.002097 and NLL from 0.558309 to 0.012843. Relative to
the original cap=100 configuration it improves F1, AUPRC, and MCC, with FAR
increasing from 0.000210 to 0.000374. This is a development result and
requires confirmatory seeds.

Two additional hypotheses were rejected rather than promoted: a hard-negative
ranking loss improved the first two phases but reduced four-phase AUPRC, and a
learned view readout improved Phase 1 but degraded later phases. Fixing the
score output gate to one also failed to transfer from E3 to E5, supporting a
condition-dependent rather than universal output-gate claim. Centroid
prototype similarity also reduced four-phase F1 and AUPRC. Using every
currently observable but unlabeled phase node for auxiliary adaptation left
all post-update detection and calibration metrics unchanged while increasing
total adaptation time from 25.73 s to 47.81 s (+85.8%); the implementation is
therefore retained as an optional transductive protocol but disabled in the
selected configuration. Joint threshold/prototype adaptation likewise left
all metrics unchanged because every fitted threshold was rejected by the
held-out adaptation guard; it increased total adaptation time from 25.73 s
to 38.86 s (+51.0%). The guarded sequential implementation remains optional,
but online threshold recalibration is disabled in the selected configuration.
Top-3 mean prototype similarity raised worst-phase F1 from 0.00 to 0.20, but
reduced mean F1 and AUPRC and increased FAR by more than four times. It is
retained as a tested optional aggregation rule; nearest-prototype similarity
remains the selected E5 default.

Cross-dataset initialization was evaluated without loading E3 vocabulary,
node/event embeddings, temporal state, prototype memory, thresholds, optimizer
state, or E5 evaluation labels. Fusion-only transfer degraded ranking and
detection. Joint fusion/classifier transfer improved mean F1 from 0.325397 to
0.389141, mean AUPRC from 0.399884 to 0.404901, worst-phase F1 from 0.00 to
0.266667, and NLL from 0.012843 to 0.010651, but increased FAR from 0.000374
to 0.003893. It is therefore a high-recall Pareto variant rather than the
low-FAR default. A Phase-0-validation target-FAR threshold of 0.001 preserved
the ranking metrics but produced zero recall in all continual phases, showing
that this fixed source-domain operating constraint did not survive drift.
The frozen E3 source and continual E3 source produced identical E5 metrics,
because safe continual adaptation had not changed the transferable model
parameters. Classifier-only transfer improved worst-phase recall but reduced
AUPRC and raised FAR, confirming that the benefit depends on jointly
initialized fusion and decision heads. A 0.5 source/target parameter
interpolation increased worst-phase F1 from 0.266667 to 0.333333, but reduced
mean AUPRC to 0.367601 and slightly increased FAR. Strength 1.0 remains the
better overall high-recall transfer variant; further strength sweeps were not
performed to avoid tuning on the single evaluation seed.

Artifacts:

- `e5_posweight500_short4/phase_metrics.csv`
- `e5_posweight500_platt_ordered_short4/phase_metrics.csv`
- `e5_posweight500_platt_rawguard_short4/phase_metrics.csv`
- `e5_pairwise_rank_short2/phase_metrics.csv`
- `e5_learned_readout_short4/phase_metrics.csv`
- `e5_im_gate_short4/phase_metrics.csv`
- `e5_centroid_proto_platt_rawguard_short4/phase_metrics.csv`
- `e5_full_unlabeled_adapt_short4/phase_metrics.csv`
- `e5_joint_threshold_proto_short4/phase_metrics.csv`
- `e5_topk3_proto_short4/phase_metrics.csv`
- `e5_e3_fusion_transfer_short4/phase_metrics.csv`
- `e5_e3_head_transfer_short4/phase_metrics.csv`
- `e5_e3_head_transfer_far001_short4/phase_metrics.csv`
- `e5_e3_frozen_head_transfer_short4/phase_metrics.csv`
- `e5_e3_classifier_transfer_short4/phase_metrics.csv`
- `e5_e3_head_transfer_alpha05_short4/phase_metrics.csv`

## 7. Matched cross-dataset transfer baseline (2026-10-06)

GatedProv and standard MHA were each initialized from their own E3 checkpoint
using the exact common parameter subset (`fusion` and the main classifier).
Dataset-specific encoders, auxiliary view heads, optimizer state, thresholds,
temporal memory, and prototype memory were not transferred. Both methods then
received identical E5 Phase-0 training, one seed, four chronological phases,
and a 20% adaptation-label budget.

| Method | Mean F1 | Mean AUPRC | Mean MCC | Mean FAR | Worst F1 | events/s | Peak MB | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GatedProv I/M (`O=1`) | **0.411364** | **0.406536** | **0.428978** | **0.003411** | **0.266667** | **6804.47** | 824.04 | 3,441,717 |
| GatedProv I/M/O | 0.389141 | 0.405554 | 0.411467 | 0.003893 | **0.266667** | 6288.63 | 820.97 | 3,441,832 |
| Standard MHA | 0.298923 | 0.270640 | 0.320994 | 0.005893 | 0.146341 | 6160.14 | **811.86** | **3,441,364** |

The evidence-selected I/M GatedProv improves mean F1 by 37.6%, AUPRC by
50.2%, MCC by 33.6%, and worst-phase F1 by 82.2% relative to the matched MHA
run, while reducing FAR by 42.1%. AUPRC is higher in every one of the four
phases. Fixing `O=1` also improves F1, AUPRC, MCC, FAR, and throughput over
the full I/M/O model, confirming the independent E3 gate ablation. The I/M
model adds 353 parameters (0.010%) over MHA and about 12.2 MB peak allocated
GPU memory.
This is direct development evidence for the gated fusion under asynchronous
cross-dataset drift, but it remains a single-seed result and is not presented
as a statistical significance claim.

Artifacts:

- `e5_e3_gated_common_transfer_short4/phase_metrics.csv`
- `e5_e3_im_gated_common_transfer_short4/phase_metrics.csv`
- `e5_e3_mha_common_transfer_short4/phase_metrics.csv`
- `e5_matched_transfer_comparison.csv`

### Phase-0 event auxiliary diagnostic

A shared event-anomaly auxiliary head was trained only on Phase-0 train
events and disabled for all continual phases. It used the same weight and
architecture for GatedProv and MHA. For I/M GatedProv, mean F1 changed from
0.411364 to 0.403030 and mean AUPRC from 0.406536 to 0.400233. For MHA,
mean F1 changed from 0.298923 to 0.274267 while AUPRC increased from 0.270640
to 0.314793. Because it did not improve the proposed model, the implementation
is retained as an optional diagnostic and disabled in the selected config.

Artifacts:

- `e5_eventaux_im_gated_transfer_short4/phase_metrics.csv`
- `e5_eventaux_mha_transfer_short4/phase_metrics.csv`

### Continuous safe-adaptation guard diagnostic

Replacing the strict guard-F1 improvement with F1 non-degradation plus a
balanced-log-loss improvement accepted the Phase 1--3 model updates. Despite
improving the small adaptation guard loss, all four outer-phase F1 values fell
to zero and mean AUPRC fell from 0.406536 to 0.115121. This demonstrates that
the tiny guard's continuous utility is not a safe proxy for the drifting
evaluation suffix. The diagnostic was rejected, the strict guard restored,
and the pending matched-MHA run was stopped to avoid unnecessary GPU use.

Artifact: `e5_continuous_guard_im_gated_short4/phase_metrics.csv`.

## 8. Protocol validity correction and grouped graph evaluation (2026-11-17)

All E3, E5, StreamSpot, and Unicorn-Wget results above are now classified as
**DEV-EXPOSED**.  The same outer data were inspected across many development
variants, so none of these runs is a locked confirmatory evaluation.  They may
be used for model development and ablation diagnosis, but not as an unbiased
estimate of final generalization.

Additional audit findings change the interpretation of earlier results:

- The complete 36-phase E3 stream favors MHA in F1 (0.6543 versus 0.6131 for
  GatedProv) and worst-phase F1 (0.2500 versus 0.1765).  The later four-phase
  adapter result is therefore a development subset result, not evidence of
  full-stream superiority.
- E5 was built from ground-truth-centered case-control windows rather than a
  natural continuous audit stream.  Its absolute FAR, calibration, and delay
  values must not be interpreted as deployment estimates.
- The previous Unicorn-Wget feature table contained a deterministic missing-
  modality shortcut: raw logs existed for 50/50 attack graphs and for 0/125
  benign graphs.  All `raw_*`/`log_raw_*` features, object-count shortcuts,
  and hashed object-ID event-rate columns are now excluded.  Results produced
  before this filtering are invalid for method comparison.
- Whole-phase structural inference can consume edges after attack onset.
  Detection delay is therefore reported as unavailable (`NaN`) rather than a
  retrospective phase-end delay; the remaining miss rate is a positive-node
  miss rate, not an attack-campaign miss rate.
- The Phase-0 anchor set is used only for post-update forgetting reporting and
  no longer participates in prototype-adapter candidate acceptance.
- `no_prototype_distillation` now removes KD, prototype rehearsal, and the
  prototype adapter.  It downgrades `prototype_distill` to naive sequential
  fine-tuning but preserves unrelated `frozen` and `experience_replay`
  strategies.

### Baseline separation

The attention controls are now explicitly separated:

- `standard_mha`: standard multi-head attention plus a conventional FFN;
- `mha_adaptive_ffn`: standard multi-head attention plus the same adaptive FFN
  as GatedProv, isolating the contribution of pre-Softmax score gating.

This avoids attributing the adaptive FFN to a nominally standard Transformer
baseline while retaining a stronger component-matched intervention.

### Replicate-group-aware graph protocol

Both outer test folds and inner validation folds now keep experimental
replicates disjoint:

- StreamSpot group: `integer(graph_id) modulo 100`;
- Unicorn-Wget group: numeric suffix of `sample_key`.

The runner uses nested `StratifiedGroupKFold`, records all held-out group IDs,
and writes the complete set of excluded columns into each manifest.  Two
preselected seeds (13 and 37), three folds, 60 maximum epochs, and identical
budgets were used for all four fusion methods.

#### Unicorn-Wget, mean +/- sample standard deviation over two seeds

| Fusion | F1 | pooled AUPRC | mean-fold AUPRC | mean-fold MCC | FAR |
|---|---:|---:|---:|---:|---:|
| GatedProv | 0.7826 +/- 0.0083 | 0.8556 +/- 0.0045 | 0.8767 +/- 0.0293 | 0.7129 +/- 0.0077 | 0.1040 +/- 0.0000 |
| Standard MHA | **0.7893 +/- 0.0261** | **0.8612 +/- 0.0189** | **0.8773 +/- 0.0601** | **0.7225 +/- 0.0362** | **0.0840 +/- 0.0170** |
| MHA + adaptive FFN | 0.7572 +/- 0.0171 | 0.8099 +/- 0.0061 | 0.8458 +/- 0.0113 | 0.6841 +/- 0.0292 | 0.0800 +/- 0.0453 |
| Average | 0.7578 +/- 0.0251 | 0.8122 +/- 0.0629 | 0.8570 +/- 0.0212 | 0.6841 +/- 0.0268 | 0.0920 +/- 0.0170 |

Seed 13 alone gave GatedProv a small lead, but seed 37 reversed the ordering.
The two-seed result therefore does not support a stable superiority claim over
standard MHA.  It does support an advantage over the component-matched
MHA+adaptive-FFN intervention and average fusion under this development
protocol.

#### StreamSpot, mean +/- sample standard deviation over two seeds

| Fusion | F1 | pooled AUPRC | mean-fold MCC | ECE |
|---|---:|---:|---:|---:|
| GatedProv | **1.0000 +/- 0.0000** | **1.0000 +/- 0.0000** | **1.0000 +/- 0.0000** | **0.0199 +/- 0.0063** |
| Standard MHA | 0.9975 +/- 0.0035 | 0.9980 +/- 0.0028 | 0.9970 +/- 0.0042 | 0.0438 +/- 0.0351 |
| MHA + adaptive FFN | 0.9975 +/- 0.0036 | 0.9999 +/- 0.0001 | 0.9970 +/- 0.0043 | 0.0420 +/- 0.0324 |
| Average | 0.9975 +/- 0.0036 | 0.9999 +/- 0.0001 | 0.9970 +/- 0.0043 | 0.1630 +/- 0.0057 |

StreamSpot remains essentially saturated.  These values support non-
degradation and good calibration, but the tiny gap cannot establish gate
necessity or broad external generalization.  The graph-level runner uses MLPs
over graph summary statistics; it validates the fusion module, not the full
attribute/GMAE/TGN GatedProv architecture.

Artifacts:

- `graph_level_external_group_v1/{streamspot,unicorn_wget}/`
- `graph_level_external_group_seed37/{streamspot,unicorn_wget}/`

### Current claim boundary

The strongest positive result remains the single-seed, matched E3-to-E5
transfer development comparison, where I/M GatedProv improves over the
component-matched MHA run.  It does not establish the requested absolute E3
or E5 performance levels, continual-adapter benefit, or general superiority.
The grouped graph results also do not show a stable advantage over standard
MHA on Unicorn-Wget.  A WWW-level confirmatory claim still requires an unseen
host/day/campaign split, a frozen preregistered configuration, and a one-time
locked evaluation.  No acceptance outcome can be guaranteed by optimization.

Latest verification: **151/151 unit tests passed**, including grouped-CV,
baseline-separation, no-prototype strategy, prototype-adapter guard, and
detection-delay assertions.  The existing `pytorchgpu11.7` environment was
used without installation or modification.

## 9. Single-seed E5 adaptation safeguards (2026-11-17)

Only seed 13 and the same four chronological phases were used.  Both
interventions below used the existing matched E3-to-E5 fusion/main-classifier
initialization and the same 20% prefix-label budget.  Candidate selection used
only adaptation-train and adaptation-guard labels; evaluation-suffix labels
were not inputs to either update rule.

The adaptation audit found that the held-out guard contains only one malicious
node in Phases 1--3; Phase 4 has only one malicious node in the complete
adaptation prefix and cannot form disjoint train/guard support.  Moreover, the
complete E5 conversion contains only seven unique malicious node IDs, six of
which already appear in Phase 0.  Consequently, this stream cannot provide a
strong cold-start attack-generalization test.

| Adaptation rule | Mean F1 | Mean AUPRC | Mean MCC | Mean FAR | Mean gain |
|---|---:|---:|---:|---:|---:|
| Selected strict rollback + prototype grid | **0.411364** | **0.406536** | **0.428978** | 0.003411 | **+0.011111** |
| Guarded parameter backtracking | 0.373449 | 0.405479 | 0.386902 | **0.001115** | -0.043218 |
| Residual-only prototype trust region | 0.225995 | 0.213031 | 0.280543 | 0.009597 | +0.003077 |

Guarded parameter backtracking tested scaled network deltas
`{0.125, 0.25, 0.5, 1.0}` and required guard F1/AUPRC non-degradation, FAR
non-increase, and at least 1% balanced-log-loss improvement.  Scale 0.125 was
accepted in Phases 1--3.  It reduced FAR but harmed Phase 2 sufficiently to
lower average F1 and produce negative mean adaptation gain.  The implementation
is retained behind `adaptation_backtracking_enabled`, which is disabled in the
selected configuration.

The residual-only intervention froze all model parameters and fitted only
three bounded prototype-view weights with balanced BCE, hard-negative ranking,
and an L2 trust region.  A shrink candidate was accepted only if both attack
and benign guard losses did not increase, F1/AUPRC did not decrease, and FAR
did not increase.  Despite these constraints, the one-positive guard accepted
updates that failed on the suffix.  The implementation remains available as
`adaptation_update_mode: residual_only` plus
`prototype_adapter_optimizer: trust_region`, but both options are disabled in
the selected E5 config.

Artifacts:

- `e5_backtracking_im_gated_transfer_short4/phase_metrics.csv`
- `e5_residual_trust_im_gated_transfer_short4/phase_metrics.csv`

These negative controls strengthen the conclusion that the current E5
adaptation prefix is too small for reliable high-dimensional or three-weight
online fitting.  The selected method remains the strict rollback plus the
original guarded prototype grid.  Raising the reported metric by weakening
the guard is not supported by these experiments.

## 10. Prefix-event audit and validation-initialized prototype prior (2026-11-17)

All runs in this section use the preregistered seed 13, four chronological E5
phases, a 20% adaptation prefix, and the same E3 transfer checkpoint.  No seed
search was performed.  The E5 evaluation suffix was not used for candidate
selection.

### Endpoint-derived event auxiliary: retained as optional, not selected

The trainer now supports an explicitly authorized continual event auxiliary
mask.  Its target is derived as the OR of the two optimizer-visible endpoint
node labels, and an event is eligible only when both endpoints remain in the
adaptation-train node mask.  Thus raw event labels, guard-node labels, and the
evaluation suffix are not additional supervision.  One-class event slices are
skipped, and this option is incompatible with full-phase transductive training.
Inference also skips allocation of event logits.

With event-head weight 0.05, the strict four-phase run obtained mean F1
0.403030 and mean AUPRC 0.406536.  This did not exceed the matched selected
baseline (0.411364 / 0.406536), so event supervision is disabled in the
selected E5 YAML.  The implementation remains default-off for future datasets
with denser adaptation support.

Artifact: `e5_prefix_endpoint_eventaux_im_gated_transfer_short4/`.

### Phase-0-validation prototype initialization

The selected refinement initializes the three prototype residual weights
using only Phase-0 train prototypes and Phase-0 validation labels, before
temperature and threshold calibration.  Continual phases retain the same
train/guard separation and strict rollback.  The identical refinement was
also applied to standard MHA; the baseline was not weakened.

| Fusion / configuration | Mean F1 | Worst F1 | Mean AUPRC | Mean MCC | FAR | Forgetting | F1 adaptation gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| GatedProv, previous matched | 0.411364 | 0.266667 | 0.406536 | 0.428978 | 0.003411 | -0.066667 | +0.011111 |
| GatedProv, validation prototype init | **0.420073** | **0.285714** | **0.406536** | **0.435961** | 0.003185 | **0.000000** | 0.000000 |
| Standard MHA, previous matched | 0.298923 | 0.146341 | 0.270640 | 0.320994 | 0.005893 | -0.022727 | +0.021053 |
| Standard MHA, validation prototype init | 0.321368 | 0.200000 | 0.373899 | 0.322413 | **0.001893** | 0.062500 | -0.048077 |

Under the same selected protocol, GatedProv exceeds standard MHA by 0.098705
mean F1 and 0.032637 mean AUPRC.  Both methods benefit in at least one ranking
metric from validation initialization, so this comparison does not depend on
degrading MHA.  GatedProv's ECE and NLL change from 0.003015/0.010016 to
0.004938/0.011135, so the F1/MCC improvement is accompanied by a small
calibration trade-off rather than across-the-board dominance.

Artifacts:

- `e5_phase0val_protoinit_im_gated_transfer_short4/`
- `e5_phase0val_protoinit_mha_transfer_short4/`
- `e5_phase0val_protoinit_comparison.csv`

These remain single-seed development results.  They strengthen the matched E5
fusion comparison, but do not establish the requested 93% absolute target or
a WWW acceptance claim.  A locked unseen campaign/host split and replicated
confirmatory evaluation remain necessary.

## 11. Calibration range and post-prototype threshold audit (2026-11-17)

The validation-selected GatedProv temperature in Section 10 was exactly the
configured lower bound (0.25).  This is an internal validation diagnostic, so
the search interval was expanded once to `[0.05, 20]` without changing the
number of candidates or using continual evaluation labels.  The new optimum
was 0.192501, strictly inside the interval.  The monotone calibration and
validation-selected max-F1 threshold preserved every F1, AUPRC, MCC, and FAR
value while improving mean ECE from 0.004938 to 0.003536 and mean NLL from
0.011135 to 0.009752.  Mean Brier changed slightly from 0.002061 to 0.002071.

The same interval was used for the matched standard-MHA run.  MHA selected
temperature 0.549280 and retained mean F1/AUPRC 0.321368/0.373899.  Its ECE is
lower than GatedProv (0.002276 versus 0.003536), whereas GatedProv has lower
Brier (0.002071 versus 0.002437) and NLL (0.009752 versus 0.011836).

| Fusion | Mean F1 | Mean AUPRC | Mean MCC | FAR | ECE | Brier | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| GatedProv | **0.420073** | **0.406536** | **0.435961** | 0.003185 | 0.003536 | **0.002071** | **0.009752** |
| Standard MHA | 0.321368 | 0.373899 | 0.322413 | **0.001893** | **0.002276** | 0.002437 | 0.011836 |

The online threshold fitting block was also moved after the final prototype
commit/rollback so it observes the actual post-adaptation score distribution.
With strict train/guard separation, all Phase 1--3 candidates were rejected:
candidate thresholds were 0.080095, 0.241116, and 0.147572, while the retained
threshold was 0.192227.  Consequently, the threshold experiment was exactly
identical to the temperature-only run and online threshold recalibration stays
disabled in the selected YAML.  The corrected ordering and regression test are
retained.

Artifacts:

- `e5_protoinit_temp005_im_gated_transfer_short4/`
- `e5_protoinit_temp005_mha_transfer_short4/`
- `e5_protoinit_temp005_postproto_threshold_im_gated_short4/`
- `e5_protoinit_temp005_selected_comparison.csv`

### Locked-split boundary

The converted E5 stream contains only one source shard, one attack identifier,
and about 1.75 hours of data.  Seven malicious node IDs dominate the stream,
and most continual-phase malicious nodes already occur in Phase 0.  Neither a
new host/day/campaign split nor a statistically reliable adapter guard can be
created from this already-used conversion.  The next confirmatory experiment
must therefore use an untouched later CDM shard selected independently of its
labels; further suffix-guided tuning on the present split is stopped.

## 12. One-time locked E5 shard-2 evaluation (2026-11-17)

The next numbered CDM file,
`ta1-cadets-1-e5-official-2.bin.2.gz`, had not been converted, inspected, or
used for optimization.  Before reading its labels, the protocol fixed shard 2,
seed 13, the first 166,776 canonical edges, four continual phases, the 20%
adaptation prefix, and the Section 11 configuration.  Selection was based only
on source-file order and edge count; the edge-inclusion predicate does not use
ground truth.  The converter regression test confirms that replacing the
ground-truth set changes labels but not selected edge identities.

The emitted prefix contained 238 source-order timestamp inversions and was
stably sorted before training.  The final stream has zero timestamp
inversions and SHA-256
`240b99df47bd5619b5de4c7ad32c03198898572c972bc02baea614d2553c3648`.
It contains 166,776 edges, 114,086 positive events, but only seven positive
endpoint nodes.  This is an unseen later-shard source-record prefix sorted by
timestamp after selection, not a strict timestamp prefix, independent host or
campaign test, or time-localized attack interval.  Labels propagate historical
attack-associated UUIDs across the shard; shard 1 is also scanned causally for
entity metadata without emitting training rows.  Positive-node support is
especially weak:
the Phase-0 train/validation/anchor partitions contain 5/1/1 positive nodes;
the four adaptation prefixes contain 1/1/1/4 positive nodes.  Phases 1--3
cannot form disjoint positive adaptation-train and guard subsets.

Both matched runs completed on the same RTX 3060 GPU and the same input
fingerprint.  No seed or hyperparameter was changed after observing the
locked result.

| Fusion | Mean F1 | Worst F1 | Mean AUPRC | Worst AUPRC | ECE | Brier | NLL | Mean gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GatedProv I/M variant | 0.000000 | 0.000000 | 0.481762 | 0.021411 | 0.035752 | 0.031123 | 0.907899 | 0.000000 |
| Standard MHA | 0.000000 | 0.000000 | **0.544940** | **0.074109** | **0.030110** | **0.030099** | **0.767408** | 0.000000 |

The selected GatedProv configuration enables input and memory gates but fixes
the attention output gate to one (`output_gate: false`); it must not be cited
as a complete I/M/O-gate necessity experiment.  Its phase-wise AUPRC is
1.000000, 0.833333, 0.072305, and 0.021411;
standard MHA obtains 1.000000, 0.666667, 0.438986, and 0.074109.  Both methods
make no positive predictions in any continual evaluation suffix, yielding
zero recall and F1 despite useful ranking in the first two phases.  Their
Phase-0-selected thresholds (0.895369 for GatedProv and 0.999796 for MHA) do
not transfer to the later score distributions.  The reported final forgetting
of -1.0 is not evidence of good continual detection: a Phase-4 prototype
update changes the one-positive anchor F1 from 0 to 1 while suffix F1 remains
zero.

This locked experiment refutes a broad claim that the current method already
generalizes to later E5 temporal shards or consistently outperforms matched
MHA.  It also shows that the development advantage in Sections 10--11 is not
sufficient for a WWW-level acceptance claim.  The locked rows remain frozen.
Any subsequent threshold or model revision must treat shard 2 as a disclosed
failed audit and must be confirmed only once on a different, previously
uninspected shard under a newly frozen protocol.

The current runner also preserves the base YAML rather than the effective
fusion override in `resolved_config.yaml`, and its manifest omits transfer
initializer paths and CLI flags.  The method column, gate diagnostics, and
parameter counts confirm that the MHA override executed, but the artifacts do
not independently prove matched initialization.  This provenance defect must
be fixed before another confirmatory run.

Artifacts:

- `data/raw/e5_cdm20_shard2_locked_166776.jsonl.manifest.json`
- `data/raw/e5_cdm20_shard2_locked_166776_sort_report.json`
- `outputs/www2027_locked/e5_shard2_gatedprov_seed13_short4/`
- `outputs/www2027_locked/e5_shard2_mha_seed13_short4/`
- `outputs/www2027_locked/e5_shard2_locked_comparison.csv`

## 13. Reproducibility repair and threshold-margin negative control (2026-11-17)

The runner now persists the effective single-fusion override in
`resolved_config.yaml` and records the full CLI, phase limit, label budget,
transfer mode, and initializer checkpoint SHA-256 in `manifest.json`.  This
fixes the provenance defect disclosed in Section 12 for future runs; it does
not retroactively add missing information to the frozen shard-2 artifacts.
The locked converter now attaches labels only after edge inclusion, records
dual-predicate budget truncation and source-record bounds, rejects duplicate
shard numbers, writes a deterministic output SHA-256, and has five focused
converter tests.  The original shard-2 data are unchanged; a separate audit
supplement records their raw and sorted hashes and limitations.

A default-off threshold-margin option was evaluated on the already-used
shard-1 development stream.  It first selects the original Phase-0 validation
classification cut, then places the threshold at the logit midpoint between
the adjacent included/excluded score levels.  This preserves every Phase-0
validation prediction, does not use continual suffix labels, and is not used
for online adaptation.

| Phase-0 boundary | Mean F1 | Worst F1 | Mean AUPRC | Mean MCC | FAR | ECE | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Observed score (selected) | **0.420073** | **0.285714** | **0.406536** | **0.435961** | **0.003185** | 0.003536 | **0.009752** |
| Logit midpoint | 0.340025 | 0.181818 | 0.359136 | 0.396395 | 0.007651 | **0.002595** | 0.011763 |

The midpoint lowers the threshold from 0.192227 to 0.133416.  Recall rises in
some phases, but false alarms and low-precision alerts reduce mean and
worst-phase F1; continual guard decisions also change downstream score
rankings.  It is therefore not promoted, remains default `none`, and is not
evaluated on another locked shard.  This negative result rules out merely
moving the static Phase-0 boundary as a sufficient solution to cross-shard
score drift.

Artifacts:

- `outputs/www2027_development/e5_shard1_logitmid_gated_seed13_short4/`
- `outputs/www2027_development/e5_shard1_threshold_margin_comparison.csv`
- `outputs/www2027_locked/e5_shard2_locked_evidence_supplement.json`
