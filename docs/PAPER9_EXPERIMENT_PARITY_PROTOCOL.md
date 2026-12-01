# Design paper9 experiment parity protocol for GatedProv

## Scope

This protocol reruns the six traffic datasets with GatedProv while matching
design paper9's data directories, chronological train/validation/test split,
experiment categories, metrics and attack budgets.  It does not claim that
SCIO's modalities are architecturally identical to GatedProv's views.

All runs use seed 13, one GPU, no global shuffle, validation-only checkpoint
and threshold selection, and the graph root
`D:/dataset/graphs_hv_behavior_multiclass`.

## Component mapping

| paper9 experiment | GatedProv counterpart | Meaning |
|---|---|---|
| `topo` | `paper9_topo` | structural DRR-GMAE only |
| `tempo` | `paper9_tempo` | causal-temporal encoder only |
| `axiom` | `paper9_axiom` | attribute-semantic encoder only |
| `consistency_fusion` | `paper9_consistency_fusion` | structure + causal + consistency-gated fusion |
| `topo_tempo` | `paper9_topo_tempo` | structure + causal, average fusion, legacy encoders |
| `topo_tempo_axiom` | `paper9_topo_tempo_axiom` | all three views, average fusion |
| `topo_tempo_axiom_consistency` | `paper9_topo_tempo_axiom_consistency` | all views + consistency + standard attention |
| `full_scio` | `paper9_full` | improved GatedProv with dynamic pre-softmax gating and raw expert |

The short component runs follow paper9's epoch ladder: 1/1/1 epochs for
single views, 2 epochs for the two-view cumulative model, 5 epochs for the
three-view cumulative and consistency stages.  The full model uses the
dataset-specific GatedProv schedule and early stopping.

## Experiment groups per dataset

1. Main binary detection and calibration: Precision, Recall, F1, MCC, FAR,
   AUPRC, AUROC, ECE, Brier and NLL.
2. Multiclass auxiliary evaluation where `class_counts` are available.
3. Eight-stage component/cumulative ablation above.
4. Fusion baselines: pre-softmax gate, standard MHA, average and legacy-like.
5. Semantic evasion: feature mimicry, topology churn, timing spread,
   edge-type camouflage and adaptive multimodal attack at budgets 5%, 10%
   and 20%, severity 0.65.
6. Efficiency: parameters, training time, peak GPU memory, event/flow
   throughput and per-window latency.
7. Explanation and tracing: view attention/reliability/contribution, gate
   statistics, top anomalous edges, counterfactual view removal and
   chronological attack-window trace.
8. SOTA comparison using the same paper9 baseline table, with protocol
   differences retained in the validity audit.

## Dataset execution order

1. CICIDS2017
2. CIC-UNSW-NB15
3. BCCC-Darknet
4. CIC-Encrypted
5. HIKARI
6. Mendeley-Encrypted

