# GatedProv static six-dataset extension

This extension evaluates GatedProv on the six chronological traffic-graph
datasets already prepared by `design paper9`. It is a static detection
protocol: no concept-drift simulation, replay, adaptation labels, or continual
update is used.

## Data and tensor flow

Each paper9 pickle is a `TemporalData` window with chronological edges. The
adapter keeps the fixed `train/` and `test/` directories and uses the last 20%
of training windows as validation. Global node IDs are retained for temporal
memory; endpoints are also remapped to compact local IDs for structural
message passing.

For a window with `E` aggregated edges, `N` local nodes, `F` flow features,
model dimension `D`, and `R` relation types:

| Tensor | Shape | Use |
|---|---:|---|
| `flow_features` | `[E,F]` | attribute and temporal views |
| `edge_index` | `[2,E]` | directed structural graph |
| `edge_type` | `[E]` | relation embedding/auxiliary target |
| `timestamp` | `[E]` | causal temporal ordering |
| `node_type` | `[N]` | source/destination structural role |
| `normal_count`, `attack_count` | `[E]` | original-flow loss and metrics |

The three edge tokens are:

- Attribute: a feature-token attention path plus a clipped raw-value residual
  MLP, producing `[E,D]`.
- Structure: directional relation-aware GMAE node embeddings followed by the
  edge readout `[h_s,h_d,|h_s-h_d|,h_s*h_d,e_r] -> [E,D]`.
- Causal-temporal: a pre-block event representation from DHT-TGN fast/slow
  memories, producing `[E,D]` without using future memory.

They are stacked as `[E,3,D]` and passed to the existing pre-SoftMax GatedProv
fusion. The classifier outputs one anomaly probability for each aggregated
edge.

## Structural encoder

The selected directional multi-scale GMAE addresses three limitations of a
plain two-layer GAT:

1. Incoming and outgoing interactions use separate attention projections.
2. Initial-state preservation and a node-wise multi-scale readout reduce
   over-smoothing and avoid committing every node to the deepest receptive
   field.
3. Masked node-role and masked edge-relation reconstruction provide label-free
   structural supervision.

An additional per-relation sigmoid reliability router was implemented and
tested, but it did not improve the six-dataset macro result. It remains an
experimental switch and is disabled in the recommended variant
`no_relation_router`.

## Causal-temporal encoder

DHT-TGN maintains a fast memory for burst changes and a slow memory for stable
behavior. A learned hazard rate decays stale memory according to elapsed time.
The pre-event relation predictor supplies a surprise value: surprising events
update fast memory more strongly, while predictable events receive a larger
slow-memory update. Event representations are computed before the current
block changes memory.

Training uses one-step truncated temporal credit assignment. Thus block `k`
detection can train the block `k-1` memory updater without retaining a
full-capacity autograd copy for every block in the window.

## Dynamic consistency and explainable fusion

The optional `dynamic_joint` variant adds a confidence-aware consistency
controller.  For every edge and view it estimates prediction confidence,
agreement with the current cross-view consensus, and a learned quality score.
Only confident, agreeing samples receive appreciable consistency weight; this
avoids forcing complementary views to collapse to an identical embedding.
Quality-estimator inputs are detached so its auxiliary supervision cannot
silently rewrite otherwise effective encoders.

The resulting reliability is injected before attention SoftMax and into the
learned view readout.  The intervention strength is learned from a near-zero
initial value, so the module has an identity-like fallback.  The model returns
per-edge reliability, attention contribution, final view contribution, view
disagreement, and all original I/M/O gates.  Contributions are normalized over
the active views and sum to one.

The safe protocol trains both `no_relation_router` and `dynamic_joint`, then
enables the dynamic checkpoint only when its validation AUPRC is higher.  This
selection never reads test labels.  See `experiments/select_dynamic_traffic.py`
and `DYNAMIC_CONSISTENCY_FUSION_RESULTS.md`.

## Loss

The detection target for an aggregated edge is

`attack_count / (normal_count + attack_count)`.

Detection BCE/focal loss is weighted by the number of original flows. The full
training objective also contains masked node-role reconstruction, masked
relation reconstruction, pre-event relation prediction, masked attribute
reconstruction, per-view detection heads, and a pairwise ranking term.

Validation threshold selection and all reported Precision, Recall, F1, MCC,
FAR, AUPRC, AUROC, ECE, Brier, and NLL values are weighted by the original
`normal_count` and `attack_count`. Edge-level metrics are saved separately for
diagnostics.

## Commands

Run the recommended single-seed static suite:

```powershell
python experiments/run_traffic_six.py --dataset all --device cuda
```

Run controlled alternatives with `--variant`, including `legacy_like`,
`standard_mha`, `single_memory_tgn`, `no_multiscale_router`, and
`no_relation_router`.

The completed development report is in
`outputs/traffic_static/TRAFFIC_SIX_STATIC_RESULTS.md`.
