# GatedProv

GatedProv is a PyTorch/PyTorch Geometric implementation of multi-view
provenance intrusion detection. It keeps attribute semantics, type-only graph
structure, and causal-temporal memory in separate encoders, then fuses their
tokens with input/memory/output score gates and an adaptive feed-forward block.
The model returns its fused representation, attention matrix, all gate tensors,
and per-view contribution scores.

## What the main fusion evidence tests

The main paper-facing fusion comparison is a mechanism study rather than a
generic attention leaderboard. Its default controls are average fusion,
post-softmax scalar gating, and static STGAN-style fusion. Standard MHA is not
part of the default main table or default ablation list.

Three complementary questions are kept separate:

1. **Effectiveness:** common-objective fusion controls and removal of each
   provenance view.
2. **Dynamic behavior:** phase-wise attention/gate statistics and controlled
   single-view corruption.
3. **Interpretability:** returned I/M/O gates, attention, per-view contribution,
   and feature-token weights.

The complete historical baseline CSVs, including the MHA control, remain under
`results/` for auditability. See
[`docs/COMPLETE_BASELINE_AUDIT.md`](docs/COMPLETE_BASELINE_AUDIT.md).

## Current evidence, without overclaiming

- In the common-objective table, GatedProv has the highest AUPRC (0.8017) among
  the main fusion controls. Its F1 (0.6348) is above average and static
  STGAN-style fusion, but below post-softmax scalar gating (0.7181).
- Removing attribute, structure, or causal-temporal views reduces average F1 by
  0.2920, 0.1041, and 0.1175, respectively, in the cached intervention study.
- Phase 4 shifts attention toward the causal view (0.4039 versus 0.2727 in
  phase 1), while the mean I/M/O gates also change. This demonstrates
  input/phase-conditioned behavior; it does not by itself prove robustness.
- Memory-gate and output-gate removal leave average F1 unchanged in the current
  one-seed intervention. Their independent necessity is therefore not claimed.
- The frozen independent CICIDS2017 clean test reports F1 0.992683 and AUPRC
  1.0. This checkpoint fails the separately recorded strong-mimic condition;
  the clean result must not be described as adversarial robustness.

Detailed tables and claim boundaries are in
[`docs/FUSION_MECHANISM_EVIDENCE.md`](docs/FUSION_MECHANISM_EVIDENCE.md).

## Repository layout

```text
data/        event parsing, chronological phases, dataset adapters
models/      three encoders, dynamic gates, fusion, end-to-end models
continual/   prototype memory, trainer, metrics
experiments/ static, continual, ablation, efficiency, external evaluations
configs/     reproducible YAML configurations
tests/       unit and smoke tests
results/     selected lightweight result artifacts and audit records
```

## Environment

The validated environment is described in `environment.yml`. To avoid changing
an existing environment, create a separate one:

```bash
conda env create -f environment.yml
conda activate gatedprov
```

For an existing compatible PyTorch installation:

```bash
python -m pip install -r requirements.txt
```

## Smoke tests

```bash
python -m unittest discover -s tests -p "test_*.py"
python -m experiments.run_static --smoke
python -m experiments.run_ablation --smoke
```

Default fusion runs and ablations follow the method-focused lists in
`configs/gatedprov.yaml`. A historical control can still be requested
explicitly through the relevant CLI/API, but it is not selected by default.

## Result entry points

- `results/continual/fusion_baselines_main.csv`
- `results/continual/mechanism_ablation_main.csv`
- `results/continual/phasewise_fusion_dynamics.csv`
- `results/continual/gate_drift_mechanism_main.csv`
- `results/cicids2017_grouped/official_metrics.csv`
- `results/cicids2017_grouped/frozen_audit.json`

The included studies use different task units and protocols. Node-level
lifelong results, graph-level StreamSpot/Unicorn-Wget results, and flow/session
traffic results must be reported in separate tables.

## Research status

This repository is a research artifact. It contains positive, mixed, and
negative results. It does not guarantee acceptance at any venue, and the
single-seed continual tables require replicated confirmatory evaluation before
statistical claims are made.
