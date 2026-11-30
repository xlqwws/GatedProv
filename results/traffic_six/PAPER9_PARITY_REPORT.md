# GatedProv Paper9-Category Six-Dataset Report (Seed 13)

## Protocol

- Fixed paper9 train/test graph directories; chronological train-tail validation.
- Test set is evaluated once with a validation-selected checkpoint and threshold.
- One requested seed (13); these results do not estimate variance or significance.
- Component ladder uses paper9's intentionally unequal epoch budgets (1/2/5/full).

## Binary detection

| dataset | precision | recall | f1 | auprc | mcc | far | ece |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cicids2017 | 0.9467 | 0.9728 | 0.9596 | 0.9933 | 0.9479 | 0.0157 | 0.0166 |
| cic_unsw_nb15 | 0.9645 | 0.9996 | 0.9817 | 0.9909 | 0.9773 | 0.0092 | 0.0103 |
| bccc_darknet | 0.9914 | 0.9855 | 0.9884 | 0.9982 | 0.9563 | 0.0240 | 0.0300 |
| cic_encrypted | 0.9853 | 0.9997 | 0.9924 | 0.9995 | 0.9781 | 0.0281 | 0.0094 |
| hikari | 0.9944 | 0.9974 | 0.9959 | 0.9980 | 0.9956 | 0.0003 | 0.0040 |
| mendeley_encrypted | 0.9864 | 0.9977 | 0.9920 | 0.9908 | 0.9841 | 0.0137 | 0.0384 |

Macro mean F1 = **0.9850**; macro mean AUPRC = **0.9951**.

## Multiclass auxiliary task

| dataset | num_classes | accuracy | macro_f1 | weighted_f1 |
| --- | --- | --- | --- | --- |
| cicids2017 | 15 | 0.9739 | 0.8094 | 0.9712 |
| cic_unsw_nb15 | 10 | 0.9166 | 0.3154 | 0.9107 |
| bccc_darknet | 5 | 0.7987 | 0.6975 | 0.7917 |
| cic_encrypted | 6 | 0.9665 | 0.9629 | 0.9661 |
| hikari | 4 | 0.9993 | 0.9945 | 0.9993 |
| mendeley_encrypted | 2 | 0.9918 | 0.9918 | 0.9918 |

## Worst semantic-evasion condition per dataset

| dataset | attack | budget | f1 | auprc | f1_retention | auprc_retention |
| --- | --- | --- | --- | --- | --- | --- |
| cicids2017 | feature_mimicry | 0.2000 | 0.8588 | 0.8943 | 0.8950 | 0.9003 |
| cic_unsw_nb15 | feature_mimicry | 0.2000 | 0.8726 | 0.9315 | 0.8889 | 0.9400 |
| bccc_darknet | feature_mimicry | 0.0500 | 0.9884 | 0.9982 | 1.0000 | 1.0000 |
| cic_encrypted | adaptive_multimodal | 0.2000 | 0.7990 | 0.9865 | 0.8051 | 0.9869 |
| hikari | feature_mimicry | 0.2000 | 0.9052 | 0.8634 | 0.9089 | 0.8652 |
| mendeley_encrypted | topology_churn | 0.2000 | 0.8517 | 0.9918 | 0.8586 | 1.0010 |

## Efficiency

| dataset | total_parameters | training_seconds | gpu_peak_mb | events_per_second | flows_per_second |
| --- | --- | --- | --- | --- | --- |
| cicids2017 | 2034959 | 132.9333 | 356.6372 | 150656.2765 | 157640.6310 |
| cic_unsw_nb15 | 2017149 | 38.7908 | 212.2456 | 125687.5534 | 375253.0611 |
| bccc_darknet | 2099911 | 47.0149 | 51.7402 | 13760.6039 | 13821.6458 |
| cic_encrypted | 1940580 | 10.2233 | 141.7539 | 121329.2785 | 545932.5788 |
| hikari | 2098232 | 37.9337 | 403.7505 | 133835.8335 | 208239.2514 |
| mendeley_encrypted | 1939078 | 17.1688 | 131.9482 | 109427.8333 | 580012.1576 |

## Existing paper9 SOTA-adapter comparison

| dataset | best_existing_method | best_existing_f1 | gatedprov_f1 | absolute_gap | gatedprov_rank |
| --- | --- | --- | --- | --- | --- |
| cicids2017 | Scio | 0.9476 | 0.9596 | 0.0120 | 1 |
| cic_unsw_nb15 | Scio | 0.9729 | 0.9817 | 0.0088 | 1 |
| bccc_darknet | Flash-IDS | 0.9957 | 0.9884 | -0.0073 | 2 |
| cic_encrypted | PEAN | 0.9994 | 0.9924 | -0.0070 | 3 |
| hikari | Scio | 0.9987 | 0.9959 | -0.0028 | 2 |
| mendeley_encrypted | Scio | 0.9928 | 0.9920 | -0.0008 | 2 |

GatedProv has the best F1 on **2/6** datasets against all existing paper9 rows (including Scio), while its six-dataset macro F1 is 0.9850.

## Interpretation limits

- The external methods are paper9's already-executed project-local adapters/proxies, not official native benchmark numbers.
- The single-seed study is suitable for engineering verification, not statistical significance claims.
- The component ladder measures paper9-style cumulative evidence under unequal compute; use a separate equal-budget ablation for strict causal attribution.
- Robustness is evaluated against specified semantic perturbations, not a certified adaptive adversary.
