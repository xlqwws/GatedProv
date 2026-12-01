# GatedProv SCIO-aligned seed-13 interim results

## Main result

| Dataset | F1 | Historical best | Delta | AUPRC | MCC | FAR |
|---|---:|---:|---:|---:|---:|---:|
| cicids2017 | 0.973560 | 0.947597 | +0.025963 | 0.997027 | 0.966208 | 0.015100 |
| cic_unsw_nb15 | 0.987433 | 0.972908 | +0.014525 | 0.993392 | 0.984362 | 0.006335 |
| bccc_darknet | 0.997864 | 0.995723 | +0.002141 | 0.999721 | 0.991845 | 0.009615 |
| cic_encrypted | 0.950127 | 0.999418 | -0.049291 | 0.994490 | 0.852074 | 0.197749 |
| hikari | 0.999813 | 0.998876 | +0.000937 | 1.000000 | 0.999801 | 0.000023 |
| mendeley_encrypted | 0.992919 | 0.992805 | +0.000114 | 0.997951 | 0.985886 | 0.014166 |

F1 wins: **5/6**. CIC-Encrypted is a measured loss, not a win.

## Equal-budget leave-one-out macro result

All variants use seed 13, at most 8 joint epochs and 5 raw-expert pretraining epochs.

| Variant | Macro F1 | Delta F1 | Macro AUPRC | Delta AUPRC |
|---|---:|---:|---:|---:|
| paper9_w_o_attribute | 0.890338 | -0.091163 | 0.907592 | -0.086978 |
| paper9_no_multiscale_router | 0.981380 | -0.000121 | 0.994774 | +0.000204 |
| no_gated_fusion | 0.981410 | -0.000091 | 0.996179 | +0.001609 |
| paper9_w_o_structure | 0.981464 | -0.000038 | 0.996213 | +0.001643 |
| paper9_single_memory_tgn | 0.981499 | -0.000002 | 0.994605 | +0.000035 |
| paper9_full | 0.981501 | +0.000000 | 0.994570 | +0.000000 |
| no_dynamic_consistency | 0.981501 | +0.000000 | 0.994565 | -0.000005 |
| paper9_w_o_causal | 0.981620 | +0.000119 | 0.996444 | +0.001874 |
| no_adaptive_feedforward | 0.981744 | +0.000243 | 0.996475 | +0.001905 |
| no_dynamic_controller | 0.981750 | +0.000249 | 0.995808 | +0.001238 |
| no_input_gate | 0.981858 | +0.000356 | 0.996001 | +0.001431 |
| no_memory_gate | 0.981858 | +0.000356 | 0.995959 | +0.001389 |
| no_output_gate | 0.981858 | +0.000356 | 0.996054 | +0.001484 |

Interpretation: the attribute route has a large positive contribution on five datasets, but is harmful on CIC-Encrypted under the fixed aggregate-window test. The other component removals do not consistently reduce F1, so their necessity is not established.

These are single-seed results and do not by themselves support a top-tier acceptance claim.
