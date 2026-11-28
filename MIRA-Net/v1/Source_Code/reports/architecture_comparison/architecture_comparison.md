# Architecture comparison (validation split only)

Columns: violation_* is the share of counterfactual probes in which moving the evidence in the less favourable direction (farther, later, lower similarity) raised the predicted probability. shift_pr_auc_change is the PR-AUC change when similarity values are shifted by a fixed drift. matched_pr_auc reweights negatives to the positives' distance and time cell distribution.

| candidate | val_pr_auc | val_roc_auc | val_log_loss | recall_at_5 | mrr | normal_mode_pr_auc | direct_claim_pr_auc | matched_pr_auc | shift_pr_auc_change | violation_distance | violation_time | violation_image | violation_description | violation_subcategory | violation_image_count |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| documented_mlp_language_flag | 0.7733 | 0.9695 | 0.1034 | 0.9474 | 0.8271 | 0.7671 | 0.8123 | 0.7690 | -0.0438 | 0.5652 | 0.5112 | 0.0000 | 0.2717 | 0.7543 | 0.1683 |
| documented_mlp_gated | 0.7523 | 0.9680 | 0.1018 | 0.9393 | 0.8169 | 0.7448 | 0.8025 | 0.7365 | -0.0489 | 0.5777 | 0.5463 | 0.0000 | 0.2838 | 0.8599 | 0.1260 |
| gelu_mlp | 0.7876 | 0.9708 | 0.0930 | 0.9271 | 0.8378 | 0.7800 | 0.8272 | 0.7772 | -0.0558 | 0.5687 | 0.4256 | 0.0000 | 0.2969 | 0.8359 | 0.1220 |
| monotone_tanh | 0.4007 | 0.9329 | 0.1551 | 0.8421 | 0.5237 | 0.3047 | 0.7475 | 0.3205 | -0.0358 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| monotone_tanh_language_flag | 0.4067 | 0.9374 | 0.1617 | 0.8866 | 0.5836 | 0.3252 | 0.7029 | 0.3423 | -0.0317 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| monotone_tanh_wide | 0.4036 | 0.9321 | 0.1601 | 0.8502 | 0.5214 | 0.2952 | 0.7765 | 0.3871 | -0.0307 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| monotone_tanh_no_both_far | 0.4069 | 0.9331 | 0.1637 | 0.8502 | 0.5235 | 0.3047 | 0.7650 | 0.3692 | -0.0307 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| monotone_tanh_both_far_abs | 0.4019 | 0.9332 | 0.1676 | 0.8340 | 0.5219 | 0.3036 | 0.7380 | 0.3209 | -0.0387 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| logistic_regression | 0.4700 | 0.9344 | 0.1652 | 0.9312 | 0.6610 | 0.4634 | 0.4800 | 0.5732 | -0.0220 | 0.6647 | 0.7021 | 0.0000 | 0.9993 | 1.0000 | 0.0000 |
| hgb_unconstrained | 0.8673 | 0.9834 | 0.0710 | 0.9474 | 0.8917 | 0.8717 | 0.8479 | 0.8708 | -0.1780 | 0.6480 | 0.5269 | 0.0540 | 0.4669 | 1.0000 | 0.2978 |
| hgb_monotone | 0.4750 | 0.9415 | 0.1591 | 0.8704 | 0.5866 | 0.4093 | 0.7961 | 0.5097 | -0.1091 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Selection rule: among neural network candidates whose violation shares are all at most 0.001, take the first candidate in the list whose validation PR-AUC is within 0.01 of the best such candidate.

Recommended candidate: monotone_tanh

Best direction-constrained non-network reference: hgb_monotone (validation PR-AUC 0.4750)

## Candidate descriptions

- documented_mlp_language_flag: Linear64-GELU-Dropout-Linear32-Linear1 on the documented feature list (standalone language flag), unconstrained
- documented_mlp_gated: same layout with gated language features, unconstrained
- gelu_mlp: 64-32 with GELU after both hidden layers, unconstrained
- monotone_tanh: 64-32 tanh with sign-constrained weights (selected default)
- monotone_tanh_language_flag: monotone_tanh with the standalone language flag
- monotone_tanh_wide: 128-64 tanh with sign-constrained weights
- monotone_tanh_no_both_far: monotone_tanh without the both_far feature
- monotone_tanh_both_far_abs: monotone_tanh with both_far built from the absolute time gap
- logistic_regression: linear baseline
- hgb_unconstrained: gradient boosting, no constraints
- hgb_monotone: gradient boosting with monotone constraints
