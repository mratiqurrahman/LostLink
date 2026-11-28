# Architecture comparison (validation split only)

Columns: violation_* is the share of counterfactual probes in which moving the evidence in the less favourable direction (farther, later, lower similarity) raised the predicted probability. shift_pr_auc_change is the PR-AUC change when similarity values are shifted by a fixed drift. matched_pr_auc reweights negatives to the positives' distance and time cell distribution.

| candidate | val_pr_auc | val_roc_auc | val_log_loss | recall_at_5 | mrr | normal_mode_pr_auc | direct_claim_pr_auc | matched_pr_auc | shift_pr_auc_change | violation_distance | violation_time | violation_image | violation_description | violation_subcategory | violation_image_count |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| documented_mlp_language_flag | 0.7789 | 0.9692 | 0.0747 | 0.9514 | 0.8443 | 0.7728 | 0.8203 | 0.7781 | -0.0402 | 0.5406 | 0.4873 | 0.0001 | 0.3239 | 0.7313 | 0.2514 |
| documented_mlp_gated | 0.7588 | 0.9668 | 0.0777 | 0.9312 | 0.8087 | 0.7504 | 0.8163 | 0.7443 | -0.0470 | 0.5491 | 0.5105 | 0.0000 | 0.3391 | 0.8691 | 0.2126 |
| gelu_mlp | 0.7826 | 0.9695 | 0.0735 | 0.9271 | 0.8245 | 0.7761 | 0.8259 | 0.7696 | -0.0572 | 0.5589 | 0.4412 | 0.0006 | 0.3189 | 0.8908 | 0.1501 |
| monotone_tanh | 0.4307 | 0.9339 | 0.1105 | 0.8421 | 0.5317 | 0.3242 | 0.7858 | 0.4252 | -0.0520 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| monotone_tanh_language_flag | 0.4404 | 0.9412 | 0.1086 | 0.8988 | 0.5929 | 0.3334 | 0.7843 | 0.4456 | -0.0437 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| monotone_tanh_wide | 0.4219 | 0.9327 | 0.1115 | 0.8300 | 0.5304 | 0.3110 | 0.7767 | 0.3904 | -0.0466 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| monotone_tanh_no_both_far | 0.4191 | 0.9320 | 0.1122 | 0.8178 | 0.5160 | 0.3109 | 0.7777 | 0.3839 | -0.0406 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| monotone_tanh_both_far_abs | 0.4333 | 0.9344 | 0.1104 | 0.8381 | 0.5342 | 0.3280 | 0.7866 | 0.4278 | -0.0580 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| logistic_regression | 0.4941 | 0.9335 | 0.1121 | 0.9393 | 0.6768 | 0.4929 | 0.4680 | 0.5965 | -0.0240 | 0.6674 | 0.7131 | 0.0000 | 0.9955 | 1.0000 | 0.0000 |
| hgb_unconstrained | 0.8656 | 0.9845 | 0.0520 | 0.9514 | 0.8941 | 0.8705 | 0.8401 | 0.8682 | -0.1878 | 0.6580 | 0.5224 | 0.0603 | 0.4770 | 1.0000 | 0.4776 |
| hgb_monotone | 0.4926 | 0.9419 | 0.1079 | 0.8785 | 0.5833 | 0.4075 | 0.7900 | 0.5149 | -0.1169 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Selection rule: among neural network candidates whose violation shares are all at most 0.001, take the first candidate in the list whose validation PR-AUC is within 0.01 of the best such candidate.

Recommended candidate: monotone_tanh

Candidates excluded because the audit found a label-pure sub-population for their input: standalone language flag (candidates with language_mode flag)

Best direction-constrained non-network reference: hgb_monotone (validation PR-AUC 0.4926)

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
