# Decision log

This log records what was checked in the pair table before building the model, what was found, and what was decided.
Every number comes from `reports/dataset_audit` and `reports/architecture_comparison`, or from the settings probe listed in section 5.
All model comparisons use the validation split only. The test split was not used for any decision.
No row of the table was changed or removed.

## 0. Summary

- The table is internally consistent: all 33 integrity checks pass (labels, split separation, recomputed distance and time, masks, category gate, taxonomy membership, similarity ranges, image similarity floor of 0.60 for matching pairs).
- Check 1 (repeated pair variations): reproduced exactly. It is a design property, not an error. It is handled with pair-balanced loss weights.
- Check 2 (distance, time, both_far): the positive rate does rise and fall with distance and time. The cause is how the scenarios were sampled. Unconstrained models learn the wrong direction for distance and time in 43 to 70 percent of counterfactual probes.
- Check 3 (architecture): the documented layout is not inadequate by itself, but every unconstrained model learns relations that point the wrong way. The selected model is a direction-constrained network.
- Further findings: four label-pure sub-populations, anti-informative no-image rows, and text columns that lost their Bangla characters. Details and suggested table changes are in section 4.

## 1. Check 1 - repeated physical pairs

Facts:

- 19,600 rows come from 18,110 physical pairs. 474 positive pairs appear between 2 and 9 times (1,964 rows). The other 36 positive pairs appear once. No negative pair repeats.
- 465 of the 474 repeated pairs span more than one scenario tag and 421 span more than one twin group.
- In all 474 repeated pairs the Lost post changes. The Found post never changes (0 of 474), and neither do its photo count, time or location. The Lost photo count changes in 392 pairs, the Lost time in 449 and the Lost location in 442.
- Attributes are consistent inside every post id. Twin groups never mix labels, items or Found posts. No item, post or split group crosses a split.
- 510 independent positive pairs produce 2,000 positive rows, so one pair can carry up to 9 rows.

Interpretation: the variants describe different ways the same owner could have posted about one Found item. That is realistic, and it is not a leak because whole groups stay in one split. The side effect is an effective positive sample of 510 and an uneven weight per pair.

Decision: keep the table. Training uses pair-balanced weights, so each physical pair carries equal total weight (weights from 0.44 to about 3.9, mean 1). Validation log loss is 0.1551 with the weights and 0.1680 without them. PR-AUC is unchanged within noise (0.4007 and 0.4068).

## 2. Check 2 - distance, time and both_far

Facts:

- Positive rate by distance (normal mode): 7.2 percent up to 0.05 km, rising to 20.7 percent at 1 to 5 km, then 7.6 percent at 5 to 20 km and 6.7 percent beyond 20 km.
- Positive rate by absolute time gap (normal mode): 8.8 percent up to 1 h, 19.7 percent at 24 to 48 h, 5.9 percent beyond 96 h.
- Reason: the hard-negative scenarios N02, N03, N06 and N07 hold 8,800 of the 17,600 negatives and all of them lie within 0.5 km and 12 h (N03 within 0.3 km and 6 h, N06 within 0.2 km and 6 h). Positives of P02, P04 and P09 to P12 reach 5 km and 48 h. In the window between those bounds there are positives but almost no negatives, so the positive rate rises there. This follows from the scenario bounds, not from how lost items behave.
- Single-feature AUC in normal mode is 0.566 for distance and 0.519 for time gap (larger values go with positives, which is the wrong way round). In direct-claim mode it is 0.068 and 0.241 (far and late go with negatives).
- Direct-claim mode: every positive lies within 4.81 km and 45.5 h, every negative is at least 0.50 km away, and all 965 direct-claim rows beyond 48 h are negatives.
- Gradient boosting on the validation split: 0.867 PR-AUC with all features, 0.428 without distance and time features, 0.226 with only distance, time and the mode flag, 0.562 with direction constraints on distance and time only.
- Unconstrained models raise the predicted probability when the pair is moved farther in 57 to 66 percent of probes and when the time gap grows in 43 to 70 percent of probes (documented MLP, GELU MLP, logistic regression, boosting).
- both_far: validation PR-AUC is 0.4007 with the documented definition, 0.4069 without the feature and 0.4019 with an absolute-time variant. The differences are within noise.

Interpretation: an item can travel far and be found days later, so far or late must never mean negative. That is why only the direction is constrained, not the magnitude. Holding the other evidence equal, a pair that is farther or later must not score higher than a closer or earlier one. A strongly matching far pair can still score high. The documented both_far feature is kept: it did not help and did not hurt, and it makes the joint far-and-late drop explicit.

Decision:

- Distance, both time gaps and both_far have a non-increasing effect (sign constraint on the first-layer weights and non-negative later weights).
- Distance is capped at 70 km and the time gap at 120 h, the bounds defined as extremely far.
- Training noise on distance and time stays small (about 10 percent and up to 3 h).
- The table is not changed. Suggested table changes are in section 4.

## 3. Check 3 - architecture

Facts:

- The documented layout is Linear 64, GELU, Dropout, Linear 32, Linear 1. There is no activation between the last two linear layers, so they compose into one linear map. The network is therefore a one-hidden-layer network with 64 units. This is a statement about the algebra, not a verdict.
- Results on the validation split (3 seeds per network):

| candidate | PR-AUC | ROC-AUC | Recall@5 | MRR | distance violations | time violations | PR-AUC change under drift |
|---|---|---|---|---|---|---|---|
| documented MLP (language flag) | 0.7733 | 0.9695 | 0.9474 | 0.8271 | 0.565 | 0.511 | -0.0438 |
| documented MLP (gated language) | 0.7523 | 0.9680 | 0.9393 | 0.8169 | 0.578 | 0.546 | -0.0489 |
| GELU after both hidden layers | 0.7876 | 0.9708 | 0.9271 | 0.8378 | 0.569 | 0.426 | -0.0558 |
| selected: monotone tanh 64-32 | 0.4007 | 0.9329 | 0.8421 | 0.5237 | 0 | 0 | -0.0358 |
| logistic regression | 0.4700 | 0.9344 | 0.9312 | 0.6610 | 0.665 | 0.702 | -0.0220 |
| boosting, unconstrained | 0.8673 | 0.9834 | 0.9474 | 0.8917 | 0.648 | 0.527 | -0.1780 |
| boosting, direction-constrained | 0.4750 | 0.9415 | 0.8704 | 0.5866 | 0 | 0 | -0.1091 |

- The documented layout scores about the same as the variant with an activation after the second layer (0.7733 and 0.7523 against 0.7876), so its structure is not the problem.
- All unconstrained models learn relations that point the wrong way. Setting same_subcategory from 1 to 0 raises the score in 75 to 100 percent of probes, lowering description similarity raises it in 27 to 100 percent, and adding one more Lost photo at the same similarity raises it in 12 to 30 percent for the MLPs and boosting.
- The direction-constrained network has zero violations in every probe by construction.
- Under a fixed shift of the similarity values the constrained network loses 0.036 PR-AUC, the constrained boosting model loses 0.109 and unconstrained boosting loses 0.178.

Interpretation: most of the extra PR-AUC of the unconstrained models on this table comes from relations that would not transfer (sections 2 and 4). The constrained network is the honest estimate of what matching evidence alone separates here.

Decision: `monotone_tanh` is the default. The selection rule is in `scripts/compare_architectures.py`: among network candidates without direction violations, take the first whose PR-AUC is within 0.01 of the best. Direction-constrained boosting (0.4750) is shown as a reference ceiling and is 0.075 above the network. The documented layout stays available through `--architecture doc_exact --language-mode flag`, and `--architecture gelu_mlp` is also available. The behaviour report flags their violations.

## 4. Other findings in the table

Label-pure sub-populations (at least 30 rows, positive rate at least 0.6, overall rate about 0.10). Full list in `reports/dataset_audit/label_pure_subpopulations.csv`.

| sub-population | rows | positives | model handling |
|---|---|---|---|
| direct claim with a subcategory mismatch | 100 | 100 | same_subcategory may only raise the score |
| direct claim within 0.5 km | 194 | 194 | distance may only lower the score. The cliff at 0.50 km remains in the data |
| no Lost photo and descriptions in different languages | 83 | 83 | the language flag is replaced by gated description features |
| direct claim with two Lost photos | 48 | 48 | the pair-count feature may only lower the score |

- Normal-mode rows without a Lost photo (1,708 rows, 300 positives) are anti-informative for any direction-constrained model. Larger distance (AUC 0.684) and larger time gap (0.650) go with positives, and higher description similarity goes with negatives (AUC 0.377), because the no-image negatives of N07 lie within 0.5 km and 12 h and have more similar descriptions than the no-image positives. On validation the logits of this mode have ROC-AUC 0.43, so training prints a warning and uses the global calibrator for that mode instead of a flat one.
- Cross-main pairs (268 rows) exist only with the Lost post in category 19 Other. The feature builder uses the category of the non-Other side, so the opposite orientation is handled identically.
- The text columns lost their Bangla characters (65 to 70 percent of descriptions contain runs of question marks). The model does not read text columns, and the language columns agree with the text (Bangla rows contain no Latin letters, English rows no question marks).
- 100 positives have a different subcategory and 25 a different main category from their Found post. This is by design (P11 and the Other pairs).
- Lost and Found post ids carry consistent attributes, coordinates are inside Bangladesh, descriptions are at most 60 characters, and every (main, subcategory) pair exists in the taxonomy.

Suggested table changes, to be applied by whoever builds the table:

1. Direct-claim negatives: add rows within 0.5 km (including within 0.05 km) and within 48 h, rows with a wrong subcategory, rows with two photos, and add direct-claim positives that are far or late.
2. Normal mode: draw distance and time for positives and negatives from the same sampler, except in scenarios that are meant to be far or late, so that windows such as 0.5 to 5 km and 12 to 48 h do not carry the label.
3. No-image negatives (N07): spread distance and time like the no-image positives and lower their description similarity to the same range.
4. Add description pairs in different languages to N04 and N07 at roughly the 25 percent rate seen in the other negative scenarios.
5. Add Other pairs with the Found post in category 19 and the Lost post in a category 1 to 18 Other subcategory.
6. Re-export the text columns as UTF-8 with a byte order mark.
7. Optional: one twin_group_id per physical pair (421 pairs currently span several groups).

## 5. Settings and their evidence

Validation split, 3 seeds, direction-constrained network (the default row is the selected configuration):

| setting | PR-AUC | log loss | PR-AUC change under drift | epochs run |
|---|---|---|---|---|
| default (learning rate 0.005, dropout 0.1, augmentation on, pair weights on) | 0.4007 | 0.1551 | -0.0358 | 60 |
| pair weights off | 0.4068 | 0.1680 | -0.0372 | 53 |
| augmentation off | 0.4090 | 0.1624 | -0.0471 | 60 |
| learning rate 0.001 (documented value) | 0.3713 | 0.1747 | -0.0231 | 60 |
| learning rate 0.002 | 0.3737 | 0.1708 | -0.0205 | 60 |
| learning rate 0.01 | 0.3861 | 0.1635 | -0.0254 | 56 |
| dropout 0.0 | 0.4017 | 0.1706 | -0.0332 | 59 |
| dropout 0.2 | 0.3834 | 0.1822 | -0.0301 | 52 |

The default has the lowest validation log loss and a smaller drift loss than the run without augmentation. PR-AUC differences between rows are about 0.01, which is the noise level for three seeds. The sign-constrained network needs a larger learning rate than the documented 0.001 because its weights are reparameterised.

## 6. What was verified and what was not

Verified by running the code on the table: loading, validation, features (training route and serving route agree on all 19,600 rows, largest difference 0.00005), training of all architectures, early stopping, calibration, evaluation, behaviour tests, monitoring schedule (baseline, epochs 5 to 40, final), ONNX export (largest logit difference 1e-6), the command line scripts and the 90 automated tests.

Not run here: the DINOv2, e5 and background-removal backends in `mira_net/embeddings.py`, because they need model downloads and the packages listed in `requirements-optional.txt`. The surrounding logic is covered with stand-in embedders. Run `scripts/prepare_pair_monitor.py` once on your machine before the first monitored training run.
