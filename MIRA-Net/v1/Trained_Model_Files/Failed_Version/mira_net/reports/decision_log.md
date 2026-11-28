# Decision log

This log records what was checked in the pair table before building the model, what was found, and what was decided.
Every number comes from `reports/dataset_audit`, `reports/architecture_comparison`, `reports/dataset_readiness_report.md`, or from the settings probe in section 6.
All model comparisons use the validation split only. The test split was not used for any decision.
No row of the table was changed or removed. The only change to the file is the removal of `lost_image_paths`, `found_image_paths` and `data_origin`, which gives the 46-column table `mira_net_training_data_final.csv`.

## 0. Summary

- The table is internally consistent: all 38 integrity checks pass (labels, split separation, recomputed distance and time, masks, category gate, taxonomy membership, similarity ranges, the image similarity floor of 0.60 for matching pairs, language label against the script of each description, description length of at most 60 characters, and the rules for which values may be missing).
- Check 1 (repeated pair variations): reproduced exactly. It is a design property, not an error. Pair-balanced weights were tested and did not help, so they are opt-in.
- Check 2 (distance, time, both_far): the positive rate rises and falls with distance and time because of how the scenarios were sampled. Unconstrained models learn the wrong direction for distance and time in 44 to 71 percent of counterfactual probes.
- Check 3 (architecture): the documented layout is not inadequate by itself, but every unconstrained model learns relations that point the wrong way. The selected model is a direction-constrained network.
- Follow-up checks (section 5): the 20 percent against 5 percent positive share is built into whole split groups and is correct, but it biased the raw probabilities by a factor of 2.6, so training and the train curves now use the validation class ratio. No missing value is wrong.
- Further findings: four label-pure sub-populations and anti-informative no-image rows. Details and suggested table changes are in section 4.

## 1. Check 1 - repeated physical pairs

Facts:

- 19,600 rows come from 18,110 physical pairs. 474 positive pairs appear between 2 and 9 times (1,964 rows). The other 36 positive pairs appear once. No negative pair repeats.
- 465 of the 474 repeated pairs span more than one scenario tag and 421 span more than one twin group.
- In all 474 repeated pairs the Lost post changes. The Found post never changes (0 of 474), and neither do its photo count, time or location. The Lost photo count changes in 392 pairs, the Lost time in 449 and the Lost location in 442.
- Attributes are consistent inside every post id. Twin groups never mix labels, items or Found posts. No item, post or split group crosses a split.
- 510 independent positive pairs produce 2,000 positive rows, so one pair can carry up to 9 rows.

Interpretation: the variants describe different ways the same owner could have posted about one Found item. That is realistic, and it is not a leak because whole groups stay in one split. The side effect is an effective positive sample of 510 and an uneven weight per pair.

Decision: keep the table. Pair-balanced loss weights (each physical pair carries equal total weight) are available with `--pair-weights` but are off by default. Over two sets of three seeds they lowered validation PR-AUC from 0.4272 to 0.4045, and from 0.4373 to 0.4084 when the validation metric also counts each pair once. ROC-AUC fell by about 0.002. A rule that does not improve either view should not change the training loss.

## 2. Check 2 - distance, time and both_far

Facts:

- Positive rate by distance (normal mode): 7.2 percent up to 0.05 km, rising to 20.7 percent at 1 to 5 km, then 7.6 percent at 5 to 20 km and 6.7 percent beyond 20 km.
- Positive rate by absolute time gap (normal mode): 8.8 percent up to 1 h, 19.7 percent at 24 to 48 h, 5.9 percent beyond 96 h.
- Reason: the hard-negative scenarios N02, N03, N06 and N07 hold 8,800 of the 17,600 negatives and all of them lie within 0.5 km and 12 h (N03 within 0.3 km and 6 h, N06 within 0.2 km and 6 h). Positives of P02, P04 and P09 to P12 reach 5 km and 48 h. In the window between those bounds there are positives but almost no negatives, so the positive rate rises there. This follows from the scenario bounds, not from how lost items behave.
- Single-feature AUC in normal mode is 0.566 for distance and 0.519 for time gap (larger values go with positives, which is the wrong way round). In direct-claim mode it is 0.068 and 0.241 (far and late go with negatives).
- Direct-claim mode: every positive lies within 4.81 km and 45.5 h, every negative is at least 0.50 km away, and all 965 direct-claim rows beyond 48 h are negatives.
- Gradient boosting on the validation split: 0.867 PR-AUC with all features, 0.428 without distance and time features, 0.226 with only distance, time and the mode flag, 0.562 with direction constraints on distance and time only.
- Unconstrained models raise the predicted probability when the pair is moved farther in 54 to 67 percent of probes and when the time gap grows in 44 to 71 percent of probes (documented MLP, GELU MLP, logistic regression, boosting).
- both_far: validation PR-AUC is 0.4307 with the documented definition, 0.4191 without the feature and 0.4333 with an absolute-time variant. The differences are within noise.

Interpretation: an item can travel far and be found days later, so far or late must never mean negative. That is why only the direction is constrained, not the magnitude. Holding the other evidence equal, a pair that is farther or later must not score higher than a closer or earlier one. A strongly matching far pair can still score high. The documented both_far feature is kept: it did not help and did not hurt, and it makes the joint far-and-late drop explicit.

Decision:

- Distance, both time gaps and both_far have a non-increasing effect (sign constraint on the first-layer weights and non-negative later weights).
- Distance is capped at 70 km and the time gap at 120 h, the bounds defined as extremely far.
- Training noise on distance and time stays small (about 10 percent and up to 3 h).
- The table is not changed. Suggested table changes are in section 4.

## 3. Check 3 - architecture

Facts:

- The documented layout is Linear 64, GELU, Dropout, Linear 32, Linear 1. There is no activation between the last two linear layers, so they compose into one linear map. The network is therefore a one-hidden-layer network with 64 units. This is a statement about the algebra, not a verdict.
- Results on the validation split (3 seeds per network, final defaults):

| candidate | PR-AUC | ROC-AUC | Recall@5 | MRR | distance violations | time violations | PR-AUC under similarity drift |
|---|---|---|---|---|---|---|---|
| documented MLP (language flag) | 0.7789 | 0.9692 | 0.9514 | 0.8443 | 0.541 | 0.487 | 0.7386 |
| documented MLP (gated language) | 0.7588 | 0.9668 | 0.9312 | 0.8087 | 0.549 | 0.510 | 0.7119 |
| GELU after both hidden layers | 0.7826 | 0.9695 | 0.9271 | 0.8245 | 0.559 | 0.441 | 0.7254 |
| selected: monotone tanh 64-32 | 0.4307 | 0.9339 | 0.8421 | 0.5317 | 0 | 0 | 0.3787 |
| logistic regression | 0.4941 | 0.9335 | 0.9393 | 0.6768 | 0.667 | 0.713 | 0.4701 |
| boosting, unconstrained | 0.8656 | 0.9845 | 0.9514 | 0.8941 | 0.658 | 0.522 | 0.6778 |
| boosting, direction-constrained | 0.4926 | 0.9419 | 0.8785 | 0.5833 | 0 | 0 | 0.3757 |

- The documented layout scores about the same as the variant with an activation after the second layer (0.7789 and 0.7588 against 0.7826), so its structure is not the problem.
- All unconstrained models learn relations that point the wrong way. Setting same_subcategory from 1 to 0 raises the score in 73 to 100 percent of probes, lowering description similarity raises it in 32 to 100 percent, and adding one more Lost photo at the same similarity raises it in 15 to 48 percent for the MLPs and boosting.
- The direction-constrained network has zero violations in every probe by construction.
- Under a fixed shift of the similarity values unconstrained boosting loses 0.188 PR-AUC, constrained boosting 0.117, the constrained network 0.052 and the documented MLPs 0.040 to 0.047.
- The standalone language flag lifts the constrained network from 0.4307 to 0.4404 PR-AUC and Recall@5 from 0.842 to 0.899. It does so through the 83 rows without a Lost photo and with descriptions in different languages, which are all positives (section 4). Candidates that use the flag are excluded from the recommendation whenever the audit finds such a cell.

Interpretation: most of the extra PR-AUC of the unconstrained models on this table comes from relations that would not transfer (sections 2 and 4). The constrained network is the honest estimate of what matching evidence alone separates here.

Decision: `monotone_tanh` is the default. The selection rule is in `scripts/compare_architectures.py`: among network candidates without direction violations and without a flagged shortcut, take the first whose PR-AUC is within 0.01 of the best. Direction-constrained boosting (0.4926) is shown as a reference ceiling and is 0.062 above the network. The documented layout stays available through `--architecture doc_exact --language-mode flag`, and `--architecture gelu_mlp` is also available. The behaviour report flags their violations.

## 4. Other findings in the table

Label-pure sub-populations (at least 30 rows, positive rate at least 0.6, overall rate about 0.10). Full list in `reports/dataset_audit/label_pure_subpopulations.csv`.

| sub-population | rows | positives | model handling |
|---|---|---|---|
| direct claim with a subcategory mismatch | 100 | 100 | same_subcategory may only raise the score |
| direct claim within 0.5 km | 194 | 194 | distance may only lower the score. The cliff at 0.50 km remains in the data |
| no Lost photo and descriptions in different languages | 83 | 83 | the language flag is replaced by gated description features |
| direct claim with two Lost photos | 48 | 48 | the pair-count feature may only lower the score |

- Normal-mode rows without a Lost photo (1,708 rows, 300 positives) are anti-informative for any direction-constrained model. Larger distance (AUC 0.684) and larger time gap (0.650) go with positives, and higher description similarity goes with negatives (AUC 0.377), because the no-image negatives of N07 lie within 0.5 km and 12 h and have more similar descriptions than the no-image positives. On validation the logits of this mode have ROC-AUC 0.41, so training prints a warning and uses the global calibrator for that mode instead of a flat one.
- Cross-main pairs (268 rows) exist only with the Lost post in category 19 Other. The feature builder uses the category of the non-Other side, so the opposite orientation is handled identically.
- The audited table is `mira_net_training_data_c71759.csv` (comma separated, UTF-8 with a byte order mark, 49 columns on disk, 46 after the loader drops the image path and origin columns). An earlier export of the same table, `mira_net_training_data.csv`, has identical values in every column the model uses, but its text columns lost their Bangla characters. The validator flags that export (24,684 language mismatches), so it cannot be used by accident. In the audited table every description agrees with its language label, no description is longer than 60 characters, item names appear exactly on the Other pairs, and the Lost and Found writer ids always differ. The model does not read text columns.
- 100 positives have a different subcategory and 25 a different main category from their Found post. This is by design (P11 and the Other pairs).
- Lost and Found post ids carry consistent attributes, coordinates are inside Bangladesh, and every (main, subcategory) pair exists in the taxonomy.

Suggested table changes, to be applied by whoever builds the table:

1. Direct-claim negatives: add rows within 0.5 km (including within 0.05 km) and within 48 h, rows with a wrong subcategory, rows with two photos, and add direct-claim positives that are far or late.
2. Normal mode: draw distance and time for positives and negatives from the same sampler, except in scenarios that are meant to be far or late, so that windows such as 0.5 to 5 km and 12 to 48 h do not carry the label.
3. No-image negatives (N07): spread distance and time like the no-image positives and lower their description similarity to the same range.
4. Add description pairs in different languages to N04 and N07 at roughly the 25 percent rate seen in the other negative scenarios.
5. Add Other pairs with the Found post in category 19 and the Lost post in a category 1 to 18 Other subcategory.
6. Optional: one twin_group_id per physical pair (421 pairs currently span several groups).

## 5. Split, class ratio and missing values (follow-up checks)

The full evidence is in `reports/dataset_readiness_report.md`. In short:

- Split: train groups hold 17 to 22 percent positives and validation and test groups 4 to 5 percent, a property of whole groups that follows the plan (about 4 negatives per positive for training and 20 for evaluation). Negatives have the same scenario mix in all splits and group integrity is complete. A re-split would mix groups built for different purposes and cannot equalise the ratios, so none was made. Validation and test hold 77 and 75 independent positive pairs, so their metrics carry about plus or minus 0.05 (bootstrap intervals are now part of `scripts/evaluate.py`).
- Class ratio: ranking quality does not depend on the ratio shift, but the raw probabilities did (mean raw probability 0.120 against a true rate of 0.047, raw ECE 0.074). The training loss now weights negatives by 5.06, so the raw mean is 0.041 and the raw ECE 0.009. The train curves use the same weights and are directly comparable with the validation curves. Calibration on the validation split stays in place (cross-fitted ECE 0.008).
- Missing values: every missing value follows a rule and none is wrong. The validator now enforces the rules and the feature code rejects missing values in the columns the model reads.

## 6. Settings and their evidence

Validation split, 3 seeds, direction-constrained network. The first row is the selected configuration. Log loss is measured on the raw probabilities.

| setting | PR-AUC | PR-AUC under similarity drift | raw log loss | Recall@5 | MRR | epochs run |
|---|---|---|---|---|---|---|
| default (learning rate 0.005, dropout 0.1, augmentation on, prior matching on, pair weights off) | 0.4307 | 0.3787 | 0.1105 | 0.8421 | 0.5317 | 60 |
| prior matching off | 0.4068 | 0.3696 | 0.1680 | 0.8421 | 0.5223 | 53 |
| pair-balanced weights on | 0.4087 | 0.3726 | 0.1127 | 0.8340 | 0.5192 | 52 |
| augmentation off | 0.3965 | 0.3584 | 0.1125 | 0.8300 | 0.5298 | 39 |
| learning rate 0.001 (documented value) | 0.3766 | 0.3501 | 0.1185 | 0.8138 | 0.5118 | 60 |
| learning rate 0.002 | 0.3953 | 0.3664 | 0.1141 | 0.8421 | 0.5245 | 60 |
| learning rate 0.01 | 0.4231 | 0.3870 | 0.1119 | 0.8300 | 0.5195 | 37 |
| dropout 0.0 | 0.4217 | 0.3726 | 0.1121 | 0.8381 | 0.5397 | 60 |
| dropout 0.2 | 0.4220 | 0.3723 | 0.1124 | 0.8219 | 0.5167 | 60 |

The clear effects are the raw log loss with prior matching (0.1105 against 0.1680) and the lower PR-AUC at the documented learning rate. The sign-constrained network needs a larger learning rate than the documented 0.001 because its weights are reparameterised. Other differences are about 0.01 to 0.03, the noise level for three seeds.

## 7. What was verified and what was not

Verified by running the code on the table: loading, validation, features (training route and serving route agree on all 19,600 rows, largest difference 0.00005), training of all architectures, early stopping, calibration, evaluation with bootstrap intervals, behaviour tests, monitoring schedule (baseline, epochs 5 to 40, final), ONNX export (largest logit difference 1e-6), the command line scripts and the 109 automated tests.
The final table `mira_net_training_data_final.csv` was compared with the source cell by cell and passes all 38 integrity checks.

Not run here: the DINOv2, e5 and background-removal backends in `mira_net/embeddings.py`, because they need model downloads and the packages listed in `requirements-optional.txt`. The surrounding logic is covered with stand-in embedders. Run `scripts/prepare_pair_monitor.py` once on your machine before the first monitored training run.
