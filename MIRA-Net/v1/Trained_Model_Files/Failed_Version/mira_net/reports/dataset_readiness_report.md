# Dataset readiness report

Table checked: `mira_net_training_data_c71759.csv` (49 columns on disk, 19,600 rows).
Final table for training: `mira_net_training_data_final.csv` (the same file with only `lost_image_paths`, `found_image_paths` and `data_origin` removed, 46 columns). Every remaining cell was compared with the source and is identical. No row was added, removed or edited. The `dataset_split` column was not changed.

## Verdict

The final table is ready for training. All 38 integrity checks pass, no group, item, post or physical pair crosses a split, and every missing value follows a rule. Three points needed attention. Two led to code changes. One was checked and needs no change.

| # | question | confirmed problem? | action |
|---|---|---|---|
| 1 | Train 20 percent positives against 5 percent in validation and test | The difference is built into the groups and is correct. Its side effects on the raw probabilities and on the train curves were measurable | Training weights and train curves are now measured at the validation class ratio. No re-split |
| 2 | 2,000 positives against 17,600 negatives | The overall ratio is not what the model sees. The per-split ratio shift biased the raw probabilities by a factor of 2.6 and did not affect ranking | Same prior-matching change, evaluation reports now carry confidence intervals |
| 3 | Missing values | No wrong missing values exist. Every one follows a rule | Rules are now enforced by the validator, and the feature code rejects missing values in the columns it reads |

## 1. Split and class ratio

Facts from the table:

| split | rows | positives | negatives per positive | split groups | positive share per group | independent positive pairs |
|---|---|---|---|---|---|---|
| train | 6,993 | 1,393 | 4.02 | 28 | 17.3 to 22.3 percent | 358 |
| val | 6,295 | 295 | 20.34 | 6 | 4.0 to 5.0 percent | 77 |
| test | 6,312 | 312 | 19.23 | 6 | 4.3 to 5.1 percent | 75 |

- The ratio is a property of whole split groups. Every training group has 17 to 22 percent positives and every validation or test group has 4 to 5 percent. The ranges do not overlap. This follows the plan of 1 to 4 negatives per positive for training and about 1 to 20 for evaluation. Moving groups between splits could not equalise the ratios. It would mix groups built for different purposes and change nothing about the independent pair counts. A re-split is therefore not needed and was not done.
- The negatives have the same scenario mix in all three splits (largest gap 0.0 points). Positive scenario shares differ by at most 7.3 points (scenario P02 makes up 20.6, 22.4 and 15.1 percent of the positives in train, validation and test), and the overall difference is not significant (chi-square p 0.79). There is no covariate shift apart from the class ratio.
- Group integrity is complete. Split groups, lost items, found items, lost posts, found posts, twin groups, physical pairs and pair ids each appear in exactly one split.
- Validation and test rest on 77 and 75 independent positive pairs, so their metrics are noisy. A grouped bootstrap over 857 lost items gives these 95 percent intervals for the validation split: ROC-AUC 0.925 to 0.944, PR-AUC 0.369 to 0.479, Recall@5 0.774 to 0.879, MRR 0.472 to 0.574. `scripts/evaluate.py` now prints and stores such intervals.
- Lost item category mix differs between splits (for example household items 3.0 percent in validation and 6.3 percent in training) because each split holds few items per category. This is a limit of the sample, not an error.

Effect of the ratio shift (validation split only, 5 seeds, same code):

| training | ROC-AUC | PR-AUC | Recall@5 | MRR | mean raw probability (true rate 0.0469) | raw ECE | raw log loss | calibrated ECE (cross-fitted) | calibrated log loss (cross-fitted) |
|---|---|---|---|---|---|---|---|---|---|
| ratio as built | 0.9323 | 0.3960 | 0.8300 | 0.5153 | 0.1204 | 0.0736 | 0.1655 | 0.0089 | 0.1144 |
| matched to validation ratio | 0.9338 | 0.4212 | 0.8259 | 0.5199 | 0.0405 | 0.0086 | 0.1124 | 0.0079 | 0.1120 |

Ranking quality does not depend on the ratio. The raw probabilities did: they overstated the rate by 2.6 times. Calibration already repaired this, but the raw outputs, the loss and accuracy curves and the pair monitor values were on the wrong scale, and the train curves could not be compared with the validation curves (a trivial all-negative predictor already reaches 95.3 percent accuracy on validation and 80.1 percent on train).

Change made: the loss weights negatives by (validation negatives per positive) divided by (train negatives per positive), which is 5.06 on this table, so the training loss sees the validation ratio. The train metrics in the curves use the same weights, so train and validation curves are directly comparable. Calibration and thresholds are still fitted on the validation split. `--no-prior-match` turns the training weights off. The factor is computed from the table and written to `training_summary.json`.

## 2. Pair weights

The repeated positive pairs (474 pairs, 2 to 9 rows each) are by design. Pair-balanced weights were tested again together with the new ratio matching. They lowered validation PR-AUC from 0.4272 to 0.4045 (0.4373 to 0.4084 when each pair counts once) and ROC-AUC by 0.002 over two seed sets, so they are now opt-in (`--pair-weights`) instead of the default. This is a correction of the earlier default, made because the evidence did not support it.

## 3. Missing values

Every column with missing values, and the rule it follows:

| column | missing rows | rule | unexpected |
|---|---|---|---|
| lost_item_name, found_item_name | 17,895 each | missing exactly where the item name mask is 1 (all non-Other pairs) | 0 |
| lost_description, lost_description_language, lost_desc_writer_id | 2,628 each | missing exactly on direct-claim rows | 0 |
| lost_image_paths | 3,056 | missing exactly where the Lost post has no photo | 0 |
| dataset_note | 6,933 | optional free-text note | 0 |

- All other columns are complete. There are no placeholder strings, no blank or padded text, no infinite values, and the listed image paths match the photo counts on both sides.
- Similarity values of 0 occur exactly where the mask is 1 (3,056 image rows, 2,628 text rows, 17,895 item-name rows) and nowhere else.
- Two rows (both negatives) have a time difference of exactly minus 1.0 hour. Both agree with their timestamps and are valid.
- Handling in the code: the loader drops the three named columns, the language code of a missing label becomes 0, missing similarity evidence is zeroed and flagged, and training stops with a clear message if a column the model reads has a missing value or an unknown mode.

Changes made: the validator now checks that descriptions and language labels are present exactly on normal rows, that found text is always present, that item names follow the mask, and that no text value is a placeholder. The feature builder rejects missing or infinite feature values. `scripts/audit_dataset.py` writes `missing_values.csv`, `masked_values.csv` and a missing-value section that separates expected from unexpected cases.

## Remaining points about the content (unchanged by this check)

These come from the earlier audit and still apply: four sub-populations that contain only positives (direct claims with a subcategory mismatch, direct claims within 0.5 km, rows without a Lost photo and descriptions in different languages, direct claims with two Lost photos), and Lost-photo-free rows that a direction-constrained model cannot rank. The model design prevents them from becoming shortcuts. Suggested table changes are in `reports/decision_log.md`.
