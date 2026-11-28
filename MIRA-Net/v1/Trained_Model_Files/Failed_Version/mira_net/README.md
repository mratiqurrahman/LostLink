# MIRA-Net

MIRA-Net is the small neural network that scores how likely a Lost post and a Found post describe the same physical item.
This package holds the complete code for the model: table validation, features, training, calibration, evaluation, behaviour tests, private pair monitoring, serving and ONNX export.
It contains no trained weights. Training runs on a laptop CPU and needs only NumPy, pandas, SciPy, scikit-learn and matplotlib.

## Contents

```
mira_net/            library code
scripts/             command line entry points
tests/               automated tests (python tests/run_all.py)
examples/            example serving records and an example pair manifest
reports/             dataset audit, architecture comparison and decision log
requirements.txt     required packages
requirements-optional.txt  packages for ONNX checks and for building private pair features from images
```

| script | purpose |
|---|---|
| `scripts/audit_dataset.py` | integrity checks, repeated pairs, distance and time analysis, label-pure sub-populations |
| `scripts/compare_architectures.py` | compares candidate models on the validation split with behavioural probes |
| `scripts/train.py` | trains the ensemble and writes the model, curves, calibration, evaluation and behaviour reports |
| `scripts/evaluate.py` | evaluates a trained model on one split. The test split can be read only once per model |
| `scripts/prepare_pair_monitor.py` | builds the private pair feature file used by the training monitor |
| `scripts/predict.py` | scores records from a JSON file with a trained model |
| `scripts/export_onnx.py` | exports the trained ensemble to ONNX and checks it against the NumPy forward pass |

## Install

```
pip install -r requirements.txt
python tests/run_all.py
```

Optional: `pip install -r requirements-optional.txt` for ONNX checks and for the image and text embedding backends.

## Quick start

```
python scripts/audit_dataset.py --data mira_net_training_data_final.csv --output-dir reports/dataset_audit
python scripts/compare_architectures.py --data mira_net_training_data_final.csv --output-dir reports/architecture_comparison
python scripts/train.py --data mira_net_training_data_final.csv --output-dir outputs
python scripts/evaluate.py --data mira_net_training_data_final.csv --model-dir outputs/model --split test
```

The table can be tab or comma separated, UTF-8 with or without a byte order mark. The loader detects the separator, removes the image path and origin columns if they are present, and runs 38 integrity checks, among them the language label against the script of each description and the rules for which values may be missing. Training stops when a check fails (`--skip-validation` overrides this).
`train.py` never reads the test split. `evaluate.py --split test` writes a lock file next to the model and refuses a second run unless `--allow-repeat` is given. `evaluate.py` also stores grouped bootstrap intervals (resampling Lost items, `--bootstrap 200`) because validation and test hold only about 75 independent positive pairs each.

Useful `train.py` options: `--architecture monotone|gelu_mlp|doc_exact`, `--language-mode gated|flag`, `--both-far doc|abs|off`, `--seeds 11,23,37,41,53`, `--epochs 40`, `--patience 8`, `--learning-rate 0.005`, `--no-augment`, `--no-prior-match`, `--pair-weights`, `--pair-monitor FILE`, `--export-onnx`.

## What training writes

```
outputs/
  training_log.txt
  data_validation.json
  training/      seed_history.csv  ensemble_history.csv  training_summary.json
                 accuracy_curve.png  loss_curve.png  validation_pr_auc_curve.png
                 generalization_curve.png  training_overview.png
  model/         ensemble_weights.npz  network_spec.json  feature_builder.json
                 calibration.json  thresholds.json  train_config.json  (mira_net.onnx with --export-onnx)
  evaluation/    validation_report.json  validation_scenarios.csv  validation_predictions.csv
                 reliability.png  scenario_scores.png
  behavior/      behavior_report.json  behavior_sweeps.png
  pair_monitor/  stage_results.csv  stage_summary.csv  summary.json  monitoring_note.txt  pair_monitor_curve.png
```

Reading the curves:

- Every epoch of every seed is logged, plus the ensemble (mean of the member logits). The curves show train and validation accuracy, log loss, PR-AUC, ROC-AUC, balanced accuracy and Brier score. The generalisation plot shows the ROC-AUC gap and the log loss gap.
- Train metrics are computed on the full training split in evaluation mode (no dropout, no augmentation). The running training loss with dropout and augmentation is logged too.
- The training split has about 4 negatives per positive and the validation split about 20. The train metrics are therefore weighted so that negatives count as often as they would at the validation ratio (factor 5.06 on this table, stored in `training_summary.json`). With these weights the train and validation curves are directly comparable. ROC-AUC and balanced accuracy do not depend on the ratio at all, so `train_minus_val_roc_auc` is the cleanest generalisation gap.
- Accuracy at a 0.5 threshold is dominated by negatives at the validation ratio: predicting every pair as negative already gives 95.3 percent. Read PR-AUC, ROC-AUC, balanced accuracy and Recall@5 instead.
- Early stopping watches the validation PR-AUC of each seed (patience 8, at most 40 epochs) and restores the best weights.

## Model

Input per pair: 15 scalar features and a 4-dimensional embedding of the pair main category (for a pair with one Other side, the category of the non-Other side).
All continuous features are standardised with training-split statistics. Missing evidence is set to 0 after standardisation and flagged.

| feature | effect on the score | notes |
|---|---|---|
| image_similarity_max | non-decreasing | largest cosine over all Lost and Found photo pairs |
| has_lost_image | free | |
| log_image_pair_count | non-increasing | log of Lost photos times Found photos. Corrects the bias of taking a maximum over more pairs |
| description_similarity_same_language, description_similarity_cross_language | non-decreasing | description cosine, routed by whether one text is Bangla and the other English |
| has_description | free | |
| log_distance_km | non-increasing | log(1 + km), capped at 70 km |
| log_hours_found_after, log_hours_found_before | non-increasing | log(1 + hours), capped at 120 h |
| both_far | non-increasing | log distance times log hours found after |
| is_direct_claim | free | |
| same_subcategory | non-decreasing | |
| main_category_match | free | |
| item_name_similarity | non-decreasing | Other-category pairs |
| has_item_name | free | |

Network: 64 and 32 tanh units with sign-constrained weights (first-layer weights of the directional features have the sign of their direction, all later weights are non-negative), dropout 0.1 after the first hidden layer, five seeds, ensemble mean of the logits.
Loss: binary cross entropy in which negatives are weighted by the ratio of the validation and training negatives per positive, so the raw probabilities match the validation prior (`--no-prior-match` turns this off, `--pair-weights` adds optional pair-balanced weights). Augmentation (training only): Lost photo drop, small distance and time-gap noise and a small jitter of similarity values.
After training, a Platt calibrator (or an isotonic one when a mode has at least 150 validation positives and it validates better) is fitted per mode (image, no_image, direct_claim) on the validation split. A mode whose logits do not rank positives above negatives on validation uses the global calibrator and a warning is printed.
`thresholds.json` holds `tau_low` (97 percent of validation direct-claim positives pass), `tau_high` (99 percent precision), and `show_floor_image` and `show_floor_no_image` (98 percent of validation positives stay visible). These values come from the validation split of the table you train on. Recompute them whenever the features change.

Why direction constraints, why gated language features and what the audit found are explained with numbers in `reports/decision_log.md`.
The previously documented layout remains available with `--architecture doc_exact --language-mode flag`; the behaviour report flags its direction violations.

## Findings in the table

No row was changed. The audit found:

- The table passes all 38 integrity checks. 474 positive pairs repeat 2 to 9 times, always with a new Lost post and the same Found post. This is by design. Pair-balanced weights did not help and are opt-in.
- The positive rate is not monotone in distance and time because the hard negatives of N02, N03, N06 and N07 (half of all negatives) lie within 0.5 km and 12 h while positives reach 5 km and 48 h.
- Four sub-populations contain only positives: direct claims with a subcategory mismatch (100 rows), direct claims within 0.5 km (194), rows without a Lost photo and descriptions in different languages (83), direct claims with two Lost photos (48). The model design prevents each from becoming a shortcut. Suggested table changes are listed in the decision log.
- Normal-mode rows without a Lost photo cannot be ranked by a direction-constrained model on this table (validation ROC-AUC about 0.43).
- The text columns pass all checks: every description agrees with its language label, none is longer than 60 characters, and item names appear exactly on the Other pairs. The model does not read them.
- The train split has 17 to 22 percent positives per group and the validation and test splits 4 to 5 percent. This is built into whole groups (and is correct), so no re-split was made. It biased the raw probabilities by a factor of 2.6, which the prior matching removes.
- Every missing value follows a rule (item names only on Other pairs, Lost text only on normal rows, Lost image paths only where there is no Lost photo). Details are in `reports/dataset_readiness_report.md`.

Validation scores of the constrained model are lower than those of unconstrained models on this table. The comparison report shows why, and shows that the unconstrained models raise their score for farther and later pairs in 44 to 71 percent of probes.

## Private pair monitoring

Use 5 to 6 private pairs: matching pairs, look-alike pairs of different items (hard negatives) and clearly different pairs (normal negatives).

1. Write a manifest (see `examples/pair_manifest_example.json`). A pair lists images, description, coordinates, time and categories, or carries precomputed `features`.
2. Build the feature file: `python scripts/prepare_pair_monitor.py --manifest private/manifest.json --output private/pair_features.json`. Pairs with images or text need `requirements-optional.txt` and model downloads. The output holds numbers only: no paths, text, coordinates or timestamps.
3. Train with `python scripts/train.py --data mira_net_training_data_final.csv --pair-monitor private/pair_features.json`.

The monitor records 10 stages: `baseline` (initial weights before the first update), `epoch_5` to `epoch_40` in steps of 5, and `final` (early-stopped weights). If training stops before epoch 40, only the reached stages and `final` exist.
Each stage stores per pair the ensemble probability, predicted label (threshold 0.5), actual label and correctness. The summary adds accuracy, mean probability of positive and negative pairs, and the share of positive-above-negative orderings. The final stage also stores calibrated probabilities.
The monitor results are never used for early stopping, model selection, thresholds or calibration. Six pairs are not a statistical evaluation and must not be reported as final accuracy. Keep the manifest, images and feature file private and out of any shared archive.

## Serving

```python
from mira_net.inference import MiraNetPredictor

predictor = MiraNetPredictor.load("outputs/model")
result = predictor.predict_one(record)
print(result["probability"])
```

`predict` returns for each record `probability` (calibrated for its mode), `raw_probability`, `logit` and `calibration_mode`. Pass or fail against `thresholds.json` stays with the backend.
Record fields (see `examples/pair_records_example.json`):

| field | meaning |
|---|---|
| `mode` | `normal` (default) or `direct_claim` |
| `lost_main_category`, `found_main_category` | required, one of the 19 main categories |
| `lost_subcategory`, `found_subcategory` | compared for equality, or give `same_subcategory` |
| image evidence | `image_similarity_matrix` (Lost by Found cosine matrix), or `lost_image_embeddings` with `found_image_embeddings`, or `image_similarity_max` with `lost_image_count` and `found_image_count`. A Lost post without photos has `lost_image_count` 0 |
| `description_similarity` | or `lost_description_embedding` with `found_description_embedding`. Ignored for `direct_claim` |
| `item_name_similarity` | optional, or the two item name embeddings |
| distance | `distance_km`, or `lost_lat`, `lost_lng`, `found_lat`, `found_lng` |
| time | `time_difference_hours` (Found minus Lost), or `lost_timestamp` and `found_timestamp` |
| languages | `lost_description_language` and `found_description_language` (`bn`, `en`, `mixed`), or `lost_description` and `found_description` for detection |

Training and serving use the same feature code. `scripts/export_onnx.py` exports the ensemble network only. Its inputs are the standardised scalars (batch by 15, float32) and the category index (int64) from `FeatureBuilder.transform`, and its output is the ensemble logit. Calibration from `calibration.json` is applied afterwards.

## Tests

`python tests/run_all.py` runs the automated tests:

- engine: finite-difference gradient checks, sign constraints, optimizer
- data and features: validation rules, separator and column handling, weights, parity of the training route and the serving route
- metrics, calibration and thresholds
- pipeline: training history, early stopping, determinism, monitor schedule, behaviour tests, direction probes, reload parity, ONNX parity
- scripts: every command line script end to end
- embeddings: record building and image preparation with stand-in embedders
- static: no comments, no docstrings, plain ASCII English, no unused imports, no undefined names

## Limits

- The DINOv2, e5 and background-removal backends in `mira_net/embeddings.py` were not run during development because they need model downloads. The logic around them is tested with stand-in embedders. Run `scripts/prepare_pair_monitor.py` once on your machine before the first monitored training run.
- Probabilities are calibrated on the validation split of the table used for training. When the feature distributions change, refit the calibrators and thresholds on matching validation data.
