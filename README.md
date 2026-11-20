**# MIRA-Net**

MIRA-Net is a small neural network that estimates whether a Lost post and a Found post refer to the same physical item.

This repository contains the model implementation and supporting tools for data validation, feature extraction, training, calibration, evaluation, behaviour testing, private pair monitoring, prediction and ONNX export.

No trained weights are included. The training pipeline is designed to run on a laptop CPU. The core requirements are NumPy, pandas, SciPy, scikit-learn and matplotlib.

**## Contents**

```text
mira_net/                   library code
scripts/                    command line entry points
tests/                      automated tests (python tests/run_all.py)
examples/                   example serving records
reports/                    dataset audit, architecture comparison and decision log
requirements.txt            required packages
requirements-optional.txt   optional packages for ONNX and image/text features
```

| script | purpose |
|---|---|
| `scripts/audit_dataset.py` | Checks data integrity, repeated pairs, distance and time distributions, and label-pure sub-populations |
| `scripts/compare_architectures.py` | Compares candidate models on the validation split using performance metrics and behavioural tests |
| `scripts/train.py` | Trains the ensemble and saves model weights, training curves, calibration data, evaluation results and behaviour reports |
| `scripts/evaluate.py` | Evaluates a trained model on a selected data split |
| `scripts/prepare_pair_monitor.py` | Extracts features from private image and text pairs for training-time monitoring |
| `scripts/predict.py` | Generates matching scores from records stored in a JSON file |
| `scripts/export_onnx.py` | Exports the trained ensemble to ONNX and checks its output against the NumPy implementation |

**## Install**

```bash
pip install -r requirements.txt

python tests/run_all.py
```

For ONNX checks and the image and text embedding components, install the optional dependencies:

```bash
pip install -r requirements-optional.txt
```

**## Quick start**

Run the following commands from the project root directory:

```bash
python scripts/audit_dataset.py --data mira_net_training_data.csv --output-dir reports/dataset_audit

python scripts/compare_architectures.py --data mira_net_training_data.csv --output-dir reports/architecture_comparison

python scripts/train.py --data mira_net_training_data.csv --output-dir outputs

python scripts/evaluate.py --data mira_net_training_data.csv --model-dir outputs/model --split test
```

The input table can use either comma or tab separators and must be UTF-8 encoded, with or without a byte order mark. The loader detects the separator and removes image path and origin columns if they are present.

Before training, the dataset goes through 33 integrity checks. Training stops if any check fails. The `--skip-validation` option can bypass these checks.

The training script does not read the test split. When `evaluate.py` is run with `--split test`, it creates a lock file beside the model to prevent accidental repeated evaluation. Use `--allow-repeat` to override this restriction.

Some available training options:

- `--architecture monotone|gelu_mlp|doc_exact`
- `--language-mode gated|flag`
- `--both-far doc|abs|off`
- `--seeds 11,23,37,41,53`
- `--epochs 40`
- `--patience 8`
- `--learning-rate 0.005`
- `--no-augment`
- `--no-pair-weights`
- `--pair-monitor FILE`
- `--export-onnx`

**## Training outputs**

A normal training run creates the following directory structure:

```text
outputs/
    training_log.txt
    data_validation.json

    training/
        seed_history.csv
        ensemble_history.csv
        training_summary.json
        accuracy_curve.png
        loss_curve.png
        validation_pr_auc_curve.png
        generalization_curve.png
        training_overview.png

    model/
        ensemble_weights.npz
        network_spec.json
        feature_builder.json
        calibration.json
        thresholds.json
        train_config.json
        mira_net.onnx              (when --export-onnx is used)

    evaluation/
        validation_report.json
        validation_scenarios.csv
        validation_predictions.csv
        reliability.png
        scenario_scores.png

    behavior/
        behavior_report.json
        behavior_sweeps.png

    pair_monitor/
        stage_results.csv
        stage_summary.csv
        summary.json
        monitoring_note.txt
        pair_monitor_curve.png
```

**Understanding the training curves**

- The training history records every epoch for each seed, along with the ensemble results. The curves include accuracy, log loss, PR-AUC, ROC-AUC, balanced accuracy and Brier score.
- Training metrics are calculated on the complete training split in evaluation mode, without dropout or augmentation. The running training loss with dropout and augmentation is also recorded.
- The positive-to-negative ratio differs between the training and validation splits. The training split has approximately one positive pair for every four negative pairs, while validation has approximately one positive for every twenty negative pairs. This affects metrics such as accuracy, log loss and PR-AUC.
- ROC-AUC and balanced accuracy are less affected by class distribution. The `train_minus_val_roc_auc` value is used to examine the generalisation gap.
- Early stopping monitors validation PR-AUC for each seed. Training can run for up to 40 epochs with a patience of 8, and the best weights are restored.

**## Model**

Each pair is represented by 15 scalar features and a 4-dimensional embedding of its main category. If one side belongs to the Other category, the category of the other side is used.

Continuous features are standardised using statistics from the training split. Missing values are set to zero after standardisation and are identified through separate missing-value indicators.

| feature | effect on the score | notes |
|---|---|---|
| `image_similarity_max` | non-decreasing | Highest cosine similarity across all Lost and Found photo pairs |
| `has_lost_image` | free | Indicates whether the Lost post contains an image |
| `log_image_pair_count` | non-increasing | Log of Lost photo count multiplied by Found photo count |
| `description_similarity_same_language` | non-decreasing | Description similarity when both descriptions use the same language |
| `description_similarity_cross_language` | non-decreasing | Description similarity when one description is Bangla and the other is English |
| `has_description` | free | Indicates whether description evidence is available |
| `log_distance_km` | non-increasing | Log of distance in kilometres, capped at 70 km |
| `log_hours_found_after` | non-increasing | Log of the time difference when Found is later than Lost, capped at 120 hours |
| `log_hours_found_before` | non-increasing | Log of the time difference when Found is earlier than Lost, capped at 120 hours |
| `both_far` | non-increasing | Product of log distance and log time difference |
| `is_direct_claim` | free | Indicates a direct claim |
| `same_subcategory` | non-decreasing | Indicates whether the subcategories match |
| `main_category_match` | free | Indicates whether the main categories match |
| `item_name_similarity` | non-decreasing | Item-name similarity for Other-category pairs |
| `has_item_name` | free | Indicates whether item-name evidence is available |

**Network architecture**

The network contains two hidden layers with 64 and 32 tanh units. Directional features use sign-constrained weights in the first layer, while the later layers use non-negative weights. Dropout of 0.1 is applied after the first hidden layer.

The ensemble is trained using five random seeds. Its final score is calculated from the mean of the member logits.

**Training configuration**

- Loss: Binary cross-entropy with pair-balanced weights.
- Optimisation: Adam-based training.
- Augmentation: Lost-image dropout, small distance and time-gap noise, and similarity-value jitter.
- Early stopping: Validation PR-AUC with a maximum of 40 epochs and patience of 8.

**Calibration and thresholds**

After training, probability calibration is performed separately for the image, no-image and direct-claim modes.

Platt scaling is used by default. Isotonic calibration is considered when a mode has at least 150 positive validation examples and performs better than Platt scaling. If a mode cannot rank positive examples above negative examples on the validation split, the global calibrator is used and a warning is printed.

The `thresholds.json` file contains:

- `tau_low`: a lower threshold selected so that approximately 97% of validation direct-claim positives pass.
- `tau_high`: a threshold selected to achieve 99% precision on validation data.
- `show_floor_image`: a visibility threshold designed to keep approximately 98% of validation positives visible when image evidence is available.
- `show_floor_no_image`: the corresponding threshold when image evidence is unavailable.

These values depend on the validation data used during training. They should be recalculated when the feature set or data distribution changes.

Further details about the architecture decisions, language handling and dataset analysis are available in `reports/decision_log.md`.

The earlier model configuration can also be selected with `--architecture doc_exact --language-mode flag`. Its direction violations are reported by the behaviour tests.

**## Dataset findings**

The dataset audit did not modify any rows. It reported the following findings:

- All rows passed the integrity checks.
- A total of 474 positive pairs appeared between 2 and 9 times. Each repetition had a new Lost post but the same Found post. Training weights each physical pair equally to reduce the effect of repeated pairs.
- The positive rate does not consistently decrease with distance or time. Several hard-negative groups (N02, N03, N06 and N07) account for half of the negative examples and are located within 0.5 km and 12 hours, while some positive pairs extend to 5 km and 48 hours.
- Four sub-populations contain only positive examples: direct claims with a subcategory mismatch (100 rows), direct claims within 0.5 km (194 rows), pairs without a Lost photo and with descriptions in different languages (83 rows), and direct claims with two Lost photos (48 rows).
- Normal-mode pairs without a Lost photo are difficult to rank with the direction-constrained model on this dataset. The validation ROC-AUC is approximately 0.43.
- The Bangla characters in the text columns were not preserved correctly. As a result, the model cannot use the original Bangla text directly.

On this dataset, the constrained model has lower validation scores than some unconstrained alternatives. However, the architecture comparison also shows that the unconstrained models increase their scores for farther and later pairs in 43% to 70% of the behavioural probes.

The detailed comparisons and suggested dataset changes are documented in `reports/decision_log.md`.

**## Private pair monitoring**

Private pair monitoring provides a way to observe how the model behaves on a small set of manually selected examples during training.

A useful monitoring set contains around 5 to 6 pairs, including:

- Matching pairs representing the same physical item.
- Similar-looking items that are actually different (hard negatives).
- Clearly different items (normal negatives).

**Preparing the monitoring data**

1. Create a private manifest containing the selected pairs. Each pair can include image information, descriptions, coordinates, timestamps and categories, or precomputed `features`.
2. Generate the feature file:

```bash
python scripts/prepare_pair_monitor.py --manifest private/manifest.json --output private/pair_features.json
```

3. Start training with the monitoring file:

```bash
python scripts/train.py --data mira_net_training_data.csv --pair-monitor private/pair_features.json
```

The optional pretrained embedding models are needed only when the manifest contains raw images, descriptions or item names that must be converted into similarity features. Pairs with precomputed `features` do not need those embedding models.

The generated feature file contains numerical features only. It does not store image paths, descriptions, coordinates or timestamps.

**Monitoring stages**

The monitor records up to 10 training stages:

- `baseline`: initial model weights before the first update.
- `epoch_5` through `epoch_40`: checkpoints recorded at intervals of five epochs.
- `final`: the weights restored after early stopping.

If training stops before epoch 40, only the stages reached during training and the final stage are available.

For each pair, the monitor records the ensemble probability, predicted label using a 0.5 threshold, actual label and prediction correctness. The summary includes accuracy, mean probabilities for positive and negative pairs, and the proportion of positive-above-negative pair orderings. The final stage also includes calibrated probabilities.

Monitoring results do not affect early stopping, model selection, calibration or threshold selection. A small set of private pairs is useful for observing model behaviour, but it is not a statistical evaluation and should not be presented as final model accuracy.

Keep the manifest, original images and generated private feature file outside the public repository and any shared archive.

**## Serving**

A trained model can be loaded through `MiraNetPredictor`:

```python
from mira_net.inference import MiraNetPredictor

predictor = MiraNetPredictor.load("outputs/model")

result = predictor.predict_one(record)

print(result["probability"])
```

The prediction result contains:

- `probability`: calibrated probability for the corresponding mode.
- `raw_probability`: probability before calibration.
- `logit`: raw model logit.
- `calibration_mode`: calibration mode used for the prediction.

The final pass/fail decision is handled by the backend using the thresholds stored in `thresholds.json`.

**Input record fields**

See `examples/pair_records_example.json` for a sample record.

| field | meaning |
|---|---|
| `mode` | `normal` by default, or `direct_claim` |
| `lost_main_category`, `found_main_category` | Required main categories; one of the 19 supported categories |
| `lost_subcategory`, `found_subcategory` | Subcategories compared for equality, or provide `same_subcategory` |
| image evidence | `image_similarity_matrix`, `lost_image_embeddings` with `found_image_embeddings`, or `image_similarity_max` with `lost_image_count` and `found_image_count` |
| `description_similarity` | Description similarity, or provide `lost_description_embedding` and `found_description_embedding`. Ignored for `direct_claim` |
| `item_name_similarity` | Optional item-name similarity, or the corresponding item-name embeddings |
| distance | `distance_km`, or the Lost and Found latitude/longitude fields |
| time | `time_difference_hours` (Found minus Lost), or `lost_timestamp` and `found_timestamp` |
| languages | `lost_description_language` and `found_description_language` (`bn`, `en`, `mixed`), or the original descriptions for language detection |

A Lost post without photos should use `lost_image_count` equal to 0.

Training and serving use the same feature-building implementation.

**ONNX export**

The script `scripts/export_onnx.py` exports the ensemble network to ONNX and checks its output against the NumPy forward pass.

The ONNX model receives standardised scalar features (batch size by 15, `float32`) and the category index (`int64`) generated by `FeatureBuilder.transform`. It returns the ensemble logit. Probability calibration is applied separately using `calibration.json`.

**## Tests**

Run the automated test suite with:

```bash
python tests/run_all.py
```

The tests cover the following areas:

- **Engine:** finite-difference gradient checks, sign constraints and optimiser behaviour.
- **Data and features:** validation rules, separator and column handling, sample weights, and consistency between training and serving feature generation.
- **Metrics and calibration:** evaluation metrics, probability calibration and threshold selection.
- **Training pipeline:** training history, early stopping, determinism, monitoring schedule, behaviour tests, direction probes and model reload consistency.
- **ONNX:** output consistency between the NumPy and ONNX implementations.
- **Scripts:** end-to-end checks for the command-line scripts.
- **Embeddings:** record building and image preparation using stand-in embedders.
- **Static checks:** source formatting and basic code-quality checks.

Passing the automated tests confirms that the tested code paths work as expected. It does not, by itself, establish real-world matching performance.

**## Implementation notes**

The main MIRA-Net training pipeline uses the numerical features already available in the input table. It does not load or train the DINOv2, e5 or background-removal models.

These pretrained models are used separately when raw images or text need to be converted into similarity features. For example, `scripts/prepare_pair_monitor.py` uses DINOv2 for image embeddings, e5 for text embeddings and `rembg` for image background removal when the private manifest contains the corresponding raw data. The resulting features are then passed to the monitoring pipeline. If the manifest already contains precomputed `features`, these embedding models are not required.

The embedding components use the pretrained models for feature extraction; MIRA-Net does not fine-tune them. The automated tests use stand-in embedders to check the integration and feature-building logic. The actual pretrained embedding pipeline still needs to be tested with the required models installed.

Probability calibration and decision thresholds are based on the validation split used during training. If the input features or data distribution change, the model should be recalibrated using a suitable validation dataset.
