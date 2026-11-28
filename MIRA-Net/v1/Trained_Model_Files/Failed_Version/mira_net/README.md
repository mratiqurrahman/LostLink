
# MIRA-Net v1 — Failed Version

MIRA-Net is a neural network developed for the LostLink project to estimate how likely a Lost post and a Found post describe the same physical item.

This version includes the model implementation, feature processing, training pipeline, calibration, evaluation, behavioural tests, private pair monitoring, serving and ONNX export.

**Status:** Failed Version — Not Selected for Current Development  
**Successor:** MIRA-Net v2

This version did not meet the desired performance requirements for the LostLink project, particularly in positive-class recall and the no-image scenario. It is preserved for reference, reproducibility and comparison with MIRA-Net v2.

This package contains the source code and supporting research files. It does not contain trained model weights.

## Contents

```text
mira_net/
    mira_net/              library code
    scripts/               command line entry points
    tests/                 automated tests
    examples/              example serving records and pair manifests
    reports/               dataset audits and architecture comparisons
    requirements.txt       required packages
    requirements-optional.txt  optional packages for ONNX and image features
```

## Main Scripts

| Script | Purpose |
|---|---|
| `scripts/audit_dataset.py` | Integrity checks, repeated pairs, distance and time analysis, label-pure sub-populations |
| `scripts/compare_architectures.py` | Compares candidate models on the validation split with behavioural probes |
| `scripts/train.py` | Trains the ensemble and generates training, calibration, evaluation and behaviour reports |
| `scripts/evaluate.py` | Evaluates a trained model on a selected split |
| `scripts/prepare_pair_monitor.py` | Builds the private pair feature file used by the training monitor |
| `scripts/predict.py` | Scores records from a JSON file using a trained model |
| `scripts/export_onnx.py` | Exports the trained ensemble to ONNX |

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the automated tests:

```bash
python tests/run_all.py
```

Optional dependencies:

```bash
pip install -r requirements-optional.txt
```

## Quick Start

```bash
python scripts/audit_dataset.py --data mira_net_training_data_final.csv --output-dir reports/dataset_audit

python scripts/compare_architectures.py --data mira_net_training_data_final.csv --output-dir reports/architecture_comparison

python scripts/train.py --data mira_net_training_data_final.csv --output-dir outputs

python scripts/evaluate.py --data mira_net_training_data_final.csv --model-dir outputs/model --split test
```

The table can be tab or comma separated, UTF-8 with or without a byte order mark. The loader detects the separator, removes image path and origin columns if present, and runs 38 integrity checks.

Training stops when an integrity check fails unless `--skip-validation` is used.

The training script does not read the test split. Test evaluation is protected against accidental repeated execution.

## Training Configuration

Useful `train.py` options:

| Parameter | Description |
|---|---|
| `--architecture` | Model architecture selection |
| `--language-mode` | Language feature handling |
| `--both-far` | Distance and time interaction mode |
| `--seeds` | Random seeds for ensemble training |
| `--epochs` | Maximum training epochs |
| `--patience` | Early stopping patience |
| `--learning-rate` | Optimizer learning rate |
| `--no-augment` | Disables training augmentation |
| `--no-prior-match` | Disables prior matching |
| `--pair-weights` | Enables optional pair-balanced weights |
| `--pair-monitor` | Enables private pair monitoring |
| `--export-onnx` | Exports the trained model to ONNX |

## What Training Writes

A training run can generate the following output structure:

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

## Reading the Training Curves

- Every epoch of every seed is logged, including ensemble results.
- Training curves show accuracy, log loss, PR-AUC, ROC-AUC, balanced accuracy and Brier score.
- The generalization plot shows the ROC-AUC gap and log-loss gap.
- Training metrics are calculated on the full training split in evaluation mode.
- Early stopping monitors validation PR-AUC.
- The best model weights are restored after early stopping.

Accuracy at a 0.5 threshold can be dominated by negative examples. PR-AUC, ROC-AUC, balanced accuracy and Recall@5 should also be considered.

## Model Architecture

The model receives scalar features and a low-dimensional embedding of the main item category.

Continuous features are standardized using training-split statistics. Missing evidence is handled separately and flagged.

| Feature | Effect on Score | Description |
|---|---|---|
| `image_similarity_max` | Non-decreasing | Largest cosine similarity over Lost and Found photo pairs |
| `has_lost_image` | Free | Indicates Lost-side image availability |
| `log_image_pair_count` | Non-increasing | Corrects bias from comparing more image pairs |
| `description_similarity_same_language` | Non-decreasing | Same-language description similarity |
| `description_similarity_cross_language` | Non-decreasing | Cross-language description similarity |
| `has_description` | Free | Indicates description availability |
| `log_distance_km` | Non-increasing | Log-transformed geographic distance |
| `log_hours_found_after` | Non-increasing | Time difference when Found occurs after Lost |
| `log_hours_found_before` | Non-increasing | Time difference when Found occurs before Lost |
| `both_far` | Non-increasing | Combined distance and time evidence |
| `is_direct_claim` | Free | Indicates direct-claim mode |
| `same_subcategory` | Non-decreasing | Subcategory match |
| `main_category_match` | Free | Main-category match |
| `item_name_similarity` | Non-decreasing | Item-name similarity for Other-category pairs |
| `has_item_name` | Free | Indicates item-name availability |

Network architecture:

- Hidden layers: 64 and 32 units
- Activation: Tanh
- Dropout: 0.1
- Ensemble: Five random seeds
- Output: Ensemble mean of logits

## Calibration

After training, a calibration model is fitted for supported operating modes:

- Image
- No-image
- Direct claim

Platt calibration is used, with isotonic calibration considered when sufficient validation positives are available and it performs better.

Calibration and thresholds are derived from the validation split.

## Evaluation Findings

The evaluation and audit reports are preserved under `reports/`.

The documented findings include:

- Dataset integrity checks.
- Repeated pair analysis.
- Distance and time distribution analysis.
- Feature-group ablation.
- Model architecture comparisons.
- Language-related analysis.
- Missing-value and masked-feature analysis.
- Behavioural consistency checks.

The model demonstrated limitations in certain evaluation scenarios. In particular, normal-mode pairs without a Lost-side image were difficult to rank effectively.

Validation comparisons also showed limitations in the constrained model's performance relative to unconstrained alternatives.

These findings contributed to the decision to develop MIRA-Net v2 separately.

## Private Pair Monitoring

Private pair monitoring can be performed using matching pairs, hard negatives and clearly different pairs.

The monitoring pipeline supports:

1. Creating a private pair manifest.
2. Generating pair features.
3. Monitoring model predictions across training stages.
4. Recording probability and classification results.

Private manifests, images, paths and identifying information must not be included in public repositories.

## Serving

Example inference:

```python
from mira_net.inference import MiraNetPredictor

predictor = MiraNetPredictor.load("outputs/model")
result = predictor.predict_one(record)

print(result["probability"])
```

The prediction result includes:

- `probability`
- `raw_probability`
- `logit`
- `calibration_mode`

The backend is responsible for applying the relevant decision policy.

## ONNX Export

The ensemble network can be exported using:

```bash
python scripts/export_onnx.py
```

The ONNX export contains the ensemble network. Calibration is applied separately.

## Tests

Run the automated tests:

```bash
python tests/run_all.py
```

The test suite covers:

- Engine and gradient checks.
- Data validation and feature processing.
- Metrics, calibration and thresholds.
- Training pipeline and early stopping.
- Behavioural checks.
- Model reload consistency.
- ONNX parity.
- Command-line scripts.
- Embedding preparation.

## Limitations

- Some image and text embedding backends require external model downloads.
- Model probabilities depend on the validation data used for calibration.
- Changes in feature distributions require appropriate recalibration.
- The model's limitations in certain scenarios prevent it from being selected for the current LostLink development version.

## Version History

| Version | Status | Description |
|---|---|---|
| MIRA-Net v1 | Failed / Frozen | Previous implementation, retained for reference |
| MIRA-Net v2 | Active Development | New development version addressing v1 limitations |

## Important Notice

MIRA-Net v1 is retained as a historical version of the LostLink project.

Its source code and supporting files are preserved for reference and comparison. It is not the selected model for current development.

**Current Development Version: MIRA-Net v2**
