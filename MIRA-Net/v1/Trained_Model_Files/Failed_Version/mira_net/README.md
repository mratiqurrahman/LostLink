MIRA-Net v1 — Failed Version

Overview

MIRA-Net v1 is an AI-based candidate-matching model developed for the LostLink project. It estimates the relevance of Lost–Found item pairs to support the identification of potentially matching items.

This version was evaluated but did not achieve the desired performance requirements for the project. It is therefore retained as a failed version for reference, reproducibility, and comparison with subsequent model development.

Status: Failed Version — Not Selected for Current Development
Successor: MIRA-Net v2

Project Structure

mira_net/
├── mira_net/                 # Core model implementation
├── scripts/                  # Training and inference scripts
├── tests/                    # Automated tests
├── examples/                 # Example input records
├── reports/                  # Evaluation and audit reports
├── requirements.txt
├── requirements-optional.txt
└── README.md

Main Components

Model Architecture: Neural network architecture and feature processing.

Training Pipeline: Model training, optimization, and ensemble generation.

Inference: Prediction and candidate-pair scoring.

Calibration: Probability calibration for supported operating modes.

Evaluation: Classification, ranking, and model-performance evaluation.

Behavior Tests: Model behavior and directional consistency checks.

ONNX Export: Optional model export and verification.

Installation

Install the required dependencies:

pip install -r requirements.txt

Run the automated tests:

python tests/run_all.py

Optional dependencies:

pip install -r requirements-optional.txt

Training

The training script is:

python scripts/train.py --data mira_net_training_data_final.csv --output-dir outputs

Evaluation

Evaluate the trained model:

python scripts/evaluate.py --data mira_net_training_data_final.csv --model-dir outputs/model --split test

The test evaluation is protected against accidental repeated execution.

Model Outputs

The training pipeline can generate:

Ensemble model parameters

Model configuration

Calibration parameters

Training history

Accuracy and loss curves

Validation reports

Evaluation metrics

Behavior reports

Important Notice

This source-code package does not contain trained model weights. The dataset and trained model artifacts must be provided separately where required.

MIRA-Net v1 is preserved as a historical development version. Its limitations motivated further development in MIRA-Net v2.

Future Development

MIRA-Net v2 is maintained separately from this version. Changes to v2 do not modify the original v1 implementation or its historical evaluation artifacts.
