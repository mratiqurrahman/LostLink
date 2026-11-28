import json
import os

from .calibration import ModeCalibrators, assign_modes
from .features import FeatureBuilder, raw_from_records
from .metrics import sigmoid
from .model import EnsembleModel

BUILDER_FILE = "feature_builder.json"
CALIBRATION_FILE = "calibration.json"
THRESHOLDS_FILE = "thresholds.json"
CONFIG_FILE = "train_config.json"


def save_model_directory(directory, model, builder, calibrators, thresholds, config):
    os.makedirs(directory, exist_ok=True)
    model.save(directory)
    builder.save(os.path.join(directory, BUILDER_FILE))
    calibrators.save(os.path.join(directory, CALIBRATION_FILE))
    with open(os.path.join(directory, THRESHOLDS_FILE), "w", encoding="utf-8") as handle:
        json.dump(thresholds, handle, indent=2)
    config.save(os.path.join(directory, CONFIG_FILE))


class MiraNetPredictor:
    def __init__(self, model, builder, calibrators, thresholds):
        self.model = model
        self.builder = builder
        self.calibrators = calibrators
        self.thresholds = thresholds

    @classmethod
    def load(cls, directory):
        model = EnsembleModel.load(directory)
        builder = FeatureBuilder.load(os.path.join(directory, BUILDER_FILE))
        calibrators = ModeCalibrators.load(os.path.join(directory, CALIBRATION_FILE))
        with open(os.path.join(directory, THRESHOLDS_FILE), "r", encoding="utf-8") as handle:
            thresholds = json.load(handle)
        return cls(model, builder, calibrators, thresholds)

    def predict(self, records):
        if len(records) == 0:
            return []
        raw = raw_from_records(records)
        scalars, categories = self.builder.transform(raw)
        logits = self.model.predict_logits(scalars, categories)
        modes = assign_modes(raw.is_direct_claim, raw.lost_image_count > 0)
        calibrated = self.calibrators.calibrate(logits, modes)
        raw_probability = sigmoid(logits)
        return [
            {
                "probability": float(calibrated[index]),
                "raw_probability": float(raw_probability[index]),
                "logit": float(logits[index]),
                "calibration_mode": str(modes[index]),
            }
            for index in range(len(records))
        ]

    def predict_one(self, record):
        return self.predict([record])[0]
