import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold

from .config import CALIBRATION_MODES
from .metrics import log_loss, safe_roc_auc

PROBABILITY_FLOOR = 1e-6
MIN_INFORMATIVE_AUC = 0.55
MIN_PLATT_SCALE = 0.01


def assign_modes(is_direct_claim, has_lost_image):
    is_direct_claim = np.asarray(is_direct_claim, dtype=bool)
    has_lost_image = np.asarray(has_lost_image, dtype=bool)
    return np.where(is_direct_claim, "direct_claim", np.where(has_lost_image, "image", "no_image"))


class PlattCalibrator:
    kind = "platt"

    def __init__(self, scale=1.0, shift=0.0):
        self.scale = float(scale)
        self.shift = float(shift)

    def fit(self, logits, labels):
        logits = np.asarray(logits, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.float64)

        def objective(params):
            z = params[0] * logits + params[1]
            loss = float(np.mean(np.logaddexp(0.0, z) - labels * z))
            gradient = expit(z) - labels
            return loss, np.array([np.mean(gradient * logits), np.mean(gradient)])

        result = minimize(
            objective,
            x0=np.array([1.0, 0.0]),
            jac=True,
            method="L-BFGS-B",
            bounds=[(1e-3, 50.0), (-30.0, 30.0)],
        )
        self.scale = float(result.x[0])
        self.shift = float(result.x[1])
        return self

    def predict(self, logits):
        probabilities = expit(self.scale * np.asarray(logits, dtype=np.float64) + self.shift)
        return np.clip(probabilities, PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)

    def to_dict(self):
        return {"kind": self.kind, "scale": self.scale, "shift": self.shift}

    @classmethod
    def from_dict(cls, data):
        return cls(scale=data["scale"], shift=data["shift"])


class IsotonicCalibrator:
    kind = "isotonic"

    def __init__(self, x=None, y=None):
        self.x = np.asarray([] if x is None else x, dtype=np.float64)
        self.y = np.asarray([] if y is None else y, dtype=np.float64)

    def fit(self, logits, labels):
        logits = np.asarray(logits, dtype=np.float64)
        regressor = IsotonicRegression(y_min=PROBABILITY_FLOOR, y_max=1.0 - PROBABILITY_FLOOR, out_of_bounds="clip")
        regressor.fit(logits, np.asarray(labels, dtype=np.float64))
        grid = np.unique(logits)
        self.x = grid
        self.y = np.asarray(regressor.predict(grid), dtype=np.float64)
        return self

    def predict(self, logits):
        values = np.interp(np.asarray(logits, dtype=np.float64), self.x, self.y)
        return np.clip(values, PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)

    def to_dict(self):
        return {"kind": self.kind, "x": self.x.tolist(), "y": self.y.tolist()}

    @classmethod
    def from_dict(cls, data):
        return cls(x=data["x"], y=data["y"])


def calibrator_from_dict(data):
    if data["kind"] == "platt":
        return PlattCalibrator.from_dict(data)
    if data["kind"] == "isotonic":
        return IsotonicCalibrator.from_dict(data)
    raise ValueError("unknown calibrator kind: " + str(data["kind"]))


def cross_validated_loss(factory, logits, labels, folds=5, seed=0):
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    losses = []
    for train_index, test_index in splitter.split(logits, labels):
        calibrator = factory().fit(logits[train_index], labels[train_index])
        losses.append(log_loss(labels[test_index], calibrator.predict(logits[test_index])))
    return float(np.mean(losses))


class ModeCalibrators:
    def __init__(self, calibrators, info):
        self.calibrators = calibrators
        self.info = info

    @classmethod
    def fit(cls, logits, labels, modes, min_positives=20, isotonic_min_positives=150):
        logits = np.asarray(logits, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.float64)
        modes = np.asarray(modes)
        global_platt = PlattCalibrator().fit(logits, labels)
        calibrators = {}
        info = {}
        for mode in CALIBRATION_MODES:
            selected = modes == mode
            positives = int(labels[selected].sum())
            negatives = int(selected.sum() - positives)
            entry = {"rows": int(selected.sum()), "positives": positives, "negatives": negatives}
            if positives < min_positives or negatives < min_positives:
                calibrators[mode] = global_platt
                entry["kind"] = "platt_global_fallback"
                info[mode] = entry
                continue
            platt = PlattCalibrator().fit(logits[selected], labels[selected])
            auc = safe_roc_auc(labels[selected], logits[selected])
            entry["logit_roc_auc"] = auc
            if auc < MIN_INFORMATIVE_AUC or platt.scale <= MIN_PLATT_SCALE:
                calibrators[mode] = global_platt
                entry["kind"] = "platt_global_fallback"
                entry["reason"] = "the logits do not rank positives above negatives within this mode on the validation split"
                info[mode] = entry
                continue
            chosen = platt
            entry["kind"] = "platt"
            if positives >= isotonic_min_positives:
                platt_loss = cross_validated_loss(PlattCalibrator, logits[selected], labels[selected])
                isotonic_loss = cross_validated_loss(IsotonicCalibrator, logits[selected], labels[selected])
                entry["cv_log_loss_platt"] = platt_loss
                entry["cv_log_loss_isotonic"] = isotonic_loss
                if isotonic_loss < platt_loss:
                    chosen = IsotonicCalibrator().fit(logits[selected], labels[selected])
                    entry["kind"] = "isotonic"
            calibrators[mode] = chosen
            info[mode] = entry
        return cls(calibrators, info)

    def warnings(self):
        messages = []
        for mode, entry in self.info.items():
            if entry.get("kind") == "platt_global_fallback":
                reason = entry.get("reason", "too few validation rows for a separate fit")
                messages.append("mode %s uses the global calibrator: %s" % (mode, reason))
        return messages

    def calibrate(self, logits, modes):
        logits = np.asarray(logits, dtype=np.float64)
        modes = np.asarray(modes)
        output = np.empty(len(logits), dtype=np.float64)
        for mode in CALIBRATION_MODES:
            selected = modes == mode
            if selected.any():
                output[selected] = self.calibrators[mode].predict(logits[selected])
        unknown = ~np.isin(modes, CALIBRATION_MODES)
        if unknown.any():
            raise ValueError("unknown calibration mode")
        return output

    def to_dict(self):
        return {
            "calibrators": {mode: calibrator.to_dict() for mode, calibrator in self.calibrators.items()},
            "info": self.info,
        }

    @classmethod
    def from_dict(cls, data):
        calibrators = {mode: calibrator_from_dict(item) for mode, item in data["calibrators"].items()}
        return cls(calibrators, data.get("info", {}))

    def save(self, path):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def recall_cut(scores, target):
    ordered = np.sort(np.asarray(scores, dtype=np.float64))
    index = int(np.floor((1.0 - target) * len(ordered)))
    return float(ordered[min(index, len(ordered) - 1)])


def precision_cut(scores, labels, target, min_predicted=5):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    cumulative_positive = np.cumsum(sorted_labels)
    counts = np.arange(1, len(scores) + 1, dtype=np.float64)
    precision = cumulative_positive / counts
    last_of_tie = np.append(sorted_scores[1:] != sorted_scores[:-1], True)
    valid = last_of_tie & (precision >= target) & (counts >= min_predicted)
    if not valid.any():
        return None
    return float(sorted_scores[np.flatnonzero(valid)[-1]])


def compute_thresholds(probabilities, labels, modes, low_recall_target=0.97, high_precision_target=0.99, show_recall_target=0.98):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    modes = np.asarray(modes)
    result = {
        "targets": {
            "tau_low_recall": low_recall_target,
            "tau_high_precision": high_precision_target,
            "show_floor_recall": show_recall_target,
        }
    }
    direct = modes == "direct_claim"
    direct_positive = probabilities[direct & (labels == 1)]
    if len(direct_positive) >= 5:
        result["tau_low"] = recall_cut(direct_positive, low_recall_target)
    else:
        result["tau_low"] = None
    if direct.any():
        result["tau_high"] = precision_cut(probabilities[direct], labels[direct], high_precision_target)
    else:
        result["tau_high"] = None
    for mode in ("image", "no_image"):
        selected = (modes == mode) & (labels == 1)
        scores = probabilities[selected]
        result["show_floor_" + mode] = recall_cut(scores, show_recall_target) if len(scores) >= 5 else None
    result["validation_counts"] = {
        mode: {
            "rows": int((modes == mode).sum()),
            "positives": int(((modes == mode) & (labels == 1)).sum()),
        }
        for mode in CALIBRATION_MODES
    }
    return result
