import json
import os

import numpy as np
import pandas as pd

from .calibration import assign_modes
from .features import raw_from_records
from .metrics import sigmoid
from .plots import plot_monitor

PAIR_KINDS = ("positive", "hard_negative", "normal_negative")
MONITOR_NOTE = (
    "Preliminary pair monitoring only. These results come from a very small set of private pairs. "
    "They are not a statistical evaluation and must not be reported as final accuracy. "
    "They are never used for early stopping, model selection, threshold selection or calibration."
)


def validate_pairs(pairs):
    if not pairs:
        raise ValueError("the pair file contains no pairs")
    names = [pair["name"] for pair in pairs]
    if len(set(names)) != len(names):
        raise ValueError("pair names must be unique")
    for pair in pairs:
        if pair["kind"] not in PAIR_KINDS:
            raise ValueError("pair kind must be one of: " + ", ".join(PAIR_KINDS))
        expected = 1 if pair["kind"] == "positive" else 0
        if int(pair["label"]) != expected:
            raise ValueError("label does not match kind for pair " + str(pair["name"]))
    labels = {int(pair["label"]) for pair in pairs}
    if labels != {0, 1}:
        raise ValueError("the pair file needs at least one positive and one negative pair")


def validate_records(pairs):
    for pair in pairs:
        record = pair.get("record")
        if not isinstance(record, dict):
            raise ValueError("pair %s has no record" % pair["name"])
        has_categories = "lost_main_category" in record and "found_main_category" in record
        has_distance = "distance_km" in record or all(key in record for key in ("lost_lat", "lost_lng", "found_lat", "found_lng"))
        has_time = "time_difference_hours" in record or all(key in record for key in ("lost_timestamp", "found_timestamp"))
        if not (has_categories and has_distance and has_time):
            raise ValueError("pair %s needs both main categories, a distance and a time difference" % pair["name"])


def load_pair_file(path):
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    pairs = payload["pairs"]
    validate_pairs(pairs)
    validate_records(pairs)
    return pairs


def ordering_accuracy(labels, probabilities):
    positives = probabilities[labels == 1]
    negatives = probabilities[labels == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    greater = (positives[:, None] > negatives[None, :]).mean()
    ties = (positives[:, None] == negatives[None, :]).mean()
    return float(greater + 0.5 * ties)


class PairMonitor:
    def __init__(self, pairs, builder):
        validate_pairs(pairs)
        validate_records(pairs)
        self.names = [pair["name"] for pair in pairs]
        self.kinds = [pair["kind"] for pair in pairs]
        self.labels = np.array([int(pair["label"]) for pair in pairs], dtype=np.int64)
        raw = raw_from_records([pair["record"] for pair in pairs])
        self.scalars, self.categories = builder.transform(raw)
        self.modes = assign_modes(raw.is_direct_claim, raw.lost_image_count > 0)
        self.rows = []
        self.stage_logits = {}
        self.stage_order = []

    @classmethod
    def from_file(cls, path, builder):
        return cls(load_pair_file(path), builder)

    def record(self, stage, epoch, model):
        logits = np.asarray(model.predict_logits(self.scalars, self.categories), dtype=np.float64)
        probabilities = sigmoid(logits)
        self.rows = [row for row in self.rows if row["stage"] != stage]
        if stage not in self.stage_order:
            self.stage_order.append(stage)
        self.stage_logits[stage] = logits
        for index, name in enumerate(self.names):
            predicted = int(probabilities[index] >= 0.5)
            self.rows.append({
                "stage": stage,
                "epoch": int(epoch),
                "pair_name": name,
                "kind": self.kinds[index],
                "actual_label": int(self.labels[index]),
                "calibration_mode": str(self.modes[index]),
                "logit": float(logits[index]),
                "probability_raw": float(probabilities[index]),
                "predicted_label": predicted,
                "correct": bool(predicted == self.labels[index]),
            })

    def results_frame(self, calibrators=None):
        frame = pd.DataFrame(self.rows)
        frame["probability_calibrated"] = np.nan
        frame["predicted_label_calibrated"] = np.nan
        if calibrators is not None and "final" in self.stage_logits:
            calibrated = calibrators.calibrate(self.stage_logits["final"], self.modes)
            selected = frame["stage"] == "final"
            order = {name: index for index, name in enumerate(self.names)}
            positions = frame.loc[selected, "pair_name"].map(order).to_numpy()
            frame.loc[selected, "probability_calibrated"] = calibrated[positions]
            frame.loc[selected, "predicted_label_calibrated"] = (calibrated[positions] >= 0.5).astype(int)
        return frame

    def summary_frame(self):
        frame = pd.DataFrame(self.rows)
        rows = []
        for stage in self.stage_order:
            part = frame[frame["stage"] == stage]
            labels = part["actual_label"].to_numpy()
            probabilities = part["probability_raw"].to_numpy()
            positive = part["actual_label"] == 1
            negative = ~positive
            hard = part["kind"] == "hard_negative"
            normal = part["kind"] == "normal_negative"
            rows.append({
                "stage": stage,
                "epoch": int(part["epoch"].iloc[0]),
                "pairs": int(len(part)),
                "correct_pairs": int(part["correct"].sum()),
                "accuracy": float(part["correct"].mean()),
                "positive_pairs": int(positive.sum()),
                "positives_correct": int(part.loc[positive, "correct"].sum()),
                "negative_pairs": int(negative.sum()),
                "negatives_correct": int(part.loc[negative, "correct"].sum()),
                "mean_probability_positive": float(probabilities[positive.to_numpy()].mean()),
                "mean_probability_negative": float(probabilities[negative.to_numpy()].mean()),
                "mean_probability_hard_negative": float(part.loc[hard, "probability_raw"].mean()) if hard.any() else float("nan"),
                "mean_probability_normal_negative": float(part.loc[normal, "probability_raw"].mean()) if normal.any() else float("nan"),
                "probability_gap": float(probabilities[positive.to_numpy()].mean() - probabilities[negative.to_numpy()].mean()),
                "ordering_accuracy": ordering_accuracy(labels, probabilities),
            })
        return pd.DataFrame(rows)

    def finalize(self, directory, calibrators=None):
        os.makedirs(directory, exist_ok=True)
        results = self.results_frame(calibrators)
        summary = self.summary_frame()
        results.to_csv(os.path.join(directory, "stage_results.csv"), index=False)
        summary.to_csv(os.path.join(directory, "stage_summary.csv"), index=False)
        with open(os.path.join(directory, "monitoring_note.txt"), "w", encoding="utf-8") as handle:
            handle.write(MONITOR_NOTE + "\n")
        with open(os.path.join(directory, "summary.json"), "w", encoding="utf-8") as handle:
            json.dump({"note": MONITOR_NOTE, "stages": summary.to_dict(orient="records")}, handle, indent=2)
        plot_path = plot_monitor(summary, results, directory)
        return {"results": results, "summary": summary, "plot": plot_path}
