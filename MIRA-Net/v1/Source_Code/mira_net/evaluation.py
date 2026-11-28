import numpy as np
import pandas as pd

from .calibration import assign_modes
from .config import CALIBRATION_MODES, MODE_NORMAL
from .data import LABEL_COLUMN
from .features import raw_from_table
from .metrics import classification_report, ranking_metrics, sigmoid


def predict_table(model, builder, calibrators, table):
    raw = raw_from_table(table)
    scalars, categories = builder.transform(raw)
    logits = model.predict_logits(scalars, categories)
    modes = assign_modes(raw.is_direct_claim, raw.lost_image_count > 0)
    raw_probability = sigmoid(logits)
    calibrated = calibrators.calibrate(logits, modes) if calibrators is not None else raw_probability
    frame = pd.DataFrame({
        "pair_id": table["pair_id"].to_numpy(),
        "lost_post_id": table["lost_post_id"].to_numpy(),
        "found_post_id": table["found_post_id"].to_numpy(),
        "mode": table["mode"].to_numpy(),
        "calibration_mode": modes,
        "scenario_tag": table["scenario_tag"].to_numpy(),
        "label": table[LABEL_COLUMN].to_numpy(dtype=np.int64),
        "logit": logits,
        "probability_raw": raw_probability,
        "probability_calibrated": calibrated,
    })
    if "difficulty" in table.columns:
        frame["difficulty"] = table["difficulty"].to_numpy()
    return frame


def scenario_table(frame, thresholds=None):
    rows = []
    for tag, part in frame.groupby("scenario_tag", sort=True):
        probabilities = part["probability_calibrated"].to_numpy()
        row = {
            "scenario_tag": tag,
            "rows": int(len(part)),
            "label_share": float(part["label"].mean()),
            "mean_probability": float(probabilities.mean()),
            "median_probability": float(np.median(probabilities)),
            "p10_probability": float(np.quantile(probabilities, 0.10)),
            "p90_probability": float(np.quantile(probabilities, 0.90)),
            "share_at_or_above_0_5": float(np.mean(probabilities >= 0.5)),
        }
        if thresholds:
            modes = part["calibration_mode"].to_numpy()
            floors = np.array([thresholds.get("show_floor_" + mode) if mode in ("image", "no_image") else None for mode in modes], dtype=object)
            if all(value is not None for value in floors):
                row["share_at_or_above_show_floor"] = float(np.mean(probabilities >= floors.astype(float)))
            if thresholds.get("tau_low") is not None and (modes == "direct_claim").all():
                row["share_at_or_above_tau_low"] = float(np.mean(probabilities >= thresholds["tau_low"]))
            if thresholds.get("tau_high") is not None and (modes == "direct_claim").all():
                row["share_at_or_above_tau_high"] = float(np.mean(probabilities >= thresholds["tau_high"]))
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_predictions(frame, thresholds=None):
    labels = frame["label"].to_numpy()
    result = {
        "overall_raw": classification_report(labels, frame["probability_raw"].to_numpy()),
        "overall_calibrated": classification_report(labels, frame["probability_calibrated"].to_numpy()),
        "by_calibration_mode": {},
    }
    for mode in CALIBRATION_MODES:
        part = frame[frame["calibration_mode"] == mode]
        if len(part) and part["label"].sum() > 0:
            result["by_calibration_mode"][mode] = classification_report(
                part["label"].to_numpy(), part["probability_calibrated"].to_numpy()
            )
    normal = frame[frame["mode"] == MODE_NORMAL]
    result["ranking_normal_mode"] = ranking_metrics(
        normal["lost_post_id"].to_numpy(), normal["label"].to_numpy(), normal["probability_calibrated"].to_numpy(), k=5
    )
    result["ranking_normal_mode_raw"] = ranking_metrics(
        normal["lost_post_id"].to_numpy(), normal["label"].to_numpy(), normal["probability_raw"].to_numpy(), k=5
    )
    if thresholds:
        direct = frame[frame["mode"] != MODE_NORMAL]
        if len(direct) and thresholds.get("tau_low") is not None:
            positives = direct[direct["label"] == 1]["probability_calibrated"].to_numpy()
            negatives = direct[direct["label"] == 0]["probability_calibrated"].to_numpy()
            result["direct_claim_thresholds"] = {
                "tau_low": thresholds["tau_low"],
                "tau_high": thresholds.get("tau_high"),
                "positives_passing_tau_low": float(np.mean(positives >= thresholds["tau_low"])) if len(positives) else float("nan"),
                "negatives_passing_tau_low": float(np.mean(negatives >= thresholds["tau_low"])) if len(negatives) else float("nan"),
                "positives_at_or_above_tau_high": (
                    float(np.mean(positives >= thresholds["tau_high"])) if thresholds.get("tau_high") is not None and len(positives) else None
                ),
                "negatives_at_or_above_tau_high": (
                    float(np.mean(negatives >= thresholds["tau_high"])) if thresholds.get("tau_high") is not None and len(negatives) else None
                ),
            }
    result["scenarios"] = scenario_table(frame, thresholds)
    return result
