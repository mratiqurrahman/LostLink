import numpy as np
import pandas as pd

from .calibration import assign_modes
from .config import CALIBRATION_MODES, MODE_NORMAL
from .data import LABEL_COLUMN
from .features import raw_from_table
from .metrics import classification_report, ranking_metrics, safe_pr_auc, safe_roc_auc, sigmoid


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
        "lost_physical_item_id": table["lost_physical_item_id"].to_numpy(),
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


def bootstrap_intervals(frame, units, repeats=200, seed=0, level=0.95):
    units = np.asarray(units)
    order = np.argsort(units, kind="mergesort")
    sorted_units = units[order]
    edges = np.flatnonzero(np.concatenate([[True], sorted_units[1:] != sorted_units[:-1], [True]]))
    members = [order[edges[position]:edges[position + 1]] for position in range(len(edges) - 1)]
    labels = frame["label"].to_numpy()
    scores = frame["probability_calibrated"].to_numpy()
    normal = (frame["mode"] == MODE_NORMAL).to_numpy()
    post_codes = pd.factorize(frame["lost_post_id"].to_numpy())[0]
    scale = int(post_codes.max()) + 1
    estimates = {
        "roc_auc": safe_roc_auc(labels, scores),
        "pr_auc": safe_pr_auc(labels, scores),
    }
    point = ranking_metrics(frame["lost_post_id"].to_numpy()[normal], labels[normal], scores[normal], k=5)
    estimates["recall_at_5"] = point["recall_at_k"]
    estimates["mrr"] = point["mrr"]
    draws = {name: [] for name in estimates}
    rng = np.random.default_rng(seed)
    for _ in range(int(repeats)):
        chosen = rng.integers(0, len(members), size=len(members))
        index = np.concatenate([members[unit] for unit in chosen])
        copies = np.concatenate([np.full(len(members[unit]), position) for position, unit in enumerate(chosen)])
        sample_labels = labels[index]
        sample_scores = scores[index]
        draws["roc_auc"].append(safe_roc_auc(sample_labels, sample_scores))
        draws["pr_auc"].append(safe_pr_auc(sample_labels, sample_scores))
        selected = normal[index]
        keys = copies[selected] * scale + post_codes[index][selected]
        ranking = ranking_metrics(keys, sample_labels[selected], sample_scores[selected], k=5)
        draws["recall_at_5"].append(ranking["recall_at_k"])
        draws["mrr"].append(ranking["mrr"])
    tail = (1.0 - level) / 2.0 * 100.0
    result = {}
    for name, values in draws.items():
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]
        result[name] = {
            "estimate": float(estimates[name]),
            "lower": float(np.percentile(values, tail)) if len(values) else float("nan"),
            "upper": float(np.percentile(values, 100.0 - tail)) if len(values) else float("nan"),
        }
    result["resampling_units"] = int(len(members))
    result["repeats"] = int(repeats)
    result["level"] = float(level)
    return result
