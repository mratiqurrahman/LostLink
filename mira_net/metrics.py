import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

EPSILON = 1e-12


def sigmoid(values):
    return expit(values)


def safe_roc_auc(labels, scores):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def safe_pr_auc(labels, scores):
    labels = np.asarray(labels)
    if labels.sum() == 0:
        return float("nan")
    return float(average_precision_score(labels, scores))


def log_loss(labels, probabilities):
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), EPSILON, 1.0 - EPSILON)
    labels = np.asarray(labels, dtype=np.float64)
    return float(np.mean(-labels * np.log(probabilities) - (1.0 - labels) * np.log(1.0 - probabilities)))


def brier_score(labels, probabilities):
    labels = np.asarray(labels, dtype=np.float64)
    return float(np.mean((np.asarray(probabilities, dtype=np.float64) - labels) ** 2))


def expected_calibration_error(labels, probabilities, n_bins=10):
    labels = np.asarray(labels, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if len(labels) == 0:
        return float("nan")
    bins = np.minimum((probabilities * n_bins).astype(int), n_bins - 1)
    error = 0.0
    for index in range(n_bins):
        selected = bins == index
        if selected.any():
            error += selected.mean() * abs(labels[selected].mean() - probabilities[selected].mean())
    return float(error)


def confusion_summary(labels, probabilities, threshold=0.5):
    labels = np.asarray(labels).astype(int)
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    true_positive = int(np.sum((predicted == 1) & (labels == 1)))
    false_positive = int(np.sum((predicted == 1) & (labels == 0)))
    true_negative = int(np.sum((predicted == 0) & (labels == 0)))
    false_negative = int(np.sum((predicted == 0) & (labels == 1)))
    positives = true_positive + false_negative
    negatives = true_negative + false_positive
    recall = true_positive / positives if positives else float("nan")
    specificity = true_negative / negatives if negatives else float("nan")
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else float("nan")
    if positives and negatives:
        balanced = 0.5 * (recall + specificity)
    else:
        balanced = float("nan")
    if precision == precision and recall == recall and (precision + recall) > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = float("nan")
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "accuracy": float((true_positive + true_negative) / max(1, len(labels))),
        "balanced_accuracy": float(balanced),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
    }


def classification_report(labels, probabilities, threshold=0.5):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    report = confusion_summary(labels, probabilities, threshold)
    report.update({
        "rows": int(len(labels)),
        "positives": int(labels.sum()),
        "roc_auc": safe_roc_auc(labels, probabilities),
        "pr_auc": safe_pr_auc(labels, probabilities),
        "log_loss": log_loss(labels, probabilities),
        "brier": brier_score(labels, probabilities),
        "ece": expected_calibration_error(labels, probabilities),
        "threshold": float(threshold),
    })
    return report


def epoch_metrics(labels, logits, prefix):
    probabilities = sigmoid(np.asarray(logits, dtype=np.float64))
    summary = confusion_summary(labels, probabilities, 0.5)
    return {
        prefix + "_loss": log_loss(labels, probabilities),
        prefix + "_accuracy": summary["accuracy"],
        prefix + "_balanced_accuracy": summary["balanced_accuracy"],
        prefix + "_roc_auc": safe_roc_auc(labels, probabilities),
        prefix + "_pr_auc": safe_pr_auc(labels, probabilities),
        prefix + "_brier": brier_score(labels, probabilities),
    }


def ranking_metrics(group_ids, labels, scores, k=5):
    frame = pd.DataFrame({
        "group": np.asarray(group_ids),
        "label": np.asarray(labels).astype(int),
        "score": np.asarray(scores, dtype=np.float64),
    })
    recalls = []
    reciprocal_ranks = []
    sizes = []
    for _, part in frame.groupby("group", sort=False):
        part_labels = part["label"].to_numpy()
        if part_labels.sum() == 0:
            continue
        part_scores = part["score"].to_numpy()
        order = np.lexsort((part_labels, -part_scores))
        ranked = part_labels[order]
        positions = np.flatnonzero(ranked == 1)
        reciprocal_ranks.append(1.0 / float(positions[0] + 1))
        recalls.append(float(np.sum(positions < k)) / float(len(positions)))
        sizes.append(len(part))
    if not recalls:
        return {"groups": 0, "k": int(k), "recall_at_k": float("nan"), "mrr": float("nan"), "mean_candidates": float("nan")}
    return {
        "groups": int(len(recalls)),
        "k": int(k),
        "recall_at_k": float(np.mean(recalls)),
        "mrr": float(np.mean(reciprocal_ranks)),
        "mean_candidates": float(np.mean(sizes)),
    }
