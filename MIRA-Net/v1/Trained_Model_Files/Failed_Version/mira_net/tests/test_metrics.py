import numpy as np

from mira_net.metrics import (
    brier_score,
    classification_report,
    confusion_summary,
    epoch_metrics,
    expected_calibration_error,
    log_loss,
    ranking_metrics,
    safe_pr_auc,
    safe_roc_auc,
    sigmoid,
)


def test_classification_report_values():
    labels = np.array([1, 0, 1, 0])
    probabilities = np.array([0.9, 0.2, 0.4, 0.6])
    report = classification_report(labels, probabilities)
    assert report["accuracy"] == 0.5
    assert report["precision"] == 0.5 and report["recall"] == 0.5
    assert abs(report["roc_auc"] - 0.75) < 1e-12
    expected = -np.mean(labels * np.log(probabilities) + (1 - labels) * np.log(1 - probabilities))
    assert abs(report["log_loss"] - expected) < 1e-12
    assert abs(report["brier"] - np.mean((probabilities - labels) ** 2)) < 1e-12
    assert report["rows"] == 4 and report["positives"] == 2


def test_confusion_summary_counts():
    summary = confusion_summary(np.array([1, 1, 0, 0, 0]), np.array([0.9, 0.1, 0.8, 0.2, 0.3]))
    assert (summary["true_positive"], summary["false_negative"], summary["false_positive"], summary["true_negative"]) == (1, 1, 1, 2)
    assert abs(summary["balanced_accuracy"] - 0.5 * (0.5 + 2.0 / 3.0)) < 1e-12


def test_single_class_metrics_are_nan_not_errors():
    labels = np.zeros(5)
    assert np.isnan(safe_roc_auc(labels, np.linspace(0, 1, 5)))
    assert np.isnan(safe_pr_auc(labels, np.linspace(0, 1, 5)))


def test_ranking_metrics_use_pessimistic_ties():
    groups = np.array(["a", "a", "a", "b", "b", "b"])
    labels = np.array([1, 0, 0, 1, 0, 0])
    scores = np.array([0.5, 0.5, 0.1, 0.9, 0.2, 0.1])
    result = ranking_metrics(groups, labels, scores, k=1)
    assert result["groups"] == 2
    assert abs(result["mrr"] - 0.75) < 1e-12
    assert abs(result["recall_at_k"] - 0.5) < 1e-12
    wide = ranking_metrics(groups, labels, scores, k=2)
    assert wide["recall_at_k"] == 1.0


def test_ranking_metrics_skip_groups_without_positive():
    result = ranking_metrics(np.array(["a", "a", "b", "b"]), np.array([0, 0, 1, 0]), np.array([0.3, 0.2, 0.9, 0.1]))
    assert result["groups"] == 1 and result["mrr"] == 1.0


def test_expected_calibration_error():
    perfect_probabilities = np.array([0.0] * 50 + [1.0] * 50)
    perfect_labels = perfect_probabilities.copy()
    assert expected_calibration_error(perfect_labels, perfect_probabilities) == 0.0
    off = expected_calibration_error(np.zeros(100), np.full(100, 0.3))
    assert abs(off - 0.3) < 1e-12


def test_log_loss_is_finite_at_extremes():
    assert np.isfinite(log_loss(np.array([1.0, 0.0]), np.array([0.0, 1.0])))
    assert brier_score(np.array([1.0]), np.array([1.0])) == 0.0


def test_epoch_metrics_keys_and_sigmoid_link():
    logits = np.array([2.0, -1.0, 0.5, -3.0])
    labels = np.array([1, 0, 1, 0])
    metrics = epoch_metrics(labels, logits, "val")
    for key in ("val_loss", "val_accuracy", "val_balanced_accuracy", "val_roc_auc", "val_pr_auc", "val_brier"):
        assert key in metrics
    assert abs(metrics["val_loss"] - log_loss(labels, sigmoid(logits))) < 1e-12


def test_weighted_metrics_match_repeated_rows():
    labels = np.array([1, 0, 0, 1, 0])
    probabilities = np.array([0.8, 0.3, 0.6, 0.4, 0.1])
    weights = np.array([1.0, 3.0, 3.0, 1.0, 3.0])
    repeated_labels = np.repeat(labels, weights.astype(int))
    repeated_probabilities = np.repeat(probabilities, weights.astype(int))
    assert abs(log_loss(labels, probabilities, weights) - log_loss(repeated_labels, repeated_probabilities)) < 1e-12
    assert abs(brier_score(labels, probabilities, weights) - brier_score(repeated_labels, repeated_probabilities)) < 1e-12
    weighted = confusion_summary(labels, probabilities, 0.5, weights)
    plain = confusion_summary(repeated_labels, repeated_probabilities, 0.5)
    for key in ("accuracy", "balanced_accuracy", "precision", "recall", "specificity"):
        assert abs(weighted[key] - plain[key]) < 1e-12, key
    assert abs(safe_roc_auc(labels, probabilities, weights) - safe_roc_auc(repeated_labels, repeated_probabilities)) < 1e-12
    assert abs(safe_pr_auc(labels, probabilities, weights) - safe_pr_auc(repeated_labels, repeated_probabilities)) < 1e-12


def test_epoch_metrics_accept_weights():
    logits = np.array([2.0, -1.0, 0.5, -3.0, -0.2])
    labels = np.array([1, 0, 1, 0, 0])
    weights = np.array([1.0, 4.0, 1.0, 4.0, 4.0])
    weighted = epoch_metrics(labels, logits, "x", weights)
    plain = epoch_metrics(labels, logits, "x")
    assert weighted["x_loss"] != plain["x_loss"]
    assert abs(weighted["x_loss"] - log_loss(labels, sigmoid(logits), weights)) < 1e-12
