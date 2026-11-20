import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import CALIBRATION_MODES

TRAIN_COLOR = "#1f77b4"
VALIDATION_COLOR = "#d62728"
SEED_ALPHA = 0.25


def _save(figure, directory, name):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path


def _epoch_rows(ensemble_frame):
    return ensemble_frame[ensemble_frame["stage"] == "epoch"]


def _draw_pair(axis, seed_frame, ensemble_frame, train_column, validation_column, title, ylabel):
    epochs = ensemble_frame["epoch"].to_numpy()
    for _, part in seed_frame.groupby("seed"):
        axis.plot(part["epoch"], part[train_column], color=TRAIN_COLOR, alpha=SEED_ALPHA, linewidth=0.8)
        axis.plot(part["epoch"], part[validation_column], color=VALIDATION_COLOR, alpha=SEED_ALPHA, linewidth=0.8)
    axis.plot(epochs, ensemble_frame[train_column], color=TRAIN_COLOR, linewidth=2.0, label="train (ensemble)")
    axis.plot(epochs, ensemble_frame[validation_column], color=VALIDATION_COLOR, linewidth=2.0, label="validation (ensemble)")
    axis.set_title(title)
    axis.set_xlabel("epoch")
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.3)
    axis.legend()


def plot_training_curves(seed_frame, ensemble_frame, directory):
    ensemble = _epoch_rows(ensemble_frame)
    paths = []

    figure, axis = plt.subplots(figsize=(7, 4.5))
    _draw_pair(axis, seed_frame, ensemble, "train_accuracy", "val_accuracy", "Accuracy per epoch (threshold 0.5)", "accuracy")
    paths.append(_save(figure, directory, "accuracy_curve.png"))

    figure, axis = plt.subplots(figsize=(7, 4.5))
    _draw_pair(axis, seed_frame, ensemble, "train_loss", "val_loss", "Log loss per epoch", "log loss")
    running = seed_frame.groupby("epoch")["train_running_loss"].mean()
    axis.plot(running.index, running.values, color=TRAIN_COLOR, linestyle=":", linewidth=1.5, label="train running loss (augmented, mean of seeds)")
    axis.legend()
    paths.append(_save(figure, directory, "loss_curve.png"))

    figure, axis = plt.subplots(figsize=(7, 4.5))
    epochs = ensemble["epoch"].to_numpy()
    for _, part in seed_frame.groupby("seed"):
        axis.plot(part["epoch"], part["val_pr_auc"], color=VALIDATION_COLOR, alpha=SEED_ALPHA, linewidth=0.8)
        best = part[part["is_best"]]
        axis.scatter(best["epoch"], best["val_pr_auc"], color=VALIDATION_COLOR, s=8, alpha=0.5)
    axis.plot(epochs, ensemble["val_pr_auc"], color=VALIDATION_COLOR, linewidth=2.0, label="validation PR-AUC (ensemble)")
    axis.set_title("Validation PR-AUC per epoch (early-stopping metric)")
    axis.set_xlabel("epoch")
    axis.set_ylabel("PR-AUC")
    axis.grid(alpha=0.3)
    axis.legend()
    paths.append(_save(figure, directory, "validation_pr_auc_curve.png"))

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    _draw_pair(axes[0], seed_frame, ensemble, "train_roc_auc", "val_roc_auc", "ROC-AUC per epoch (prior-independent)", "ROC-AUC")
    axes[1].plot(ensemble["epoch"], ensemble["val_minus_train_loss"], color="#444444", linewidth=2.0, label="validation loss - train loss")
    axes[1].axhline(0.0, color="#999999", linewidth=0.8)
    axes[1].set_title("Generalisation gap in log loss")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("loss difference")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    paths.append(_save(figure, directory, "generalization_curve.png"))

    figure, axes = plt.subplots(2, 3, figsize=(17, 9))
    _draw_pair(axes[0, 0], seed_frame, ensemble, "train_accuracy", "val_accuracy", "Accuracy", "accuracy")
    _draw_pair(axes[0, 1], seed_frame, ensemble, "train_loss", "val_loss", "Log loss", "log loss")
    axes[0, 2].plot(ensemble["epoch"], ensemble["val_pr_auc"], color=VALIDATION_COLOR, linewidth=2.0, label="validation PR-AUC")
    axes[0, 2].plot(ensemble["epoch"], ensemble["train_pr_auc"], color=TRAIN_COLOR, linewidth=2.0, label="train PR-AUC")
    axes[0, 2].set_title("PR-AUC (different class ratios)")
    axes[0, 2].set_xlabel("epoch")
    axes[0, 2].grid(alpha=0.3)
    axes[0, 2].legend()
    _draw_pair(axes[1, 0], seed_frame, ensemble, "train_balanced_accuracy", "val_balanced_accuracy", "Balanced accuracy", "balanced accuracy")
    _draw_pair(axes[1, 1], seed_frame, ensemble, "train_roc_auc", "val_roc_auc", "ROC-AUC", "ROC-AUC")
    _draw_pair(axes[1, 2], seed_frame, ensemble, "train_brier", "val_brier", "Brier score", "brier")
    paths.append(_save(figure, directory, "training_overview.png"))
    return paths


def plot_reliability(frame, directory, bins=10):
    figure, axes = plt.subplots(1, len(CALIBRATION_MODES), figsize=(5 * len(CALIBRATION_MODES), 4.5))
    for axis, mode in zip(axes, CALIBRATION_MODES):
        part = frame[frame["calibration_mode"] == mode]
        axis.plot([0, 1], [0, 1], color="#888888", linestyle="--")
        if len(part):
            probabilities = part["probability_calibrated"].to_numpy()
            labels = part["label"].to_numpy()
            index = np.minimum((probabilities * bins).astype(int), bins - 1)
            xs, ys, sizes = [], [], []
            for value in range(bins):
                selected = index == value
                if selected.any():
                    xs.append(probabilities[selected].mean())
                    ys.append(labels[selected].mean())
                    sizes.append(selected.sum())
            axis.scatter(xs, ys, s=20 + 80 * np.sqrt(np.array(sizes) / max(sizes)), color=VALIDATION_COLOR, alpha=0.8)
            axis.plot(xs, ys, color=VALIDATION_COLOR, alpha=0.5)
        axis.set_title("Reliability: " + mode)
        axis.set_xlabel("mean predicted probability")
        axis.set_ylabel("observed positive share")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.3)
    return _save(figure, directory, "reliability.png")


def plot_scenarios(scenarios, directory):
    ordered = scenarios.sort_values(["label_share", "scenario_tag"], ascending=[False, True]).reset_index(drop=True)
    figure, axis = plt.subplots(figsize=(8, max(4.0, 0.32 * len(ordered))))
    colors = [TRAIN_COLOR if share >= 0.5 else VALIDATION_COLOR for share in ordered["label_share"]]
    positions = np.arange(len(ordered))
    lower = ordered["mean_probability"] - ordered["p10_probability"]
    upper = ordered["p90_probability"] - ordered["mean_probability"]
    axis.barh(positions, ordered["mean_probability"], color=colors, alpha=0.8, xerr=[lower.clip(lower=0), upper.clip(lower=0)], ecolor="#555555")
    axis.set_yticks(positions)
    axis.set_yticklabels(ordered["scenario_tag"])
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.set_xlabel("mean calibrated probability (bars: 10th-90th percentile)")
    axis.set_title("Scenario-wise scores (blue: positive scenarios, red: negative scenarios)")
    axis.grid(alpha=0.3, axis="x")
    return _save(figure, directory, "scenario_scores.png")


def plot_behavior(results, directory):
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    distance = results["distance_sweep"]
    axes[0, 0].fill_between(distance["grid"], distance["min"], distance["max"], color=TRAIN_COLOR, alpha=0.2)
    axes[0, 0].plot(distance["grid"], distance["mean"], color=TRAIN_COLOR, linewidth=2.0)
    axes[0, 0].set_title("Distance sweep (calibrated probability)")
    axes[0, 0].set_xlabel("distance (km)")
    axes[0, 0].set_ylabel("probability")
    axes[0, 0].grid(alpha=0.3)
    hours = results["time_sweep"]
    axes[0, 1].fill_between(hours["grid"], hours["min"], hours["max"], color=TRAIN_COLOR, alpha=0.2)
    axes[0, 1].plot(hours["grid"], hours["mean"], color=TRAIN_COLOR, linewidth=2.0)
    axes[0, 1].set_title("Time-gap sweep (found after lost)")
    axes[0, 1].set_xlabel("hours")
    axes[0, 1].set_ylabel("probability")
    axes[0, 1].grid(alpha=0.3)
    joint = results["joint"]
    image = axes[1, 0].imshow(np.array(joint["mean_probability"]), cmap="viridis", aspect="auto", vmin=0.0)
    axes[1, 0].set_xticks(range(len(joint["times_hours"])))
    axes[1, 0].set_xticklabels(["%g h" % value for value in joint["times_hours"]])
    axes[1, 0].set_yticks(range(len(joint["distances_km"])))
    axes[1, 0].set_yticklabels(["%g km" % value for value in joint["distances_km"]])
    axes[1, 0].set_title("Joint distance and time effect")
    figure.colorbar(image, ax=axes[1, 0])
    evidence = results["evidence"]
    labels = ["full", "image removed", "description degraded", "both weakened", "direct + image", "direct no image"]
    values = [
        evidence["full_evidence"],
        evidence["image_removed"],
        evidence["description_degraded"],
        evidence["image_removed_and_description_degraded"],
        evidence["direct_claim_with_image"],
        evidence["direct_claim_without_image"],
    ]
    axes[1, 1].bar(range(len(values)), values, color=TRAIN_COLOR, alpha=0.8)
    axes[1, 1].set_xticks(range(len(values)))
    axes[1, 1].set_xticklabels(labels, rotation=25, ha="right")
    axes[1, 1].set_ylabel("mean probability")
    axes[1, 1].set_title("Evidence changes")
    axes[1, 1].grid(alpha=0.3, axis="y")
    return _save(figure, directory, "behavior_sweeps.png")


def plot_monitor(summary, results, directory):
    stages = list(summary["stage"])
    positions = np.arange(len(stages))
    figure, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(positions, summary["accuracy"], marker="o", color="#2ca02c", linewidth=2.0, label="accuracy")
    axes[0].plot(positions, summary["ordering_accuracy"], marker="s", color="#9467bd", linewidth=1.5, linestyle="--", label="positive-above-negative ordering")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("share")
    axes[0].set_title("Preliminary pair monitoring (not a statistical evaluation)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    palette = {"positive": "#1f77b4", "hard_negative": "#d62728", "normal_negative": "#ff7f0e"}
    for name, part in results.groupby("pair_name", sort=False):
        ordered = part.set_index("stage").reindex(stages)
        kind = str(part["kind"].iloc[0])
        axes[1].plot(positions, ordered["probability_raw"].to_numpy(), marker="o", color=palette.get(kind, "#555555"), alpha=0.8, label="%s (%s)" % (name, kind))
    axes[1].axhline(0.5, color="#888888", linestyle="--", linewidth=1.0)
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_ylabel("ensemble probability")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(stages, rotation=30, ha="right")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8, ncol=2)
    return _save(figure, directory, "pair_monitor_curve.png")
