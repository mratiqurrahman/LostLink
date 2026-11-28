import time
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import MAX_DISTANCE_KM, MAX_TIME_HOURS, TrainConfig
from .data import LABEL_COLUMN, apply_prior_factor, prior_matching_factor, sample_weights
from .features import make_builder, raw_from_table
from .metrics import classification_report, ranking_metrics
from .trainer import EnsembleTrainer, TrainingArrays

DISTANCE_EDGES = (0.05, 0.2, 0.5, 1.0, 5.0, 20.0)
TIME_EDGES = (1.0, 3.0, 6.0, 12.0, 24.0, 48.0, 72.0)


def matched_weights(raw, labels):
    labels = np.asarray(labels).astype(int)
    distance_bin = np.digitize(raw.distance_km, DISTANCE_EDGES)
    time_bin = np.digitize(np.abs(raw.time_difference_hours), TIME_EDGES)
    before = (raw.time_difference_hours < 0).astype(int)
    cell = ((raw.is_direct_claim.astype(int) * 8 + distance_bin) * 10 + time_bin) * 2 + before
    weights = np.zeros(len(labels), dtype=np.float64)
    shared = []
    for value in np.unique(cell):
        in_cell = cell == value
        if (in_cell & (labels == 1)).any() and (in_cell & (labels == 0)).any():
            shared.append(value)
    if not shared:
        return weights
    kept = np.isin(cell, shared)
    positives_kept = float(((labels == 1) & kept).sum())
    negatives_kept = float(((labels == 0) & kept).sum())
    for value in shared:
        in_cell = cell == value
        positives = float((in_cell & (labels == 1)).sum())
        negatives = float((in_cell & (labels == 0)).sum())
        target = negatives_kept * positives / positives_kept
        weights[in_cell & (labels == 1)] = 1.0
        weights[in_cell & (labels == 0)] = target / negatives
    return weights


def weighted_scores(labels, probabilities, weights):
    selected = weights > 0
    if selected.sum() == 0 or labels[selected].sum() == 0:
        return float("nan"), float("nan")
    return (
        float(average_precision_score(labels[selected], probabilities[selected], sample_weight=weights[selected])),
        float(roc_auc_score(labels[selected], probabilities[selected], sample_weight=weights[selected])),
    )


def shifted_raw(raw, image_scale=0.92, image_shift=-0.03, text_shift=-0.03):
    out = raw.copy()
    out.image_similarity_max = np.where(
        out.lost_image_count > 0, np.clip(out.image_similarity_max * image_scale + image_shift, 0.0, 1.0), 0.0
    )
    out.description_similarity = np.where(out.has_description, np.clip(out.description_similarity + text_shift, 0.0, 1.0), 0.0)
    out.item_name_similarity = np.where(out.has_item_name, np.clip(out.item_name_similarity + text_shift, 0.0, 1.0), 0.0)
    return out


def probe_violations(predict, raw):
    tolerance = 1e-6
    base = predict(raw)
    results = {}
    counts = {}
    for name, deltas in (("distance", (0.5, 2.0, 10.0)), ("time", (3.0, 12.0, 48.0))):
        violated = 0
        total = 0
        for delta in deltas:
            moved = raw.copy()
            if name == "distance":
                moved.distance_km = raw.distance_km + delta
                active = np.minimum(raw.distance_km, MAX_DISTANCE_KM) < MAX_DISTANCE_KM - 1e-9
            else:
                direction = np.where(raw.time_difference_hours >= 0, 1.0, -1.0)
                moved.time_difference_hours = raw.time_difference_hours + direction * delta
                active = np.abs(raw.time_difference_hours) < MAX_TIME_HOURS - 1e-9
            after = predict(moved)
            violated += int(np.sum(active & (after > base + tolerance)))
            total += int(active.sum())
        results[name] = violated / max(1, total)
        counts[name] = total
    for name, deltas in (("image", (0.05, 0.15)), ("description", (0.03, 0.08))):
        violated = 0
        total = 0
        for delta in deltas:
            moved = raw.copy()
            if name == "image":
                active = raw.lost_image_count > 0
                moved.image_similarity_max = np.where(active, np.clip(raw.image_similarity_max - delta, 0.0, 1.0), 0.0)
            else:
                active = raw.has_description
                moved.description_similarity = np.where(active, np.clip(raw.description_similarity - delta, 0.0, 1.0), 0.0)
            after = predict(moved)
            violated += int(np.sum(active & (after > base + tolerance)))
            total += int(active.sum())
        results[name] = violated / max(1, total)
        counts[name] = total
    moved = raw.copy()
    active = raw.same_subcategory.copy()
    moved.same_subcategory = np.zeros_like(raw.same_subcategory)
    after = predict(moved)
    results["subcategory"] = int(np.sum(active & (after > base + tolerance))) / max(1, int(active.sum()))
    moved = raw.copy()
    active = raw.lost_image_count > 0
    moved.lost_image_count = raw.lost_image_count + 1
    after = predict(moved)
    results["image_count"] = int(np.sum(active & (after > base + tolerance))) / max(1, int(active.sum()))
    return results


@dataclass
class Candidate:
    name: str
    kind: str
    config: TrainConfig = None
    description: str = ""


class NetworkRunner:
    def __init__(self, candidate, train, validation):
        self.candidate = candidate
        self.builder = make_builder(candidate.config).fit(train.raw)
        trainer = EnsembleTrainer(candidate.config, self.builder, train, validation, log=lambda message: None)
        self.result = trainer.run()
        self.epochs = self.result.summary["epochs_run"]

    def predict(self, raw):
        scalars, categories = self.builder.transform(raw)
        return self.result.model.predict_proba(scalars, categories)


class SklearnRunner:
    def __init__(self, candidate, train, validation):
        self.candidate = candidate
        self.builder = make_builder(TrainConfig()).fit(train.raw)
        scalars, categories = self.builder.transform(train.raw)
        labels = train.labels.astype(int)
        if candidate.kind == "logistic":
            self.model = LogisticRegression(C=1.0, max_iter=3000)
            self.model.fit(self._design(scalars, categories), labels, sample_weight=train.weights)
        else:
            signs = list(self.builder.signs) + [0]
            constraints = signs if candidate.kind == "hgb_monotone" else None
            mask = [False] * len(self.builder.names) + [True]
            self.model = HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.06,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                min_samples_leaf=20,
                categorical_features=mask,
                monotonic_cst=constraints,
                random_state=0,
            )
            self.model.fit(np.column_stack([scalars, categories]), labels, sample_weight=train.weights)
        self.epochs = 0

    def _design(self, scalars, categories):
        one_hot = np.zeros((len(categories), self.builder.n_categories))
        one_hot[np.arange(len(categories)), categories] = 1.0
        return np.column_stack([scalars, one_hot])

    def predict(self, raw):
        scalars, categories = self.builder.transform(raw)
        if self.candidate.kind == "logistic":
            return self.model.predict_proba(self._design(scalars, categories))[:, 1]
        return self.model.predict_proba(np.column_stack([scalars, categories]))[:, 1]


def default_candidates(seeds):
    base = dict(seeds=tuple(seeds), max_epochs=60, patience=10)
    return [
        Candidate("documented_mlp_language_flag", "network", TrainConfig(architecture="doc_exact", language_mode="flag", learning_rate=1e-3, **base),
                  "Linear64-GELU-Dropout-Linear32-Linear1 on the documented feature list (standalone language flag), unconstrained"),
        Candidate("documented_mlp_gated", "network", TrainConfig(architecture="doc_exact", learning_rate=1e-3, **base),
                  "same layout with gated language features, unconstrained"),
        Candidate("gelu_mlp", "network", TrainConfig(architecture="gelu_mlp", learning_rate=1e-3, **base),
                  "64-32 with GELU after both hidden layers, unconstrained"),
        Candidate("monotone_tanh", "network", TrainConfig(architecture="monotone", learning_rate=5e-3, **base),
                  "64-32 tanh with sign-constrained weights (selected default)"),
        Candidate("monotone_tanh_language_flag", "network", TrainConfig(architecture="monotone", language_mode="flag", learning_rate=5e-3, **base),
                  "monotone_tanh with the standalone language flag"),
        Candidate("monotone_tanh_wide", "network", TrainConfig(architecture="monotone", hidden=(128, 64), learning_rate=5e-3, **base),
                  "128-64 tanh with sign-constrained weights"),
        Candidate("monotone_tanh_no_both_far", "network", TrainConfig(architecture="monotone", both_far_mode="off", learning_rate=5e-3, **base),
                  "monotone_tanh without the both_far feature"),
        Candidate("monotone_tanh_both_far_abs", "network", TrainConfig(architecture="monotone", both_far_mode="abs", learning_rate=5e-3, **base),
                  "monotone_tanh with both_far built from the absolute time gap"),
        Candidate("logistic_regression", "logistic", None, "linear baseline"),
        Candidate("hgb_unconstrained", "hgb_free", None, "gradient boosting, no constraints"),
        Candidate("hgb_monotone", "hgb_monotone", None, "gradient boosting with monotone constraints"),
    ]


def evaluate_candidate(candidate, train, validation, validation_table):
    started = time.time()
    runner = NetworkRunner(candidate, train, validation) if candidate.kind == "network" else SklearnRunner(candidate, train, validation)
    labels = validation.labels
    probabilities = runner.predict(validation.raw)
    report = classification_report(labels, probabilities)
    normal = (validation_table["mode"] == "normal").to_numpy()
    ranking = ranking_metrics(validation_table["lost_post_id"].to_numpy()[normal], labels[normal], probabilities[normal])
    direct = ~normal
    direct_pr = float(average_precision_score(labels[direct], probabilities[direct])) if labels[direct].sum() else float("nan")
    weights = matched_weights(validation.raw, labels)
    matched_pr, matched_roc = weighted_scores(labels, probabilities, weights)
    shifted_probabilities = runner.predict(shifted_raw(validation.raw))
    shifted_pr = float(average_precision_score(labels, shifted_probabilities))
    violations = probe_violations(runner.predict, validation.raw)
    normal_pr = float(average_precision_score(labels[normal], probabilities[normal])) if labels[normal].sum() else float("nan")
    return {
        "candidate": candidate.name,
        "kind": candidate.kind,
        "language_mode": candidate.config.language_mode if candidate.config is not None else "gated",
        "description": candidate.description,
        "val_pr_auc": report["pr_auc"],
        "val_roc_auc": report["roc_auc"],
        "val_log_loss": report["log_loss"],
        "recall_at_5": ranking["recall_at_k"],
        "mrr": ranking["mrr"],
        "normal_mode_pr_auc": normal_pr,
        "direct_claim_pr_auc": direct_pr,
        "matched_pr_auc": matched_pr,
        "matched_roc_auc": matched_roc,
        "shifted_pr_auc": shifted_pr,
        "shift_pr_auc_change": shifted_pr - report["pr_auc"],
        "violation_distance": violations["distance"],
        "violation_time": violations["time"],
        "violation_image": violations["image"],
        "violation_description": violations["description"],
        "violation_subcategory": violations["subcategory"],
        "violation_image_count": violations["image_count"],
        "epochs": runner.epochs,
        "seconds": time.time() - started,
    }


def prepare_arrays(tables, config):
    raw_train = raw_from_table(tables["train"])
    raw_validation = raw_from_table(tables["val"])
    train_labels = tables["train"][LABEL_COLUMN].to_numpy(dtype=np.float64)
    validation_labels = tables["val"][LABEL_COLUMN].to_numpy(dtype=np.float64)
    factor = prior_matching_factor(train_labels, validation_labels)
    weights = sample_weights(tables["train"], config.pair_balanced_weights, config.direct_claim_negative_weight)
    if config.prior_match:
        weights = apply_prior_factor(weights, train_labels, factor)
    eval_weights = apply_prior_factor(np.ones(len(train_labels)), train_labels, factor)
    train = TrainingArrays(raw_train, train_labels, weights, eval_weights)
    validation = TrainingArrays(raw_validation, validation_labels, np.ones(len(validation_labels)))
    return train, validation


def run_comparison(tables, candidates, log=print):
    train, validation = prepare_arrays(tables, TrainConfig())
    rows = []
    for candidate in candidates:
        log("running candidate: " + candidate.name)
        rows.append(evaluate_candidate(candidate, train, validation, tables["val"]))
    return rows
