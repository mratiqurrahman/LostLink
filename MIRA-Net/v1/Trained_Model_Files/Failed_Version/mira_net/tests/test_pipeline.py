import json
import os
import tempfile

import numpy as np
import pandas as pd

from mira_net.behavior import make_predictor, run_behavior_tests, select_templates
from mira_net.calibration import ModeCalibrators, assign_modes, compute_thresholds
from mira_net.comparison import (
    Candidate,
    evaluate_candidate,
    matched_weights,
    prepare_arrays,
    probe_violations,
    shifted_raw,
)
from mira_net.config import AugmentConfig, TrainConfig
from mira_net.data import split_tables
from mira_net.evaluation import bootstrap_intervals, evaluate_predictions, predict_table
from mira_net.export import export_onnx
from mira_net.features import make_builder, raw_from_table
from mira_net.inference import MiraNetPredictor, save_model_directory
from mira_net.model import EnsembleModel
from mira_net.monitor import PairMonitor, validate_pairs
from mira_net.trainer import EnsembleTrainer, TrainingArrays
from tests.helpers import demo_pair_file_payload, make_table, row_to_record

CACHE = {}


def small_config(**changes):
    values = dict(seeds=(3, 5), max_epochs=6, patience=4, batch_size=64, learning_rate=5e-3)
    values.update(changes)
    return TrainConfig(**values)


def trained_context():
    if "context" in CACHE:
        return CACHE["context"]
    table = make_table(2)
    tables = split_tables(table)
    config = small_config()
    train, validation = prepare_arrays(tables, config)
    raw_train = train.raw
    raw_validation = validation.raw
    builder = make_builder(config).fit(raw_train)
    monitor = PairMonitor(demo_pair_file_payload()["pairs"], builder)
    messages = []
    result = EnsembleTrainer(config, builder, train, validation, monitor=monitor, monitor_epochs=(2, 4), log=messages.append).run()
    scalars, categories = builder.transform(raw_validation)
    logits = result.model.predict_logits(scalars, categories)
    modes = assign_modes(raw_validation.is_direct_claim, raw_validation.lost_image_count > 0)
    calibrators = ModeCalibrators.fit(logits, validation.labels, modes, min_positives=5)
    thresholds = compute_thresholds(calibrators.calibrate(logits, modes), validation.labels, modes)
    CACHE["context"] = dict(
        table=table, tables=tables, config=config, builder=builder, result=result, monitor=monitor,
        calibrators=calibrators, thresholds=thresholds, raw_validation=raw_validation, messages=messages,
        train=train, validation=validation,
    )
    return CACHE["context"]


def test_training_history_covers_every_epoch_and_seed():
    context = trained_context()
    result = context["result"]
    seed_frame = pd.DataFrame(result.seed_history)
    ensemble_frame = pd.DataFrame(result.ensemble_history)
    required = {
        "seed", "epoch", "train_running_loss", "train_loss", "train_accuracy", "train_balanced_accuracy", "train_roc_auc",
        "train_pr_auc", "val_loss", "val_accuracy", "val_balanced_accuracy", "val_roc_auc", "val_pr_auc", "val_brier",
        "val_minus_train_loss", "train_minus_val_roc_auc", "is_best", "active_after_epoch",
    }
    assert required <= set(seed_frame.columns)
    assert set(seed_frame["seed"]) == {3, 5}
    assert ensemble_frame["stage"].iloc[-1] == "final"
    assert (ensemble_frame["stage"] == "epoch").sum() == result.summary["epochs_run"]
    assert np.isfinite(ensemble_frame["val_pr_auc"]).all()
    assert result.summary["members"] == 2 and result.summary["parameters_per_member"] > 1000


def test_early_stopping_records_best_epoch_and_restores_weights():
    context = trained_context()
    config = small_config(max_epochs=30, patience=2, seeds=(7,))
    trainer = EnsembleTrainer(config, context["builder"], context["train"], context["validation"], log=lambda message: None)
    result = trainer.run()
    best = result.summary["best_epochs"]["7"]
    stopped = result.summary["stopped_epochs"]["7"]
    assert 1 <= best <= result.summary["epochs_run"]
    if stopped is not None:
        assert stopped >= best + 2
    history = pd.DataFrame(result.seed_history)
    assert abs(history["val_pr_auc"].max() - result.summary["best_validation_pr_auc"]["7"]) < 1e-9
    scalars, categories = context["builder"].transform(context["raw_validation"])
    probabilities = result.model.predict_proba(scalars, categories)
    final = result.ensemble_history[-1]["val_pr_auc"]
    from mira_net.metrics import safe_pr_auc
    assert abs(safe_pr_auc(context["validation"].labels, probabilities) - final) < 1e-9


def test_trainer_rejects_single_class_validation():
    context = trained_context()
    broken = TrainingArrays(context["raw_validation"], np.zeros(len(context["validation"].labels)), np.ones(len(context["validation"].labels)))
    trainer = EnsembleTrainer(small_config(), context["builder"], context["train"], broken, log=lambda message: None)
    try:
        trainer.run()
    except ValueError:
        return
    raise AssertionError("a validation split without positives must be rejected")


def test_training_is_deterministic_for_equal_seeds():
    context = trained_context()
    config = small_config(max_epochs=3, seeds=(9,))
    first = EnsembleTrainer(config, context["builder"], context["train"], context["validation"], log=lambda message: None).run()
    second = EnsembleTrainer(config, context["builder"], context["train"], context["validation"], log=lambda message: None).run()
    scalars, categories = context["builder"].transform(context["raw_validation"])
    assert np.allclose(first.model.predict_logits(scalars, categories), second.model.predict_logits(scalars, categories))


def test_monitor_records_scheduled_stages_and_writes_files():
    context = trained_context()
    monitor = context["monitor"]
    result = context["result"]
    expected = ["baseline", "epoch_2", "epoch_4", "final"]
    assert monitor.stage_order == expected, monitor.stage_order
    assert len(monitor.rows) == len(expected) * len(monitor.names)
    with tempfile.TemporaryDirectory() as directory:
        outcome = monitor.finalize(directory, context["calibrators"])
        for name in ("stage_results.csv", "stage_summary.csv", "summary.json", "monitoring_note.txt", "pair_monitor_curve.png"):
            assert os.path.exists(os.path.join(directory, name)), name
        results = outcome["results"]
        assert results["probability_calibrated"].notna().sum() == len(monitor.names)
        assert set(results.loc[results["probability_calibrated"].notna(), "stage"]) == {"final"}
        summary = outcome["summary"]
        assert list(summary["stage"]) == expected
        assert summary["accuracy"].between(0, 1).all()
        with open(os.path.join(directory, "summary.json"), "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        assert "not a statistical evaluation" in payload["note"]
    assert result.summary["epochs_run"] >= 1


def test_monitor_baseline_reflects_untrained_prior():
    context = trained_context()
    baseline = pd.DataFrame(context["monitor"].rows)
    baseline = baseline[baseline["stage"] == "baseline"]
    prior = float(context["train"].labels.mean())
    assert (baseline["probability_raw"] - prior).abs().max() < 0.25


def test_monitor_rejects_invalid_pairs():
    payload = demo_pair_file_payload()["pairs"]
    broken = [dict(pair) for pair in payload]
    broken[0]["label"] = 0
    for candidate in (broken, payload[:2], [dict(payload[0]), dict(payload[0])], []):
        try:
            validate_pairs(candidate)
        except ValueError:
            continue
        raise AssertionError("invalid pair list accepted")


def test_monitor_rejects_incomplete_records():
    context = trained_context()
    pairs = demo_pair_file_payload()["pairs"]
    for key in ("lost_main_category", "distance_km", "time_difference_hours"):
        broken = [dict(pair, record=dict(pair["record"])) for pair in pairs]
        del broken[0]["record"][key]
        try:
            PairMonitor(broken, context["builder"])
        except ValueError:
            continue
        raise AssertionError("an incomplete record must be rejected: " + key)
    try:
        PairMonitor([dict(pairs[0], record=None)] + pairs[1:], context["builder"])
    except ValueError:
        return
    raise AssertionError("a pair without a record must be rejected")


def test_calibration_and_evaluation_reports():
    context = trained_context()
    frame = predict_table(context["result"].model, context["builder"], context["calibrators"], context["tables"]["val"])
    report = evaluate_predictions(frame, context["thresholds"])
    assert 0.0 <= report["overall_calibrated"]["roc_auc"] <= 1.0
    assert report["ranking_normal_mode"]["groups"] > 0
    assert set(report["scenarios"]["scenario_tag"]) == set(context["tables"]["val"]["scenario_tag"])
    assert len(frame) == len(context["tables"]["val"])
    assert frame["probability_calibrated"].between(0, 1).all()


def test_behavior_tests_produce_all_sections():
    context = trained_context()
    templates = select_templates(context["tables"]["val"], context["raw_validation"], maximum=10)
    predictor = make_predictor(context["result"].model, context["builder"], context["calibrators"])
    report = run_behavior_tests(predictor, templates)
    for key in ("distance_sweep", "time_sweep", "joint", "evidence", "checks", "required_checks_passed"):
        assert key in report
    assert report["distance_sweep"]["monotone_template_share"] == 1.0
    assert report["time_sweep"]["monotone_template_share"] == 1.0
    assert len(report["distance_sweep"]["grid"]) == len(report["distance_sweep"]["mean"])
    names = [item["name"] for item in report["checks"]]
    assert "evidence_removal_does_not_raise_probability" in names


def test_trained_monotone_model_has_no_direction_violations():
    context = trained_context()
    predictor = make_predictor(context["result"].model, context["builder"], None)
    violations = probe_violations(predictor, context["raw_validation"])
    assert set(violations) == {"distance", "time", "image", "description", "subcategory", "image_count"}
    assert all(value == 0.0 for value in violations.values()), violations


def test_unconstrained_model_can_violate_directions():
    context = trained_context()
    config = small_config(architecture="gelu_mlp", learning_rate=2e-3, max_epochs=25, patience=10, seeds=(3,), augment=AugmentConfig(enabled=False))
    result = EnsembleTrainer(config, context["builder"], context["train"], context["validation"], log=lambda message: None).run()

    def predict(raw):
        scalars, categories = context["builder"].transform(raw)
        return result.model.predict_proba(scalars, categories)

    violations = probe_violations(predict, context["raw_validation"])
    assert max(violations.values()) > 0.0


def test_predictor_matches_in_process_model_after_reload():
    context = trained_context()
    with tempfile.TemporaryDirectory() as directory:
        save_model_directory(directory, context["result"].model, context["builder"], context["calibrators"], context["thresholds"], context["config"])
        for name in ("ensemble_weights.npz", "network_spec.json", "feature_builder.json", "calibration.json", "thresholds.json", "train_config.json"):
            assert os.path.exists(os.path.join(directory, name)), name
        predictor = MiraNetPredictor.load(directory)
        part = context["tables"]["test"].head(60).reset_index(drop=True)
        expected = predict_table(context["result"].model, context["builder"], context["calibrators"], part)["probability_calibrated"].to_numpy()
        results = predictor.predict([row_to_record(row) for _, row in part.iterrows()])
        produced = np.array([item["probability"] for item in results])
        assert np.allclose(expected, produced, atol=2e-3), np.abs(expected - produced).max()
        assert predictor.predict([]) == []
        single = predictor.predict_one(row_to_record(part.iloc[0]))
        assert set(single) == {"probability", "raw_probability", "logit", "calibration_mode"}
        reloaded = EnsembleModel.load(directory)
        scalars, categories = context["builder"].transform(raw_from_table(part))
        assert np.allclose(reloaded.predict_logits(scalars, categories), context["result"].model.predict_logits(scalars, categories))


def test_onnx_export_matches_numpy_forward():
    try:
        import onnxruntime
    except ImportError:
        return
    context = trained_context()
    with tempfile.TemporaryDirectory() as directory:
        path = export_onnx(context["result"].model, os.path.join(directory, "model.onnx"))
        session = onnxruntime.InferenceSession(path)
        scalars, categories = context["builder"].transform(context["raw_validation"])
        produced = session.run(["logit"], {"scalars": scalars.astype(np.float32), "categories": categories.astype(np.int64)})[0][:, 0]
        reference = context["result"].model.predict_logits(scalars, categories)
        assert np.abs(produced - reference).max() < 1e-4


def test_onnx_export_supports_other_architectures():
    try:
        import onnxruntime
    except ImportError:
        return
    context = trained_context()
    for architecture in ("gelu_mlp", "doc_exact"):
        config = small_config(architecture=architecture, max_epochs=2, seeds=(1, 2))
        result = EnsembleTrainer(config, context["builder"], context["train"], context["validation"], log=lambda message: None).run()
        with tempfile.TemporaryDirectory() as directory:
            path = export_onnx(result.model, os.path.join(directory, "model.onnx"))
            session = onnxruntime.InferenceSession(path)
            scalars, categories = context["builder"].transform(context["raw_validation"])
            produced = session.run(["logit"], {"scalars": scalars.astype(np.float32), "categories": categories.astype(np.int64)})[0][:, 0]
            assert np.abs(produced - result.model.predict_logits(scalars, categories)).max() < 1e-3, architecture


def test_comparison_helpers():
    context = trained_context()
    raw = context["raw_validation"]
    labels = context["validation"].labels
    weights = matched_weights(raw, labels)
    assert weights.shape == labels.shape and (weights >= 0).all()
    assert weights[labels == 1].max() <= 1.0
    shifted = shifted_raw(raw)
    assert shifted.image_similarity_max.max() <= 1.0
    assert np.all(shifted.image_similarity_max[raw.lost_image_count == 0] == 0.0)


def test_candidate_evaluation_smoke_for_each_kind():
    context = trained_context()
    config = small_config(max_epochs=3, seeds=(1,))
    train, validation = prepare_arrays(context["tables"], config)
    candidates = [
        Candidate("net", "network", config, "network"),
        Candidate("logistic", "logistic", None, "linear"),
        Candidate("hgb_free", "hgb_free", None, "boosting"),
        Candidate("hgb_monotone", "hgb_monotone", None, "constrained boosting"),
    ]
    for candidate in candidates:
        row = evaluate_candidate(candidate, train, validation, context["tables"]["val"])
        assert 0.0 <= row["val_roc_auc"] <= 1.0
        assert row["kind"] == candidate.kind
        for column in ("violation_distance", "violation_time", "violation_image", "violation_description", "violation_subcategory", "violation_image_count"):
            assert 0.0 <= row[column] <= 1.0
    constrained = evaluate_candidate(candidates[0], train, validation, context["tables"]["val"])
    assert constrained["violation_distance"] == 0.0 and constrained["violation_time"] == 0.0


def test_prior_matching_weights_reach_the_validation_ratio():
    context = trained_context()
    train, validation = context["train"], context["validation"]
    weighted_ratio = train.weights[train.labels == 0].sum() / train.weights[train.labels == 1].sum()
    validation_ratio = (1 - validation.labels).sum() / validation.labels.sum()
    assert abs(weighted_ratio - validation_ratio) / validation_ratio < 1e-9
    plain, _ = prepare_arrays(context["tables"], small_config(prior_match=False))
    assert abs(plain.weights[plain.labels == 0].mean() - 1.0) < 1e-9
    assert np.allclose(plain.eval_weights, train.eval_weights)


def test_train_curves_are_measured_at_the_validation_class_ratio():
    context = trained_context()
    train = context["train"]
    result = context["result"]
    scalars, categories = context["builder"].transform(train.raw)
    from mira_net.metrics import log_loss, sigmoid

    probabilities = sigmoid(result.model.predict_logits(scalars, categories))
    weighted = log_loss(train.labels, probabilities, train.eval_weights)
    plain = log_loss(train.labels, probabilities)
    final = result.ensemble_history[-1]["train_loss"]
    assert abs(final - weighted) < 1e-9 and abs(final - plain) > 1e-6


def test_bootstrap_intervals_are_reproducible_and_ordered():
    context = trained_context()
    frame = predict_table(context["result"].model, context["builder"], context["calibrators"], context["tables"]["val"])
    units = frame["lost_physical_item_id"].to_numpy()
    first = bootstrap_intervals(frame, units, repeats=25, seed=4)
    second = bootstrap_intervals(frame, units, repeats=25, seed=4)
    assert first == second
    assert first["resampling_units"] == len(set(units))
    report = evaluate_predictions(frame, context["thresholds"])
    assert abs(first["roc_auc"]["estimate"] - report["overall_calibrated"]["roc_auc"]) < 1e-12
    assert abs(first["recall_at_5"]["estimate"] - report["ranking_normal_mode"]["recall_at_k"]) < 1e-12
    for name in ("roc_auc", "pr_auc", "recall_at_5", "mrr"):
        values = first[name]
        assert 0.0 <= values["lower"] <= values["upper"] <= 1.0


def test_pair_balanced_weights_are_opt_in():
    context = trained_context()
    assert TrainConfig().pair_balanced_weights is False
    plain, _ = prepare_arrays(context["tables"], small_config(prior_match=False))
    assert np.allclose(plain.weights, 1.0)
    balanced, _ = prepare_arrays(context["tables"], small_config(prior_match=False, pair_balanced_weights=True))
    assert abs(balanced.weights[balanced.labels == 1].mean() - 1.0) < 1e-9
    assert np.abs(balanced.weights - 1.0).max() > 0.0 or len(set(context["tables"]["train"]["lost_physical_item_id"])) == len(context["tables"]["train"])
