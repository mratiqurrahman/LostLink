import contextlib
import io
import json
import os
import tempfile

import pandas as pd

from tests.helpers import demo_pair_file_payload, load_script, make_table, row_to_record


def quiet(function, arguments):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(arguments)


def write_table(directory, seed=3):
    path = os.path.join(directory, "pairs.tsv")
    make_table(seed).to_csv(path, sep="\t", index=False, encoding="utf-8")
    return path


def test_audit_script_writes_report():
    script = load_script("audit_dataset")
    with tempfile.TemporaryDirectory() as directory:
        data = write_table(directory)
        output = os.path.join(directory, "audit")
        assert quiet(script.main, ["--data", data, "--output-dir", output]) == 0
        for name in (
            "dataset_audit.md", "audit_summary.json", "feature_group_ablation.csv", "label_pure_subpopulations.csv",
            "ranking_structure.csv", "missing_values.csv", "masked_values.csv", "split_report.csv",
        ):
            assert os.path.exists(os.path.join(output, name)), name
        with open(os.path.join(output, "audit_summary.json"), "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        assert summary["validation_passed"] is True
        assert summary["repeated_pairs"]["physical_pairs"] > 0
        with open(os.path.join(output, "dataset_audit.md"), "r", encoding="utf-8") as handle:
            text = handle.read()
        assert summary["split_summary"]["groups_crossing_splits"] == 0
        assert summary["unexpected_missing_columns"] == []
        for heading in ("## Integrity checks", "## Check 1: repeated physical pairs", "## Check 2: distance and time", "## Label-pure sub-populations", "## Split structure", "## Missing values"):
            assert heading in text, heading


def test_audit_script_reports_failure_for_invalid_table():
    script = load_script("audit_dataset")
    with tempfile.TemporaryDirectory() as directory:
        table = make_table(3)
        table.loc[0, "label_same_physical_item"] = 1 - int(table.loc[0, "label_same_physical_item"])
        path = os.path.join(directory, "bad.tsv")
        table.to_csv(path, sep="\t", index=False)
        assert quiet(script.main, ["--data", path, "--output-dir", os.path.join(directory, "audit")]) == 1


def test_train_script_end_to_end_then_evaluate_predict_export():
    train = load_script("train")
    evaluate = load_script("evaluate")
    predict = load_script("predict")
    export = load_script("export_onnx")
    monitor_script = load_script("prepare_pair_monitor")
    with tempfile.TemporaryDirectory() as directory:
        data = write_table(directory)
        manifest = {"pairs": []}
        for pair in demo_pair_file_payload()["pairs"]:
            manifest["pairs"].append({"name": pair["name"], "kind": pair["kind"], "label": pair["label"], "features": pair["record"]})
        manifest_path = os.path.join(directory, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle)
        features_path = os.path.join(directory, "private_pair_features.json")
        assert quiet(monitor_script.main, ["--manifest", manifest_path, "--output", features_path]) == 0
        with open(features_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        assert len(payload["pairs"]) == 4
        assert "lost_lat" not in json.dumps(payload) and "timestamp" not in json.dumps(payload)

        output = os.path.join(directory, "outputs")
        code = quiet(train.main, [
            "--data", data, "--output-dir", output, "--seeds", "1,2", "--epochs", "6", "--patience", "4",
            "--batch-size", "64", "--pair-monitor", features_path, "--export-onnx",
        ])
        assert code == 0
        expected = [
            "training_log.txt", "data_validation.json",
            os.path.join("training", "seed_history.csv"), os.path.join("training", "ensemble_history.csv"),
            os.path.join("training", "training_summary.json"), os.path.join("training", "accuracy_curve.png"),
            os.path.join("training", "loss_curve.png"), os.path.join("training", "validation_pr_auc_curve.png"),
            os.path.join("training", "generalization_curve.png"), os.path.join("training", "training_overview.png"),
            os.path.join("model", "ensemble_weights.npz"), os.path.join("model", "feature_builder.json"),
            os.path.join("model", "calibration.json"), os.path.join("model", "thresholds.json"),
            os.path.join("model", "mira_net.onnx"),
            os.path.join("evaluation", "validation_report.json"), os.path.join("evaluation", "validation_scenarios.csv"),
            os.path.join("evaluation", "reliability.png"), os.path.join("evaluation", "scenario_scores.png"),
            os.path.join("behavior", "behavior_report.json"), os.path.join("behavior", "behavior_sweeps.png"),
            os.path.join("pair_monitor", "stage_results.csv"), os.path.join("pair_monitor", "stage_summary.csv"),
            os.path.join("pair_monitor", "pair_monitor_curve.png"),
        ]
        for name in expected:
            assert os.path.exists(os.path.join(output, name)), name
        summary = pd.read_csv(os.path.join(output, "pair_monitor", "stage_summary.csv"))
        assert list(summary["stage"]) == ["baseline", "epoch_5", "final"]
        test_rows_used = pd.read_csv(os.path.join(output, "evaluation", "validation_predictions.csv"))
        assert len(test_rows_used) > 0

        model_dir = os.path.join(output, "model")
        assert quiet(evaluate.main, ["--data", data, "--model-dir", model_dir, "--split", "val", "--bootstrap", "15"]) == 0
        with open(os.path.join(output, "evaluation_val", "val_report.json"), "r", encoding="utf-8") as handle:
            assert "bootstrap_calibrated" in json.load(handle)
        with open(os.path.join(output, "training", "training_summary.json"), "r", encoding="utf-8") as handle:
            ratio = json.load(handle)["class_ratio"]
        assert ratio["training_weights_match_validation_ratio"] is True and ratio["negative_weight_factor"] > 1.0
        assert quiet(evaluate.main, ["--data", data, "--model-dir", model_dir, "--split", "test"]) == 0
        assert os.path.exists(os.path.join(model_dir, "test_evaluation_lock.json"))
        assert quiet(evaluate.main, ["--data", data, "--model-dir", model_dir, "--split", "test"]) == 3
        assert quiet(evaluate.main, ["--data", data, "--model-dir", model_dir, "--split", "test", "--allow-repeat"]) == 0

        table = make_table(3)
        records = [row_to_record(row) for _, row in table.head(5).iterrows()]
        records_path = os.path.join(directory, "records.json")
        with open(records_path, "w", encoding="utf-8") as handle:
            json.dump(records, handle)
        predictions_path = os.path.join(directory, "predictions.json")
        assert quiet(predict.main, ["--model-dir", model_dir, "--input", records_path, "--output", predictions_path]) == 0
        with open(predictions_path, "r", encoding="utf-8") as handle:
            predictions = json.load(handle)
        assert len(predictions) == 5 and all(0.0 <= item["probability"] <= 1.0 for item in predictions)
        assert quiet(export.main, ["--model-dir", model_dir, "--output", os.path.join(directory, "again.onnx")]) == 0


def test_train_script_stops_on_invalid_table():
    train = load_script("train")
    with tempfile.TemporaryDirectory() as directory:
        table = make_table(3)
        table.loc[0, "label_same_physical_item"] = 1 - int(table.loc[0, "label_same_physical_item"])
        path = os.path.join(directory, "bad.tsv")
        table.to_csv(path, sep="\t", index=False)
        assert quiet(train.main, ["--data", path, "--output-dir", os.path.join(directory, "outputs"), "--seeds", "1", "--epochs", "1"]) == 2


def test_train_script_alternative_architectures_and_options():
    train = load_script("train")
    with tempfile.TemporaryDirectory() as directory:
        data = write_table(directory)
        for index, extra in enumerate((
            ["--architecture", "gelu_mlp", "--learning-rate", "0.002", "--pair-weights"],
            ["--architecture", "doc_exact", "--language-mode", "flag", "--both-far", "abs"],
            ["--no-augment", "--no-prior-match", "--both-far", "off", "--hidden", "16,8", "--activation", "elu"],
        )):
            output = os.path.join(directory, "run_%d" % index)
            assert quiet(train.main, ["--data", data, "--output-dir", output, "--seeds", "1", "--epochs", "3", "--patience", "2"] + extra) == 0
            assert os.path.exists(os.path.join(output, "model", "ensemble_weights.npz"))


def test_compare_script_writes_reports():
    script = load_script("compare_architectures")
    with tempfile.TemporaryDirectory() as directory:
        data = write_table(directory)
        output = os.path.join(directory, "comparison")
        assert quiet(script.main, ["--data", data, "--output-dir", output, "--seeds", "1"]) == 0
        frame = pd.read_csv(os.path.join(output, "architecture_comparison.csv"))
        assert len(frame) == 11
        assert {"documented_mlp_language_flag", "monotone_tanh", "hgb_monotone"} <= set(frame["candidate"])
        with open(os.path.join(output, "architecture_comparison.json"), "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        assert payload["recommended"] is not None
        with open(os.path.join(output, "architecture_comparison.md"), "r", encoding="utf-8") as handle:
            assert "Recommended candidate" in handle.read()


def test_recommendation_skips_candidates_that_use_a_flagged_shortcut():
    script = load_script("compare_architectures")
    columns = ["violation_distance", "violation_time", "violation_image", "violation_description", "violation_subcategory", "violation_image_count"]
    rows = []
    for name, kind, mode, score in (
        ("default", "network", "gated", 0.40),
        ("flagged", "network", "flag", 0.44),
        ("reference", "hgb_monotone", "gated", 0.50),
        ("free", "network", "gated", 0.80),
    ):
        row = {"candidate": name, "kind": kind, "language_mode": mode, "val_pr_auc": score, "val_roc_auc": 0.9}
        row.update({column: 0.0 for column in columns})
        if name == "free":
            row["violation_distance"] = 0.5
        rows.append(row)
    frame = pd.DataFrame(rows)
    assert script.recommend(frame, set()) == "flagged"
    assert script.recommend(frame, {"language_flag"}) == "default"
    assert script.reference_ceiling(frame, {"language_flag"})["candidate"] == "reference"
    same_language = make_table(3)
    same_language["lost_description_language"] = same_language["lost_description_language"].map(lambda value: None if value is None or value != value else "en")
    same_language["found_description_language"] = "en"
    assert script.shortcut_flags(same_language) == set()
