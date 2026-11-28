import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mira_net import plots
from mira_net.behavior import make_predictor, run_behavior_tests, select_templates
from mira_net.calibration import ModeCalibrators, assign_modes, compute_thresholds
from mira_net.config import AugmentConfig, TrainConfig
from mira_net.data import (
    LABEL_COLUMN,
    apply_prior_factor,
    prior_matching_factor,
    read_table,
    sample_weights,
    split_tables,
    table_overview,
    validate_table,
)
from mira_net.evaluation import evaluate_predictions, predict_table
from mira_net.export import export_onnx
from mira_net.features import make_builder, raw_from_table
from mira_net.inference import save_model_directory
from mira_net.io_utils import TeeLogger, write_json
from mira_net.model import ARCHITECTURES
from mira_net.monitor import PairMonitor
from mira_net.trainer import EnsembleTrainer, TrainingArrays


def parse_list(text, cast):
    return tuple(cast(item) for item in text.split(",") if item.strip())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the MIRA-Net ensemble.")
    parser.add_argument("--data", required=True, help="path to the pair table (tab or comma separated)")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--architecture", default="monotone", choices=ARCHITECTURES)
    parser.add_argument("--activation", default="default")
    parser.add_argument("--hidden", default="64,32")
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seeds", default="11,23,37,41,53")
    parser.add_argument("--both-far", default="doc", choices=("doc", "abs", "off"))
    parser.add_argument("--language-mode", default="gated", choices=("gated", "flag"))
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--pair-weights", action="store_true")
    parser.add_argument("--no-prior-match", action="store_true")
    parser.add_argument("--pair-monitor", default=None, help="path to the private pair feature file")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--export-onnx", action="store_true")
    return parser.parse_args(argv)


def build_config(args):
    defaults = TrainConfig()
    return TrainConfig(
        architecture=args.architecture,
        activation=args.activation,
        hidden=parse_list(args.hidden, int),
        dropout=defaults.dropout if args.dropout is None else args.dropout,
        embedding_dim=defaults.embedding_dim,
        both_far_mode=args.both_far,
        language_mode=args.language_mode,
        learning_rate=defaults.learning_rate if args.learning_rate is None else args.learning_rate,
        weight_decay=defaults.weight_decay if args.weight_decay is None else args.weight_decay,
        batch_size=defaults.batch_size if args.batch_size is None else args.batch_size,
        max_epochs=defaults.max_epochs if args.epochs is None else args.epochs,
        patience=defaults.patience if args.patience is None else args.patience,
        seeds=parse_list(args.seeds, int),
        pair_balanced_weights=args.pair_weights,
        prior_match=not args.no_prior_match,
        direct_claim_negative_weight=defaults.direct_claim_negative_weight,
        augment=AugmentConfig(enabled=not args.no_augment),
    )


def verify_onnx(model, builder, raw, path, log):
    try:
        import onnxruntime
    except ImportError:
        log("onnxruntime is not installed; the ONNX file was written but not verified")
        return
    scalars, categories = builder.transform(raw)
    count = min(500, len(categories))
    session = onnxruntime.InferenceSession(path)
    produced = session.run(["logit"], {"scalars": scalars[:count].astype(np.float32), "categories": categories[:count].astype(np.int64)})[0][:, 0]
    reference = model.predict_logits(scalars[:count], categories[:count])
    log("ONNX verification: max absolute logit difference %.2e" % float(np.abs(produced - reference).max()))


def main(argv=None):
    args = parse_args(argv)
    config = build_config(args)
    output = args.output_dir
    log = TeeLogger(os.path.join(output, "training_log.txt"))
    table, dropped = read_table(args.data)
    if dropped:
        log("columns removed on load: " + ", ".join(dropped))
    validation_report = validate_table(table)
    write_json(os.path.join(output, "data_validation.json"), validation_report)
    failed = [item for item in validation_report["checks"] if not item["passed"]]
    if failed and not args.skip_validation:
        for item in failed:
            log("validation failed: %s %s" % (item["check"], item["detail"]))
        log("training stopped; fix the table or pass --skip-validation")
        log.close()
        return 2
    tables = split_tables(table)
    overview = table_overview(table)
    log("rows=%d train=%d val=%d test=%d (test rows are not used by this script)" % (
        overview["rows"], len(tables["train"]), len(tables["val"]), len(tables["test"])))
    raw_train = raw_from_table(tables["train"])
    raw_validation = raw_from_table(tables["val"])
    builder = make_builder(config).fit(raw_train)
    train_labels = tables["train"][LABEL_COLUMN].to_numpy(dtype=np.float64)
    validation_labels = tables["val"][LABEL_COLUMN].to_numpy(dtype=np.float64)
    factor = prior_matching_factor(train_labels, validation_labels)
    weights = sample_weights(tables["train"], config.pair_balanced_weights, config.direct_claim_negative_weight)
    if config.prior_match:
        weights = apply_prior_factor(weights, train_labels, factor)
    prior_summary = {
        "training_weights_match_validation_ratio": bool(config.prior_match),
        "train_negatives_per_positive": float((1.0 - train_labels).sum() / max(1.0, train_labels.sum())),
        "validation_negatives_per_positive": float((1.0 - validation_labels).sum() / max(1.0, validation_labels.sum())),
        "negative_weight_factor": float(factor),
    }
    log("class ratio: train %.2f negatives per positive, validation %.2f; negative weight factor %.2f (%s)" % (
        prior_summary["train_negatives_per_positive"], prior_summary["validation_negatives_per_positive"], factor,
        "applied to the training loss" if config.prior_match else "used for the train curves only"))
    train = TrainingArrays(raw_train, train_labels, weights, apply_prior_factor(np.ones(len(train_labels)), train_labels, factor))
    validation = TrainingArrays(raw_validation, validation_labels, np.ones(len(validation_labels)))
    monitor = PairMonitor.from_file(args.pair_monitor, builder) if args.pair_monitor else None
    log("architecture=%s seeds=%s epochs<=%d patience=%d" % (config.architecture, list(config.seeds), config.max_epochs, config.patience))
    result = EnsembleTrainer(config, builder, train, validation, monitor=monitor, log=log).run()

    training_dir = os.path.join(output, "training")
    seed_frame = pd.DataFrame(result.seed_history)
    ensemble_frame = pd.DataFrame(result.ensemble_history)
    os.makedirs(training_dir, exist_ok=True)
    seed_frame.to_csv(os.path.join(training_dir, "seed_history.csv"), index=False)
    ensemble_frame.to_csv(os.path.join(training_dir, "ensemble_history.csv"), index=False)
    plots.plot_training_curves(seed_frame, ensemble_frame, training_dir)
    write_json(os.path.join(training_dir, "training_summary.json"), {"config": config.to_dict(), "summary": result.summary, "data": overview, "class_ratio": prior_summary})

    validation_scalars, validation_categories = builder.transform(raw_validation)
    logits = result.model.predict_logits(validation_scalars, validation_categories)
    modes = assign_modes(raw_validation.is_direct_claim, raw_validation.lost_image_count > 0)
    calibrators = ModeCalibrators.fit(logits, validation.labels, modes)
    thresholds = compute_thresholds(calibrators.calibrate(logits, modes), validation.labels, modes)
    save_model_directory(os.path.join(output, "model"), result.model, builder, calibrators, thresholds, config)
    log("calibration: " + str({mode: info["kind"] for mode, info in calibrators.info.items()}))
    for message in calibrators.warnings():
        log("WARNING: " + message)
    log("thresholds: " + str({key: value for key, value in thresholds.items() if key not in ("targets", "validation_counts")}))

    evaluation_dir = os.path.join(output, "evaluation")
    frame = predict_table(result.model, builder, calibrators, tables["val"])
    report = evaluate_predictions(frame, thresholds)
    write_json(os.path.join(evaluation_dir, "validation_report.json"), report)
    report["scenarios"].to_csv(os.path.join(evaluation_dir, "validation_scenarios.csv"), index=False)
    frame.to_csv(os.path.join(evaluation_dir, "validation_predictions.csv"), index=False)
    plots.plot_reliability(frame, evaluation_dir)
    plots.plot_scenarios(report["scenarios"], evaluation_dir)
    calibrated = report["overall_calibrated"]
    log("validation (calibrated): pr_auc=%.4f roc_auc=%.4f log_loss=%.4f ece=%.4f recall@5=%.4f mrr=%.4f" % (
        calibrated["pr_auc"], calibrated["roc_auc"], calibrated["log_loss"], calibrated["ece"],
        report["ranking_normal_mode"]["recall_at_k"], report["ranking_normal_mode"]["mrr"]))

    behavior_dir = os.path.join(output, "behavior")
    try:
        templates = select_templates(tables["val"], raw_validation)
    except ValueError as error:
        log("behaviour tests skipped: %s" % error)
    else:
        behavior = run_behavior_tests(make_predictor(result.model, builder, calibrators), templates)
        write_json(os.path.join(behavior_dir, "behavior_report.json"), behavior)
        plots.plot_behavior(behavior, behavior_dir)
        for item in behavior["checks"]:
            log("behaviour check %-62s %s%s" % (item["name"], "pass" if item["passed"] else "FAIL", " (informational)" if item["informational"] else ""))

    if monitor is not None:
        outcome = monitor.finalize(os.path.join(output, "pair_monitor"), calibrators)
        log("pair monitor stages recorded: " + ", ".join(outcome["summary"]["stage"].tolist()))
    if args.export_onnx:
        path = export_onnx(result.model, os.path.join(output, "model", "mira_net.onnx"))
        log("ONNX model written to " + path)
        verify_onnx(result.model, builder, raw_validation, path, log)
    log("finished; outputs are in " + os.path.abspath(output))
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
