import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mira_net import plots
from mira_net.data import read_table, split_tables
from mira_net.evaluation import bootstrap_intervals, evaluate_predictions, predict_table
from mira_net.inference import MiraNetPredictor
from mira_net.io_utils import write_json

LOCK_FILE = "test_evaluation_lock.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a trained MIRA-Net on one split.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--model-dir", default=os.path.join("outputs", "model"))
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--allow-repeat", action="store_true", help="allow a second look at the test split")
    parser.add_argument("--bootstrap", type=int, default=200, help="resampling repeats for confidence intervals, 0 to skip")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    lock_path = os.path.join(args.model_dir, LOCK_FILE)
    if args.split == "test" and os.path.exists(lock_path) and not args.allow_repeat:
        print("The test split was already evaluated for this model (%s)." % lock_path)
        print("Use it only once after all decisions are final, or pass --allow-repeat to override.")
        return 3
    predictor = MiraNetPredictor.load(args.model_dir)
    table, _ = read_table(args.data)
    tables = split_tables(table)
    part = tables[args.split]
    if len(part) == 0:
        print("the selected split has no rows")
        return 2
    output = args.output_dir or os.path.join(os.path.dirname(os.path.abspath(args.model_dir)), "evaluation_" + args.split)
    frame = predict_table(predictor.model, predictor.builder, predictor.calibrators, part)
    report = evaluate_predictions(frame, predictor.thresholds)
    if args.bootstrap > 0:
        report["bootstrap_calibrated"] = bootstrap_intervals(frame, frame["lost_physical_item_id"].to_numpy(), repeats=args.bootstrap)
    write_json(os.path.join(output, "%s_report.json" % args.split), report)
    report["scenarios"].to_csv(os.path.join(output, "%s_scenarios.csv" % args.split), index=False)
    frame.to_csv(os.path.join(output, "%s_predictions.csv" % args.split), index=False)
    plots.plot_reliability(frame, output)
    plots.plot_scenarios(report["scenarios"], output)
    calibrated = report["overall_calibrated"]
    print("%s split: rows=%d positives=%d" % (args.split, calibrated["rows"], calibrated["positives"]))
    print("pr_auc=%.4f roc_auc=%.4f log_loss=%.4f brier=%.4f ece=%.4f" % (
        calibrated["pr_auc"], calibrated["roc_auc"], calibrated["log_loss"], calibrated["brier"], calibrated["ece"]))
    ranking = report["ranking_normal_mode"]
    print("normal mode ranking: recall@%d=%.4f mrr=%.4f groups=%d" % (ranking["k"], ranking["recall_at_k"], ranking["mrr"], ranking["groups"]))
    for mode, values in report["by_calibration_mode"].items():
        print("%-13s pr_auc=%.4f roc_auc=%.4f ece=%.4f rows=%d" % (mode, values["pr_auc"], values["roc_auc"], values["ece"], values["rows"]))
    if "bootstrap_calibrated" in report:
        interval = report["bootstrap_calibrated"]
        for name in ("roc_auc", "pr_auc", "recall_at_5", "mrr"):
            print("%-12s %.4f  (95%% interval %.4f to %.4f, resampling %d lost items)" % (
                name, interval[name]["estimate"], interval[name]["lower"], interval[name]["upper"], interval["resampling_units"]))
    if args.split == "test":
        write_json(lock_path, {"evaluated_at_unix": time.time(), "rows": calibrated["rows"]})
    print("report written to " + output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
