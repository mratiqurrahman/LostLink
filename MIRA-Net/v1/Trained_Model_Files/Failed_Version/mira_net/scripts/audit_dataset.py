import argparse
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mira_net.audit import build_audit, frame_to_markdown
from mira_net.data import read_table, split_tables, table_overview


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Audit the pair table before training.")
    parser.add_argument("--data", required=True, help="path to the pair table (tab or comma separated)")
    parser.add_argument("--output-dir", default=os.path.join("reports", "dataset_audit"))
    return parser.parse_args(argv)


def write_report(audit, overview, dropped, directory):
    lines = ["# Dataset audit", ""]
    if dropped:
        lines += ["Columns removed on load: " + ", ".join(dropped), ""]
    lines += ["## Overview", "", frame_to_markdown(pd.DataFrame(overview["splits"])), ""]
    lines += ["## Integrity checks", ""]
    checks = pd.DataFrame(audit["validation"]["checks"])
    checks["passed"] = checks["passed"].map({True: "pass", False: "FAIL"})
    lines += [frame_to_markdown(checks), ""]
    lines += ["## Check 1: repeated physical pairs", ""]
    for key, value in audit["repeated_pairs"].items():
        lines.append("- %s: %s" % (key, value))
    lines.append("")
    lines += ["## Check 2: distance and time", ""]
    for name in (
        "distance_bins_all",
        "distance_bins_normal",
        "distance_bins_direct_claim",
        "time_bins_all",
        "abs_time_bins_normal",
        "abs_time_bins_direct_claim",
        "single_feature_auc",
        "scenario_distance_time_quantiles",
        "negative_scenarios_by_distance",
        "positive_scenarios_by_distance",
        "negative_scenarios_by_abs_time",
        "positive_scenarios_by_abs_time",
    ):
        lines += ["### " + name, "", frame_to_markdown(audit["distance_time"][name]), ""]
    lines += ["## Feature group ablation (gradient boosting, validation split)", "", frame_to_markdown(audit["feature_group_ablation"]), ""]
    lines += ["## Split structure", "", frame_to_markdown(audit["split_report"]), ""]
    for key, value in audit["split_summary"].items():
        lines.append("- %s: %s" % (key, value))
    lines += ["", "## Missing values", "", frame_to_markdown(audit["missing_values"]), ""]
    lines += ["### Masked similarity values", "", frame_to_markdown(audit["masked_values"]), ""]
    for key, value in audit["path_counts"].items():
        lines.append("- %s: %s" % (key, value))
    lines.append("")
    lines += ["## Label-pure sub-populations", "",
              "Cells with at least 30 rows and a positive rate of at least 0.6 (the overall positive rate is about 0.10). "
              "A cell like this lets a model read the label from a flag or a count instead of from matching evidence.", "",
              frame_to_markdown(audit["purity_scan"]), ""]
    lines += ["## Consistency checks", ""]
    for key, value in audit["consistency"].items():
        lines.append("- %s: %s" % (key, value))
    lines += ["", "## Language labels against description text", "", frame_to_markdown(audit["language_text"]), ""]
    lines += ["## Ranking structure (normal mode)", "", frame_to_markdown(audit["ranking_structure"]), ""]
    lines += ["## Data notes", ""]
    for key, value in audit["notes"].items():
        lines.append("- %s: %s" % (key, value))
    lines.append("")
    with open(os.path.join(directory, "dataset_audit.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    full_table, present = read_table(args.data, keep_forbidden=True)
    table = full_table.drop(columns=present) if present else full_table
    dropped = present
    tables = split_tables(table)
    audit = build_audit(table, tables, full_table)
    overview = table_overview(table)
    write_report(audit, overview, dropped, args.output_dir)
    for name, frame in audit["distance_time"].items():
        frame.to_csv(os.path.join(args.output_dir, name + ".csv"), index=False)
    audit["feature_group_ablation"].to_csv(os.path.join(args.output_dir, "feature_group_ablation.csv"), index=False)
    audit["purity_scan"].to_csv(os.path.join(args.output_dir, "label_pure_subpopulations.csv"), index=False)
    audit["missing_values"].to_csv(os.path.join(args.output_dir, "missing_values.csv"), index=False)
    audit["masked_values"].to_csv(os.path.join(args.output_dir, "masked_values.csv"), index=False)
    audit["split_report"].to_csv(os.path.join(args.output_dir, "split_report.csv"), index=False)
    audit["language_text"].to_csv(os.path.join(args.output_dir, "language_text_report.csv"), index=False)
    audit["ranking_structure"].to_csv(os.path.join(args.output_dir, "ranking_structure.csv"), index=False)
    summary = {
        "validation_passed": audit["validation"]["passed"],
        "checks": audit["validation"]["checks"],
        "repeated_pairs": audit["repeated_pairs"],
        "consistency": audit["consistency"],
        "split_summary": audit["split_summary"],
        "path_counts": audit["path_counts"],
        "unexpected_missing_columns": audit["missing_values"][audit["missing_values"]["verdict"] == "UNEXPECTED"]["column"].tolist(),
        "notes": audit["notes"],
        "overview": overview,
    }
    with open(os.path.join(args.output_dir, "audit_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("integrity checks passed: %s" % audit["validation"]["passed"])
    print("report written to " + os.path.join(args.output_dir, "dataset_audit.md"))
    return 0 if audit["validation"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
