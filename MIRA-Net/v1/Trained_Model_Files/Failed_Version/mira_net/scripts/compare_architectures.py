import argparse
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mira_net.audit import frame_to_markdown, purity_scan
from mira_net.comparison import default_candidates, run_comparison
from mira_net.data import read_table, split_tables

VIOLATION_LIMIT = 0.001
PR_AUC_TOLERANCE = 0.01
VIOLATION_COLUMNS = (
    "violation_time",
    "violation_image",
    "violation_description",
    "violation_subcategory",
    "violation_image_count",
)
SEED_POOL = (11, 23, 37, 41, 53)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compare candidate architectures on the validation split only.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", default=os.path.join("reports", "architecture_comparison"))
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds per network candidate (1-5)")
    return parser.parse_args(argv)


def shortcut_flags(table):
    scan = purity_scan(table)
    flags = set()
    for _, row in scan.iterrows():
        names = row["features"].split(" + ")
        values = str(row["values"]).split(" + ")
        if "language_cross" in names and values[names.index("language_cross")] == "1":
            flags.add("language_flag")
    return flags


def eligible_rows(frame, flags):
    mask = frame["violation_distance"] <= VIOLATION_LIMIT
    for column in VIOLATION_COLUMNS:
        mask = mask & (frame[column] <= VIOLATION_LIMIT)
    if "language_flag" in flags:
        mask = mask & (frame["language_mode"] != "flag")
    return frame[mask]


def recommend(frame, flags=frozenset()):
    networks = eligible_rows(frame[frame["kind"] == "network"], flags)
    if networks.empty:
        return None
    best = float(networks["val_pr_auc"].max())
    for _, row in networks.iterrows():
        if float(row["val_pr_auc"]) >= best - PR_AUC_TOLERANCE:
            return str(row["candidate"])
    return None


def reference_ceiling(frame, flags=frozenset()):
    others = eligible_rows(frame[frame["kind"] != "network"], flags)
    if others.empty:
        return None
    best = others.sort_values("val_pr_auc", ascending=False).iloc[0]
    return {"candidate": str(best["candidate"]), "val_pr_auc": float(best["val_pr_auc"])}


def write_markdown(frame, recommended, ceiling, flags, path):
    columns = [
        "candidate", "val_pr_auc", "val_roc_auc", "val_log_loss", "recall_at_5", "mrr", "normal_mode_pr_auc", "direct_claim_pr_auc",
        "matched_pr_auc", "shift_pr_auc_change", "violation_distance", "violation_time", "violation_image", "violation_description",
        "violation_subcategory", "violation_image_count",
    ]
    lines = [
        "# Architecture comparison (validation split only)",
        "",
        "Columns: violation_* is the share of counterfactual probes in which moving the evidence in the less favourable direction "
        "(farther, later, lower similarity) raised the predicted probability. shift_pr_auc_change is the PR-AUC change when similarity "
        "values are shifted by a fixed drift. matched_pr_auc reweights negatives to the positives' distance and time cell distribution.",
        "",
        frame_to_markdown(frame[columns]),
        "",
        "Selection rule: among neural network candidates whose violation shares are all at most %.3f, take the first candidate in the list "
        "whose validation PR-AUC is within %.2f of the best such candidate." % (VIOLATION_LIMIT, PR_AUC_TOLERANCE),
        "",
        "Recommended candidate: %s" % (recommended if recommended else "none satisfied the rule"),
        "",
        "Candidates excluded because the audit found a label-pure sub-population for their input: %s" % (
            "standalone language flag (candidates with language_mode flag)" if "language_flag" in flags else "none"),
        "",
        "Best direction-constrained non-network reference: %s" % (
            "%s (validation PR-AUC %.4f)" % (ceiling["candidate"], ceiling["val_pr_auc"]) if ceiling else "none"),
        "",
        "## Candidate descriptions",
        "",
    ]
    for _, row in frame.iterrows():
        lines.append("- %s: %s" % (row["candidate"], row["description"]))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    table, _ = read_table(args.data)
    tables = split_tables(table)
    flags = shortcut_flags(table)
    seeds = SEED_POOL[: max(1, min(args.seeds, len(SEED_POOL)))]
    rows = run_comparison(tables, default_candidates(seeds))
    frame = pd.DataFrame(rows)
    recommended = recommend(frame, flags)
    ceiling = reference_ceiling(frame, flags)
    frame.to_csv(os.path.join(args.output_dir, "architecture_comparison.csv"), index=False)
    with open(os.path.join(args.output_dir, "architecture_comparison.json"), "w", encoding="utf-8") as handle:
        json.dump({"recommended": recommended, "reference_ceiling": ceiling, "shortcut_flags": sorted(flags), "rows": rows}, handle, indent=2)
    write_markdown(frame, recommended, ceiling, flags, os.path.join(args.output_dir, "architecture_comparison.md"))
    print(frame[["candidate", "val_pr_auc", "val_roc_auc", "recall_at_5", "mrr", "violation_distance", "violation_time"]].round(4).to_string(index=False))
    print("recommended: %s" % recommended)
    print("reference ceiling: %s" % ceiling)
    return 0


if __name__ == "__main__":
    sys.exit(main())
