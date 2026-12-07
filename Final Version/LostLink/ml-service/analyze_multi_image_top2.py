import csv
import json
import math
from pathlib import Path
from collections import defaultdict
from datetime import datetime

ROOT = Path(r"D:\LostLink\test_images\results")
SOURCE = ROOT / "real_image_pairs_20261206_040259.csv"
OUTPUT = ROOT / f"multi_image_top2_analysis_{datetime.now():%Y%m%d_%H%M%S}.json"

with SOURCE.open("r", newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

required = {
    "lost_file", "found_file", "lost_item_id",
    "found_item_id", "pair_type", "global_similarity"
}
if not rows or not required.issubset(rows[0]):
    raise RuntimeError("CSV is empty or required columns are missing.")

groups = defaultdict(list)
lost_files = defaultdict(set)
lost_labels = {}

for row in rows:
    lost_id = row["lost_item_id"]
    found_id = row["found_item_id"]
    score = float(row["global_similarity"])

    if not math.isfinite(score):
        raise RuntimeError("Non-finite similarity score found.")

    groups[(lost_id, found_id)].append({
        "lost_file": row["lost_file"],
        "found_file": row["found_file"],
        "score": score,
        "pair_type": row["pair_type"],
    })
    lost_files[lost_id].add(row["lost_file"])
    lost_labels[lost_id] = None

item_pairs = []

for (lost_id, found_id), candidates in groups.items():
    candidates.sort(key=lambda x: x["score"], reverse=True)

    selected = []
    used_lost = set()
    used_found = set()

    for pair in candidates:
        if pair["lost_file"] in used_lost:
            continue
        if pair["found_file"] in used_found:
            continue

        selected.append(pair)
        used_lost.add(pair["lost_file"])
        used_found.add(pair["found_file"])

        if len(selected) == 2:
            break

    score = sum(p["score"] for p in selected) / len(selected)
    positive = lost_id == found_id

    item_pairs.append({
        "lost_item_id": lost_id,
        "found_item_id": found_id,
        "label": "Positive" if positive else "Negative",
        "selected_pair_count": len(selected),
        "top2_average_global_similarity": score,
        "selected_pairs": selected,
    })

by_lost = defaultdict(list)
for item_pair in item_pairs:
    by_lost[item_pair["lost_item_id"]].append(item_pair)

rank_results = []
for lost_id, candidates in by_lost.items():
    candidates.sort(
        key=lambda x: x["top2_average_global_similarity"],
        reverse=True
    )
    positive_ranks = [
        index for index, item in enumerate(candidates, 1)
        if item["label"] == "Positive"
    ]

    rank_results.append({
        "lost_item_id": lost_id,
        "has_positive_candidate": bool(positive_ranks),
        "best_positive_rank": min(positive_ranks) if positive_ranks else None,
        "top_candidates": candidates[:3],
    })

evaluated = [x for x in rank_results if x["has_positive_candidate"]]
top1 = sum(x["best_positive_rank"] == 1 for x in evaluated)
mrr = (
    sum(1 / x["best_positive_rank"] for x in evaluated) / len(evaluated)
    if evaluated else 0
)

positive_scores = [
    x["top2_average_global_similarity"]
    for x in item_pairs if x["label"] == "Positive"
]
negative_scores = [
    x["top2_average_global_similarity"]
    for x in item_pairs if x["label"] == "Negative"
]

threshold_results = []
for threshold in sorted(set(positive_scores + negative_scores)):
    tp = sum(s >= threshold for s in positive_scores)
    fp = sum(s >= threshold for s in negative_scores)
    fn = len(positive_scores) - tp
    tn = len(negative_scores) - fp

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    threshold_results.append({
        "threshold": threshold,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    })

best_f1 = max(threshold_results, key=lambda x: x["f1"]) if threshold_results else None

report = {
    "method": "Greedy top-2 unique image pairs per Lost-Found item pair",
    "source_csv": str(SOURCE),
    "total_image_pairs": len(rows),
    "total_item_pairs": len(item_pairs),
    "positive_item_pairs": len(positive_scores),
    "negative_item_pairs": len(negative_scores),
    "top2_positive_mean": (
        sum(positive_scores) / len(positive_scores) if positive_scores else None
    ),
    "top2_negative_mean": (
        sum(negative_scores) / len(negative_scores) if negative_scores else None
    ),
    "best_f1_threshold_same_dataset": best_f1,
    "ranking": {
        "lost_items_with_positive": len(evaluated),
        "lost_items_without_positive": len(rank_results) - len(evaluated),
        "top1_positive_count": top1,
        "top1_accuracy": top1 / len(evaluated) if evaluated else None,
        "mean_reciprocal_rank": mrr,
        "items": rank_results,
    },
    "item_pair_details": item_pairs,
    "warning": (
        "Exploratory analysis on the same dataset used to choose the threshold. "
        "Not independent validation and not MIRA-Net inference."
    ),
}

OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("=== MULTI-IMAGE TOP-2 ANALYSIS ===")
print(f"Image pairs: {len(rows)}")
print(f"Item pairs: {len(item_pairs)}")
print(f"Positive item pairs: {len(positive_scores)}")
print(f"Negative item pairs: {len(negative_scores)}")
print(f"Positive mean: {report['top2_positive_mean']}")
print(f"Negative mean: {report['top2_negative_mean']}")
print("Best F1 threshold:", json.dumps(best_f1, indent=2))
print("Ranking:", json.dumps(report["ranking"], indent=2))
print("Report:", OUTPUT)
