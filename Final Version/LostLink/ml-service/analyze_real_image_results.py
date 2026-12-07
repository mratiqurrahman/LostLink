import csv
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

RESULT_DIR = Path(r"D:\LostLink\test_images\results")


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def auc_score(labels, scores):
    positives = sum(labels)
    negatives = len(labels) - positives

    if positives == 0 or negatives == 0:
        return None

    ordered = sorted(zip(scores, labels), key=lambda x: x[0])
    rank_sum = 0.0
    index = 0

    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1

        average_rank = ((index + 1) + end) / 2.0
        positive_ties = sum(label for _, label in ordered[index:end])
        rank_sum += average_rank * positive_ties
        index = end

    return (rank_sum - positives * (positives + 1) / 2) / (
        positives * negatives
    )


def average_precision(labels, scores):
    total_positive = sum(labels)

    if total_positive == 0:
        return None

    ordered = sorted(
        zip(scores, labels),
        key=lambda x: x[0],
        reverse=True,
    )

    found = 0
    precision_sum = 0.0
    index = 0

    while index < len(ordered):
        score = ordered[index][0]
        end = index

        while end < len(ordered) and ordered[end][0] == score:
            end += 1

        group = ordered[index:end]
        group_positive = sum(label for _, label in group)

        if group_positive:
            for offset in range(1, group_positive + 1):
                found_at_rank = found + offset
                precision_sum += found_at_rank / (index + offset)

        found += group_positive
        index = end

    return precision_sum / total_positive


def threshold_metrics(labels, scores, threshold):
    predictions = [score >= threshold for score in scores]

    tp = sum(p and y == 1 for p, y in zip(predictions, labels))
    fp = sum(p and y == 0 for p, y in zip(predictions, labels))
    fn = sum((not p) and y == 1 for p, y in zip(predictions, labels))
    tn = sum((not p) and y == 0 for p, y in zip(predictions, labels))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
    }


def evaluate_feature(rows, feature):
    labels = [1 if row["pair_type"] == "Positive" else 0 for row in rows]
    scores = [float(row[feature]) for row in rows]

    if not all(math.isfinite(score) for score in scores):
        raise ValueError(f"Non-finite score in {feature}")

    unique = sorted(set(scores))
    thresholds = []

    if unique:
        thresholds.append(unique[0] - 1e-12)
        thresholds.extend(
            (unique[i] + unique[i + 1]) / 2
            for i in range(len(unique) - 1)
        )
        thresholds.append(unique[-1] + 1e-12)

    candidates = [
        threshold_metrics(labels, scores, threshold)
        for threshold in thresholds
    ]

    best_f1 = max(candidates, key=lambda x: (
        x["f1"], x["precision"], x["specificity"]
    ))

    best_youden = max(candidates, key=lambda x: (
        x["recall"] + x["specificity"] - 1,
        x["specificity"]
    ))

    return {
        "auc": auc_score(labels, scores),
        "average_precision": average_precision(labels, scores),
        "best_f1_threshold": best_f1,
        "best_youden_threshold": best_youden,
        "positive_mean": sum(
            score for score, label in zip(scores, labels) if label
        ) / sum(labels),
        "negative_mean": sum(
            score for score, label in zip(scores, labels) if not label
        ) / (len(labels) - sum(labels)),
    }


def ranking_metrics(rows, feature):
    groups = defaultdict(list)

    for row in rows:
        groups[row["lost_file"]].append(row)

    evaluated = 0
    top1 = 0
    reciprocal_rank_sum = 0.0
    recall_at_5 = 0
    recall_at_10 = 0
    no_positive = 0
    no_positive_top_score = []

    for lost_file, candidates in groups.items():
        candidates.sort(
            key=lambda row: float(row[feature]),
            reverse=True,
        )

        positive_ranks = [
            index
            for index, row in enumerate(candidates, start=1)
            if row["pair_type"] == "Positive"
        ]

        if not positive_ranks:
            no_positive += 1
            if candidates:
                no_positive_top_score.append({
                    "lost_file": lost_file,
                    "top_found_file": candidates[0]["found_file"],
                    "top_score": float(candidates[0][feature]),
                })
            continue

        evaluated += 1
        best_rank = min(positive_ranks)

        if best_rank == 1:
            top1 += 1

        reciprocal_rank_sum += 1 / best_rank

        if best_rank <= 5:
            recall_at_5 += 1

        if best_rank <= 10:
            recall_at_10 += 1

    return {
        "lost_items_with_positive": evaluated,
        "lost_items_without_positive": no_positive,
        "top1_positive": top1,
        "top1_accuracy": top1 / evaluated if evaluated else None,
        "mean_reciprocal_rank": (
            reciprocal_rank_sum / evaluated if evaluated else None
        ),
        "recall_at_5": recall_at_5 / evaluated if evaluated else None,
        "recall_at_10": recall_at_10 / evaluated if evaluated else None,
        "unmatched_top_candidates": no_positive_top_score,
    }


def rounded(value):
    return round(value, 6) if value is not None else None


def main():
    pair_path = Path(r"D:\\LostLink\\test_images\\results\\real_image_pairs_20261206_040259.csv")
    ranking_path = Path(r"D:\\LostLink\\test_images\\results\\real_image_rankings_20261206_040259.csv")

    rows = read_csv(pair_path)
    ranking_rows = read_csv(ranking_path)

    expected_features = [
        "global_similarity",
        "local_similarity",
        "patch_match_coverage",
    ]

    positive_count = sum(row["pair_type"] == "Positive" for row in rows)
    negative_count = len(rows) - positive_count

    report = {
        "status": "completed",
        "pair_csv": str(pair_path),
        "ranking_csv": str(ranking_path),
        "total_pairs": len(rows),
        "positive_pairs": positive_count,
        "negative_pairs": negative_count,
        "positive_prevalence": positive_count / len(rows),
        "features": {},
        "ranking_by_feature": {},
        "interpretation_notes": [
            "Threshold metrics are measured on this same dataset.",
            "They are exploratory and not an independent validation result.",
            "Average precision is sensitive to the positive/negative class ratio.",
            "Filename item IDs define the pair labels.",
            "DINOv2 features are not calibrated MIRA-Net inputs.",
        ],
    }

    for feature in expected_features:
        result = evaluate_feature(rows, feature)
        result["best_f1_threshold"] = {
            key: rounded(value) if isinstance(value, float) else value
            for key, value in result["best_f1_threshold"].items()
        }
        result["best_youden_threshold"] = {
            key: rounded(value) if isinstance(value, float) else value
            for key, value in result["best_youden_threshold"].items()
        }
        result["auc"] = rounded(result["auc"])
        result["average_precision"] = rounded(result["average_precision"])
        result["positive_mean"] = rounded(result["positive_mean"])
        result["negative_mean"] = rounded(result["negative_mean"])

        report["features"][feature] = result
        report["ranking_by_feature"][feature] = ranking_metrics(
            rows, feature
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = RESULT_DIR / f"real_image_analysis_{timestamp}.json"

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print("=== DINOv2 REAL IMAGE ANALYSIS ===")
    print(f"Total pairs: {len(rows)}")
    print(f"Positive: {positive_count}")
    print(f"Negative: {negative_count}")
    print(f"Positive prevalence: {positive_count / len(rows):.4f}")

    for feature in expected_features:
        result = report["features"][feature]
        ranking = report["ranking_by_feature"][feature]

        print(f"\n=== {feature} ===")
        print(f"ROC-AUC: {result['auc']}")
        print(f"Average Precision: {result['average_precision']}")
        print(f"Positive mean: {result['positive_mean']}")
        print(f"Negative mean: {result['negative_mean']}")
        print("Best F1 threshold:")
        print(json.dumps(result["best_f1_threshold"], indent=2))
        print("Best Youden threshold:")
        print(json.dumps(result["best_youden_threshold"], indent=2))
        print("Ranking:")
        print(json.dumps(ranking, indent=2))

    print("\nAnalysis report:")
    print(output_path)
    print("\nNo source images, application code, database, or MIRA-Net files were modified.")


if __name__ == "__main__":
    main()

