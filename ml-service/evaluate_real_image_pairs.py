from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path

PROJECT = Path(r"D:\LostLink\ml-service")
TEST_ROOT = Path(r"D:\LostLink\test_images")
LOST_DIR = TEST_ROOT / "lost"
FOUND_DIR = TEST_ROOT / "found"
RESULT_DIR = TEST_ROOT / "results"

CACHE_ROOT = Path(r"D:\LostLink\LostLink_AI_Cache")

os.environ["REMBG_HOME"] = str(CACHE_ROOT)
os.environ["TORCH_HOME"] = str(CACHE_ROOT / "torch")
os.environ["HF_HOME"] = str(CACHE_ROOT)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

sys.path.insert(0, str(PROJECT))

from image_pipeline.isnet_processor import remove_background
from image_pipeline.dinov2_processor import (
    extract_features,
    calculate_global_similarity,
    calculate_patch_similarity,
)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def get_images(folder: Path) -> list[dict]:
    images = []

    for path in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        match = re.fullmatch(r"(\d+)\.(\d+)", path.stem)

        if not match:
            raise ValueError(
                f"Invalid filename: {path.name}. "
                "Expected filename format: ItemID.PhotoID.jpg"
            )

        images.append({
            "path": path,
            "name": path.name,
            "item_id": int(match.group(1)),
            "photo_id": int(match.group(2)),
        })

    return images


def extract_one(image: dict, side: str) -> dict:
    path = image["path"]

    print(f"[{side}] ISNet -> DINOv2: {path.name}", flush=True)

    image_bytes = path.read_bytes()

    if not image_bytes:
        raise ValueError(f"Empty image file: {path.name}")

    foreground_png = remove_background(image_bytes)

    if not foreground_png:
        raise RuntimeError(f"ISNet returned empty output: {path.name}")

    features = extract_features(foreground_png)

    if features["model"] != "dinov2_vits14":
        raise RuntimeError(f"Unexpected model for {path.name}")

    if features["device"] != "cpu":
        raise RuntimeError(f"Unexpected device for {path.name}")

    if features["global_dimension"] != 384:
        raise RuntimeError(f"Unexpected global dimension for {path.name}")

    if features["patch_count"] != 256:
        raise RuntimeError(f"Unexpected patch count for {path.name}")

    if features["patch_dimension"] != 384:
        raise RuntimeError(f"Unexpected patch dimension for {path.name}")

    return {
        "global_embedding": features["global_embedding"],
        "patch_embeddings": features["patch_embeddings"],
        "foreground_size_bytes": len(foreground_png),
    }


def finite_number(value, label: str) -> float:
    result = float(value)

    if not math.isfinite(result):
        raise RuntimeError(f"Non-finite value detected: {label}")

    return result


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    lost_images = get_images(LOST_DIR)
    found_images = get_images(FOUND_DIR)

    if not lost_images or not found_images:
        raise RuntimeError("Both folders must contain supported image files.")

    expected_pairs = len(lost_images) * len(found_images)

    print("=== REAL IMAGE EVALUATION ===", flush=True)
    print(f"Lost images: {len(lost_images)}", flush=True)
    print(f"Found images: {len(found_images)}", flush=True)
    print(f"Expected pairs: {expected_pairs}", flush=True)
    print("Processing images sequentially. No database writes.", flush=True)

    feature_cache = {}

    for index, image in enumerate(lost_images, start=1):
        print(
            f"\nProcessing Lost image {index}/{len(lost_images)}",
            flush=True,
        )
        feature_cache[("Lost", image["name"])] = extract_one(image, "Lost")

    for index, image in enumerate(found_images, start=1):
        print(
            f"\nProcessing Found image {index}/{len(found_images)}",
            flush=True,
        )
        feature_cache[("Found", image["name"])] = extract_one(image, "Found")

    print("\n=== CALCULATING IMAGE PAIRS ===", flush=True)

    pair_rows = []
    positive_scores = defaultdict(list)
    negative_scores = defaultdict(list)
    ranking_data = []

    for lost in lost_images:
        lost_features = feature_cache[("Lost", lost["name"])]
        candidate_scores = []

        for found in found_images:
            found_features = feature_cache[("Found", found["name"])]

            global_score = finite_number(
                calculate_global_similarity(
                    lost_features["global_embedding"],
                    found_features["global_embedding"],
                ),
                "global_similarity",
            )

            patch_result = calculate_patch_similarity(
                lost_features["patch_embeddings"],
                found_features["patch_embeddings"],
            )

            local_score = finite_number(
                patch_result["mean_best_patch_similarity"],
                "local_similarity",
            )

            coverage_score = finite_number(
                patch_result["patch_match_coverage"],
                "patch_match_coverage",
            )

            is_positive = lost["item_id"] == found["item_id"]
            pair_type = "Positive" if is_positive else "Negative"

            scores = {
                "global_similarity": global_score,
                "local_similarity": local_score,
                "patch_match_coverage": coverage_score,
            }

            target = positive_scores if is_positive else negative_scores

            for key, value in scores.items():
                target[key].append(value)

            pair_rows.append({
                "lost_file": lost["name"],
                "found_file": found["name"],
                "lost_item_id": lost["item_id"],
                "found_item_id": found["item_id"],
                "pair_type": pair_type,
                **scores,
            })

            candidate_scores.append({
                "found_file": found["name"],
                "found_item_id": found["item_id"],
                "pair_type": pair_type,
                **scores,
            })

        candidate_scores.sort(
            key=lambda row: (
                row["global_similarity"],
                row["local_similarity"],
                row["patch_match_coverage"],
            ),
            reverse=True,
        )

        positive_positions = [
            index
            for index, candidate in enumerate(candidate_scores, start=1)
            if candidate["pair_type"] == "Positive"
        ]

        ranking_data.append({
            "lost_file": lost["name"],
            "lost_item_id": lost["item_id"],
            "has_positive": bool(positive_positions),
            "best_positive_rank": (
                min(positive_positions) if positive_positions else None
            ),
            "top1_is_positive": (
                bool(candidate_scores)
                and candidate_scores[0]["pair_type"] == "Positive"
            ),
            "top1_found_file": (
                candidate_scores[0]["found_file"] if candidate_scores else None
            ),
            "top1_global_similarity": (
                candidate_scores[0]["global_similarity"]
                if candidate_scores else None
            ),
        })

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = RESULT_DIR / f"real_image_pairs_{timestamp}.csv"
    summary_path = RESULT_DIR / f"real_image_summary_{timestamp}.json"
    ranking_path = RESULT_DIR / f"real_image_rankings_{timestamp}.csv"

    fieldnames = [
        "lost_file",
        "found_file",
        "lost_item_id",
        "found_item_id",
        "pair_type",
        "global_similarity",
        "local_similarity",
        "patch_match_coverage",
    ]

    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(pair_rows)

    ranking_fields = [
        "lost_file",
        "lost_item_id",
        "has_positive",
        "best_positive_rank",
        "top1_is_positive",
        "top1_found_file",
        "top1_global_similarity",
    ]

    with ranking_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=ranking_fields)
        writer.writeheader()
        writer.writerows(ranking_data)

    def describe(values: list[float]) -> dict:
        if not values:
            return {
                "count": 0,
                "mean": None,
                "minimum": None,
                "maximum": None,
            }

        return {
            "count": len(values),
            "mean": round(sum(values) / len(values), 6),
            "minimum": round(min(values), 6),
            "maximum": round(max(values), 6),
        }

    positive_count = sum(
        1 for row in pair_rows if row["pair_type"] == "Positive"
    )
    negative_count = len(pair_rows) - positive_count

    summary = {
        "status": "completed",
        "evaluation_type": "real_image_diagnostic_only",
        "timestamp": timestamp,
        "lost_image_count": len(lost_images),
        "found_image_count": len(found_images),
        "total_pair_count": len(pair_rows),
        "positive_pair_count": positive_count,
        "negative_pair_count": negative_count,
        "model": "dinov2_vits14",
        "device": "cpu",
        "pipeline": ["ISNet", "DINOv2"],
        "feature_dimensions": {
            "global": 384,
            "patch_count": 256,
            "patch": 384,
        },
        "positive_scores": {
            key: describe(values)
            for key, values in positive_scores.items()
        },
        "negative_scores": {
            key: describe(values)
            for key, values in negative_scores.items()
        },
        "ranking": {
            "lost_items_with_positive": sum(
                1 for row in ranking_data if row["has_positive"]
            ),
            "lost_items_without_positive": sum(
                1 for row in ranking_data if not row["has_positive"]
            ),
            "top1_positive_count": sum(
                1 for row in ranking_data if row["top1_is_positive"]
            ),
            "top1_evaluated_count": sum(
                1 for row in ranking_data if row["has_positive"]
            ),
        },
        "limitations": [
            "This is a diagnostic evaluation, not a validated production benchmark.",
            "DINOv2 scores are not calibrated MIRA-Net image features.",
            "MIRA-Net checkpoint and calibration were not modified.",
            "No database records were created or changed.",
            "Original image files were not modified.",
        ],
        "output_files": {
            "pair_scores_csv": str(csv_path),
            "lost_rankings_csv": str(ranking_path),
        },
    }

    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("\n=== EVALUATION COMPLETE ===")
    print(f"Total pairs: {len(pair_rows)}")
    print(f"Positive pairs: {positive_count}")
    print(f"Negative pairs: {negative_count}")

    for feature_name in (
        "global_similarity",
        "local_similarity",
        "patch_match_coverage",
    ):
        print(f"\n{feature_name}")
        print("Positive:", describe(positive_scores[feature_name]))
        print("Negative:", describe(negative_scores[feature_name]))

    print("\nRanking results:")
    print(json.dumps(summary["ranking"], indent=2))

    print("\nOutput files:")
    print(csv_path)
    print(ranking_path)
    print(summary_path)

    print("\nMIRA-Net was not modified.")
    print("Original images were not modified.")
    print("No database writes were performed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nEVALUATION FAILED")
        print(f"Error: {exc}")
        traceback.print_exc()
        sys.exit(1)
