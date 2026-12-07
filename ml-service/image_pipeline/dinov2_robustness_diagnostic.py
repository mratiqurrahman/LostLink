
from __future__ import annotations

import io
import itertools
import statistics

from PIL import Image, ImageDraw

from image_pipeline.dinov2_processor import (
    extract_features,
    calculate_global_similarity,
    calculate_patch_similarity,
)


SIZE = 224
CENTER = (112, 112)

OBJECTS = {
    "rectangle": "rectangle",
    "ellipse": "ellipse",
    "triangle": "triangle",
    "diamond": "diamond",
}

COLORS = {
    "blue": (30, 80, 220),
    "red": (220, 60, 50),
    "green": (40, 170, 80),
    "yellow": (220, 190, 40),
}


def create_image(
    shape: str,
    color: tuple[int, int, int],
    position: tuple[int, int],
    size: int,
    background=(127, 127, 127, 0),
) -> bytes:
    image = Image.new("RGBA", (SIZE, SIZE), background)
    draw = ImageDraw.Draw(image)

    x, y = position
    half = size // 2

    if shape == "rectangle":
        draw.rectangle(
            (x - half, y - half, x + half, y + half),
            fill=(*color, 255),
        )

    elif shape == "ellipse":
        draw.ellipse(
            (x - half, y - half, x + half, y + half),
            fill=(*color, 255),
        )

    elif shape == "triangle":
        draw.polygon(
            [
                (x, y - half),
                (x - half, y + half),
                (x + half, y + half),
            ],
            fill=(*color, 255),
        )

    elif shape == "diamond":
        draw.polygon(
            [
                (x, y - half),
                (x + half, y),
                (x, y + half),
                (x - half, y),
            ],
            fill=(*color, 255),
        )

    else:
        raise ValueError("Unsupported shape.")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def build_dataset():
    dataset = {}

    variations = [
        ("blue", CENTER, 120),
        ("red", (100, 112), 120),
        ("green", (124, 124), 95),
        ("yellow", (112, 100), 145),
    ]

    for object_name, shape in OBJECTS.items():
        for index, (color_name, position, size) in enumerate(variations):
            image_name = f"{object_name}_{index + 1}"

            dataset[image_name] = {
                "object_id": object_name,
                "image": create_image(
                    shape,
                    COLORS[color_name],
                    position,
                    size,
                ),
            }

    return dataset


def summarize(values):
    return {
        "count": len(values),
        "mean": round(statistics.mean(values), 4),
        "minimum": round(min(values), 4),
        "maximum": round(max(values), 4),
    }


def main():
    dataset = build_dataset()
    features = {}

    print("Total synthetic images:", len(dataset))

    for name, item in dataset.items():
        print("Extracting:", name)
        features[name] = extract_features(item["image"])

    positive_global = []
    negative_global = []

    positive_patch = []
    negative_patch = []

    positive_coverage = []
    negative_coverage = []

    positive_pairs = []
    negative_pairs = []

    names = list(dataset.keys())

    for name_a, name_b in itertools.combinations(names, 2):
        same_object = (
            dataset[name_a]["object_id"]
            == dataset[name_b]["object_id"]
        )

        a = features[name_a]
        b = features[name_b]

        global_score = calculate_global_similarity(
            a["global_embedding"],
            b["global_embedding"],
        )

        patch_result = calculate_patch_similarity(
            a["patch_embeddings"],
            b["patch_embeddings"],
        )

        if same_object:
            positive_global.append(global_score)
            positive_patch.append(
                patch_result["mean_best_patch_similarity"]
            )
            positive_coverage.append(
                patch_result["patch_match_coverage"]
            )
            positive_pairs.append((name_a, name_b, global_score))

        else:
            negative_global.append(global_score)
            negative_patch.append(
                patch_result["mean_best_patch_similarity"]
            )
            negative_coverage.append(
                patch_result["patch_match_coverage"]
            )
            negative_pairs.append((name_a, name_b, global_score))

    print("\n=== GLOBAL SIMILARITY ===")
    print("Same object:", summarize(positive_global))
    print("Different objects:", summarize(negative_global))

    print("\n=== PATCH SIMILARITY ===")
    print("Same object:", summarize(positive_patch))
    print("Different objects:", summarize(negative_patch))

    print("\n=== PATCH COVERAGE ===")
    print("Same object:", summarize(positive_coverage))
    print("Different objects:", summarize(negative_coverage))

    print("\n=== GLOBAL FALSE-MATCH CHECK ===")

    negative_sorted = sorted(
        negative_pairs,
        key=lambda item: item[2],
        reverse=True,
    )

    print("Top 5 different-object similarities:")

    for name_a, name_b, score in negative_sorted[:5]:
        print(f"{name_a} vs {name_b}: {score:.4f}")

    positive_sorted = sorted(
        positive_pairs,
        key=lambda item: item[2],
    )

    print("\nLowest 5 same-object similarities:")

    for name_a, name_b, score in positive_sorted[:5]:
        print(f"{name_a} vs {name_b}: {score:.4f}")

    positive_mean = statistics.mean(positive_global)
    negative_mean = statistics.mean(negative_global)

    print("\n=== SUMMARY ===")
    print("Positive pair count:", len(positive_global))
    print("Negative pair count:", len(negative_global))
    print(
        "Global mean separation:",
        round(positive_mean - negative_mean, 4),
    )

    overlap_count = sum(
        negative >= min(positive_global)
        for negative in negative_global
    )

    print(
        "Negative pairs at or above lowest positive score:",
        overlap_count,
    )

    print(
        "Synthetic diagnostic only. "
        "No real-world accuracy or MIRA-Net compatibility is established."
    )


if __name__ == "__main__":
    main()
