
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


SIZE = 256


def make_image(
    shape: str,
    color: tuple[int, int, int],
    position: tuple[int, int],
    object_size: int = 130,
    background=(127, 127, 127, 0),
) -> bytes:
    image = Image.new("RGBA", (SIZE, SIZE), background)
    draw = ImageDraw.Draw(image)

    x, y = position
    half = object_size // 2
    bounds = (x - half, y - half, x + half, y + half)

    if shape == "rectangle":
        draw.rectangle(bounds, fill=(*color, 255))
    elif shape == "ellipse":
        draw.ellipse(bounds, fill=(*color, 255))
    elif shape == "triangle":
        draw.polygon(
            [
                (x, y - half),
                (x - half, y + half),
                (x + half, y + half),
            ],
            fill=(*color, 255),
        )
    else:
        raise ValueError("Unsupported test shape.")

    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def summarize(values):
    return {
        "count": len(values),
        "mean": round(statistics.mean(values), 4),
        "minimum": round(min(values), 4),
        "maximum": round(max(values), 4),
    }


def main():
    test_images = {
        "rectangle_original": make_image(
            "rectangle", (30, 80, 220), (128, 128), 130
        ),
        "rectangle_shifted": make_image(
            "rectangle", (30, 80, 220), (145, 118), 130
        ),
        "rectangle_smaller": make_image(
            "rectangle", (30, 80, 220), (128, 128), 95
        ),
        "rectangle_color_change": make_image(
            "rectangle", (220, 80, 30), (128, 128), 130
        ),
        "ellipse_same_color": make_image(
            "ellipse", (30, 80, 220), (128, 128), 130
        ),
        "triangle_different_color": make_image(
            "triangle", (30, 180, 70), (128, 128), 130
        ),
    }

    features = {}

    for name, image_bytes in test_images.items():
        print("Extracting:", name)
        features[name] = extract_features(image_bytes)

    same_object_pairs = [
        ("rectangle_original", "rectangle_shifted"),
        ("rectangle_original", "rectangle_smaller"),
        ("rectangle_original", "rectangle_color_change"),
    ]

    different_object_pairs = [
        ("rectangle_original", "ellipse_same_color"),
        ("rectangle_original", "triangle_different_color"),
    ]

    def compare_pairs(pairs):
        global_scores = []
        patch_scores = []
        coverage_scores = []

        for name_a, name_b in pairs:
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

            global_scores.append(global_score)
            patch_scores.append(
                patch_result["mean_best_patch_similarity"]
            )
            coverage_scores.append(
                patch_result["patch_match_coverage"]
            )

            print(
                f"{name_a} vs {name_b}: "
                f"global={global_score:.4f}, "
                f"patch={patch_result['mean_best_patch_similarity']:.4f}, "
                f"coverage={patch_result['patch_match_coverage']:.4f}"
            )

        return {
            "global": summarize(global_scores),
            "patch": summarize(patch_scores),
            "coverage": summarize(coverage_scores),
        }

    print("\n=== SAME OBJECT VARIATIONS ===")
    same_results = compare_pairs(same_object_pairs)

    print("\n=== DIFFERENT OBJECTS ===")
    different_results = compare_pairs(different_object_pairs)

    print("\n=== SUMMARY ===")
    print("Same-object results:", same_results)
    print("Different-object results:", different_results)

    print("\n=== INITIAL DIAGNOSTIC INTERPRETATION ===")

    same_mean = same_results["global"]["mean"]
    different_mean = different_results["global"]["mean"]

    print("Same-object global mean:", same_mean)
    print("Different-object global mean:", different_mean)
    print("Mean separation:", round(same_mean - different_mean, 4))

    if same_mean > different_mean:
        print("Initial observation: same-object mean is higher.")
    else:
        print("Initial observation: distributions overlap or reverse.")

    print(
        "This is a synthetic diagnostic only. "
        "It does not establish real-world accuracy or MIRA-Net compatibility."
    )


if __name__ == "__main__":
    main()
