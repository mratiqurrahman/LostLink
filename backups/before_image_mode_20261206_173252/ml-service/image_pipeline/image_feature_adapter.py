from __future__ import annotations

import math
from typing import Any

from image_pipeline.dinov2_processor import (
    calculate_global_similarity,
    calculate_patch_similarity,
    extract_features,
)


def extract_pair_diagnostics(
    image_a: bytes,
    image_b: bytes,
) -> dict[str, Any]:
    """
    Extract diagnostic DINOv2 similarity values for two images.

    These values are not calibrated MIRA-Net image features.
    They must not be passed into MIRA-Net without separate validation.
    """

    if not image_a or not image_b:
        raise ValueError("Both image inputs are required.")

    # Each extraction loads and unloads DINOv2 independently.
    # This keeps CPU/RAM usage sequential.
    features_a = extract_features(image_a)
    features_b = extract_features(image_b)

    if features_a["model"] != features_b["model"]:
        raise RuntimeError("DINOv2 model mismatch.")

    if features_a["global_dimension"] != 384:
        raise RuntimeError("Unexpected global embedding dimension.")

    if features_b["global_dimension"] != 384:
        raise RuntimeError("Unexpected global embedding dimension.")

    if features_a["patch_count"] != 256:
        raise RuntimeError("Unexpected patch count.")

    if features_b["patch_count"] != 256:
        raise RuntimeError("Unexpected patch count.")

    global_similarity = calculate_global_similarity(
        features_a["global_embedding"],
        features_b["global_embedding"],
    )

    patch_results = calculate_patch_similarity(
        features_a["patch_embeddings"],
        features_b["patch_embeddings"],
    )

    local_similarity = patch_results["mean_best_patch_similarity"]
    patch_coverage = patch_results["patch_match_coverage"]

    values = {
        "global_similarity": global_similarity,
        "local_similarity": local_similarity,
        "patch_match_coverage": patch_coverage,
    }

    if not all(math.isfinite(value) for value in values.values()):
        raise RuntimeError("A diagnostic feature is not finite.")

    if not -1.0 <= global_similarity <= 1.0:
        raise RuntimeError("Global similarity is outside its valid range.")

    if not -1.0 <= local_similarity <= 1.0:
        raise RuntimeError("Local similarity is outside its valid range.")

    if not 0.0 <= patch_coverage <= 1.0:
        raise RuntimeError("Patch coverage is outside its valid range.")

    return {
        "status": "ok",
        "model": features_a["model"],
        "device": "cpu",
        "diagnostic_only": True,
        "mira_net_compatible": False,
        "features": values,
        "dimensions": {
            "global": 384,
            "patch_count": 256,
            "patch": 384,
        },
    }
