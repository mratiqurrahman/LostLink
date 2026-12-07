
from __future__ import annotations

import gc
import io
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


MODEL_NAME = "dinov2_vits14"
IMAGE_SIZE = 224
PATCH_SIZE = 14
EMBEDDING_DIM = 384

CACHE_ROOT = Path(
    os.getenv(
        "TORCH_HOME",
        r"D:\LostLink\LostLink_AI_Cache\torch",
    )
)

MODEL_LOCK = threading.Lock()
INFERENCE_LOCK = threading.Lock()

_model = None


def _load_model():
    global _model

    with MODEL_LOCK:
        if _model is not None:
            return _model

        torch.set_num_threads(
            max(1, min(2, os.cpu_count() or 1))
        )

        torch.hub.set_dir(str(CACHE_ROOT))

        _model = torch.hub.load(
            "facebookresearch/dinov2",
            MODEL_NAME,
            pretrained=True,
            trust_repo=True,
        )

        _model = _model.cpu().eval()

        return _model


def _unload_model_locked() -> None:
    """Release the DINOv2 model while INFERENCE_LOCK is held."""
    global _model

    with MODEL_LOCK:
        model = _model
        _model = None

    if model is not None:
        del model

    gc.collect()


def unload_model() -> None:
    """Safely unload DINOv2 after inference."""
    with INFERENCE_LOCK:
        _unload_model_locked()


def _prepare_image(image_bytes: bytes) -> torch.Tensor:
    if not image_bytes:
        raise ValueError("Image data is empty.")

    if len(image_bytes) > 40 * 1024 * 1024:
        raise ValueError("Image exceeds the 40 MB processing limit.")

    with Image.open(io.BytesIO(image_bytes)) as source:
        source.load()

        if source.format not in {"PNG", "JPEG", "WEBP"}:
            raise ValueError("Only PNG, JPEG and WebP are supported.")

        if source.width * source.height > 20_000_000:
            raise ValueError("Image exceeds the 20 megapixel limit.")

        rgba = source.convert("RGBA")

    background = Image.new(
        "RGBA",
        rgba.size,
        (127, 127, 127, 255),
    )

    rgb = Image.alpha_composite(
        background,
        rgba,
    ).convert("RGB")

    rgb.thumbnail(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BICUBIC,
    )

    canvas = Image.new(
        "RGB",
        (IMAGE_SIZE, IMAGE_SIZE),
        (127, 127, 127),
    )

    x = (IMAGE_SIZE - rgb.width) // 2
    y = (IMAGE_SIZE - rgb.height) // 2

    canvas.paste(rgb, (x, y))

    array = np.asarray(
        canvas,
        dtype=np.float32,
    ) / 255.0

    tensor = torch.from_numpy(array)
    tensor = tensor.permute(2, 0, 1)

    mean = torch.tensor(
        [0.485, 0.456, 0.406],
        dtype=torch.float32,
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225],
        dtype=torch.float32,
    ).view(3, 1, 1)

    return ((tensor - mean) / std).unsqueeze(0)


def extract_features(image_bytes: bytes) -> dict[str, Any]:
    """
    Extract diagnostic DINOv2 global and patch embeddings.

    These embeddings are not calibrated MIRA-Net image features.
    """

    image_tensor = _prepare_image(image_bytes)

    try:
        with INFERENCE_LOCK:
            model = _load_model()

            try:
                with torch.inference_mode():
                    outputs = model.forward_features(image_tensor)

                    global_embedding = outputs[
                        "x_norm_clstoken"
                    ][0]

                    patch_embeddings = outputs[
                        "x_norm_patchtokens"
                    ][0]

                    global_embedding = F.normalize(
                        global_embedding,
                        p=2,
                        dim=0,
                    )

                    patch_embeddings = F.normalize(
                        patch_embeddings,
                        p=2,
                        dim=1,
                    )

                    global_array = (
                        global_embedding
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )

                    patch_array = (
                        patch_embeddings
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )

                if global_array.shape != (EMBEDDING_DIM,):
                    raise RuntimeError(
                        "Unexpected global embedding dimensions."
                    )

                if patch_array.shape != (256, EMBEDDING_DIM):
                    raise RuntimeError(
                        "Unexpected patch embedding dimensions."
                    )

                if not np.isfinite(global_array).all():
                    raise RuntimeError("Invalid global embedding values.")

                if not np.isfinite(patch_array).all():
                    raise RuntimeError("Invalid patch embedding values.")

                return {
                    "model": MODEL_NAME,
                    "device": "cpu",
                    "global_embedding": global_array.tolist(),
                    "patch_embeddings": patch_array.tolist(),
                    "global_dimension": int(global_array.shape[0]),
                    "patch_count": int(patch_array.shape[0]),
                    "patch_dimension": int(patch_array.shape[1]),
                }

            finally:
                del model
                _unload_model_locked()

    finally:
        del image_tensor
        gc.collect()




def extract_features_batch(images: list[bytes]) -> list[dict[str, Any]]:
    """
    Extract DINOv2 features for multiple images.
    Load the model once, process images sequentially, then unload it.
    Diagnostic only; outputs are not calibrated MIRA-Net features.
    """
    if not images:
        raise ValueError("At least one image is required.")

    if len(images) > 100:
        raise ValueError("A maximum of 100 images is allowed.")

    tensors = []
    results = []

    try:
        for image_bytes in images:
            tensors.append(_prepare_image(image_bytes))

        with INFERENCE_LOCK:
            model = _load_model()

            try:
                with torch.inference_mode():
                    for image_tensor in tensors:
                        outputs = model.forward_features(image_tensor)

                        global_embedding = F.normalize(
                            outputs["x_norm_clstoken"][0],
                            p=2,
                            dim=0,
                        )

                        patch_embeddings = F.normalize(
                            outputs["x_norm_patchtokens"][0],
                            p=2,
                            dim=1,
                        )

                        global_array = (
                            global_embedding.cpu().numpy().astype(np.float32)
                        )
                        patch_array = (
                            patch_embeddings.cpu().numpy().astype(np.float32)
                        )

                        if global_array.shape != (EMBEDDING_DIM,):
                            raise RuntimeError(
                                "Unexpected global embedding dimensions."
                            )

                        if patch_array.shape != (256, EMBEDDING_DIM):
                            raise RuntimeError(
                                "Unexpected patch embedding dimensions."
                            )

                        if not np.isfinite(global_array).all():
                            raise RuntimeError(
                                "Invalid global embedding values."
                            )

                        if not np.isfinite(patch_array).all():
                            raise RuntimeError(
                                "Invalid patch embedding values."
                            )

                        results.append({
                            "model": MODEL_NAME,
                            "device": "cpu",
                            "global_embedding": global_array.tolist(),
                            "patch_embeddings": patch_array.tolist(),
                            "global_dimension": int(global_array.shape[0]),
                            "patch_count": int(patch_array.shape[0]),
                            "patch_dimension": int(patch_array.shape[1]),
                        })

            finally:
                del model
                _unload_model_locked()

        return results

    finally:
        tensors.clear()
        gc.collect()

def calculate_global_similarity(
    embedding_a: list[float],
    embedding_b: list[float],
) -> float:
    a = np.asarray(embedding_a, dtype=np.float32)
    b = np.asarray(embedding_b, dtype=np.float32)

    if a.shape != (EMBEDDING_DIM,) or b.shape != (EMBEDDING_DIM,):
        raise ValueError("Invalid global embedding dimensions.")

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Embedding contains invalid values.")

    denominator = float(
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator <= 1e-12:
        raise ValueError("Embedding norm is zero.")

    similarity = float(np.dot(a, b) / denominator)

    return max(-1.0, min(1.0, similarity))


def calculate_patch_similarity(
    patches_a: list[list[float]],
    patches_b: list[list[float]],
) -> dict[str, float]:
    a = np.asarray(patches_a, dtype=np.float32)
    b = np.asarray(patches_b, dtype=np.float32)

    expected_shape = (256, EMBEDDING_DIM)

    if a.shape != expected_shape or b.shape != expected_shape:
        raise ValueError("Invalid patch embedding dimensions.")

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Patch embeddings contain invalid values.")

    similarities = a @ b.T

    best_a_to_b = similarities.max(axis=1)
    best_b_to_a = similarities.max(axis=0)

    return {
        "mean_best_patch_similarity": float(
            (best_a_to_b.mean() + best_b_to_a.mean()) / 2
        ),
        "patch_match_coverage": float(
            (
                (best_a_to_b >= 0.70).mean()
                + (best_b_to_a >= 0.70).mean()
            ) / 2
        ),
    }

