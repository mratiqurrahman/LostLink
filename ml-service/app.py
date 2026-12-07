from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_file
from io import BytesIO

from image_pipeline.isnet_processor import remove_background

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = ROOT / "mira_net"
MODEL_DIR = PACKAGE_DIR / "model"
SOURCE_DIR = PACKAGE_DIR / "source"
EXPECTED_CHECKPOINT_SHA256 = "9f15c5fbbe7a01560055fc05d7a01f2396ba62c2df020243123572452925a69e"
MODEL_NAME = "MIRA-Net"
E5_NAME = os.getenv("MIRA_E5_MODEL", "intfloat/multilingual-e5-base")
ML_TOKEN = os.getenv("ML_SHARED_TOKEN", "local-development-ml-token")
DEVICE = os.getenv("ML_DEVICE", "auto")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
_runtime: dict[str, Any] = {"loaded": False, "model": None, "torch": None, "embedder": None, "error": None}
_runtime_lock = threading.Lock()
_image_pipeline_lock = threading.Lock()


def _checkpoint_digest() -> str:
    checkpoint = MODEL_DIR / "model_state.pt"
    if not checkpoint.exists():
        raise RuntimeError("The MIRA-Net checkpoint is missing.")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if not hmac.compare_digest(digest, EXPECTED_CHECKPOINT_SHA256):
        raise RuntimeError("The MIRA-Net checkpoint SHA-256 does not match the approved release manifest.")
    return digest


def _load_runtime() -> None:
    if _runtime["loaded"]:
        return
    with _runtime_lock:
        if _runtime["loaded"]:
            return
        try:
            import numpy as np
            import torch
            from sentence_transformers import SentenceTransformer

            sys.path.insert(0, str(SOURCE_DIR))
            from model import MIRANetV2  # Exact model architecture from the supplied release.

            _checkpoint_digest()
            device = DEVICE
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("ML_DEVICE is set to cuda, but CUDA is not available.")
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
            checkpoint = torch.load(MODEL_DIR / "model_state.pt", map_location="cpu", weights_only=True)
            model = MIRANetV2(dropout=0.15)
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model.to(device)
            model.eval()

            # The selected E2 release has a genuine no-image path. The application
            # explicitly feeds image_modality_available=0 until real-image features
            # are separately validated; uploaded photos are not sent to this service.
            embedder = SentenceTransformer(E5_NAME, device=device)
            embedder.max_seq_length = 128
            _runtime.update({"loaded": True, "model": model, "torch": torch, "np": np,
                             "embedder": embedder, "device": device, "error": None,
                             "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256})
        except Exception as exc:  # Keep the API available so the frontend can explain readiness.
            _runtime["error"] = f"{type(exc).__name__}: {exc}"
            raise


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        text = str(value).replace("Z", "+00:00")
        return datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(min(1.0, math.sqrt(min(1.0, a))))


def _number(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def _feature_rows(lost: dict, candidates: list[dict]) -> list[list[float]]:
    records = [lost] + candidates
    descriptions = ["query: " + str(x.get("description") or "").strip() for x in records]
    vectors = _runtime["embedder"].encode(
        descriptions, batch_size=32, show_progress_bar=False,
        convert_to_numpy=True, normalize_embeddings=True
    )
    lost_vec = vectors[0]
    lost_time = _parse_time(lost.get("eventAt"))
    lost_lat, lost_lon = _number(lost.get("latitude")), _number(lost.get("longitude"))
    lost_other_name = str(lost.get("otherItemName") or "").strip()
    feature_rows: list[list[float]] = []

    for idx, found in enumerate(candidates, start=1):
        found_time = _parse_time(found.get("eventAt"))
        found_lat, found_lon = _number(found.get("latitude")), _number(found.get("longitude"))
        location_available = lost_lat is not None and lost_lon is not None and found_lat is not None and found_lon is not None
        time_available = lost_time is not None and found_time is not None
        distance = _haversine_km(lost_lat, lost_lon, found_lat, found_lon) if location_available else 0.0
        if time_available:
            if lost_time.tzinfo is None and found_time.tzinfo is not None:
                lost_time = lost_time.replace(tzinfo=found_time.tzinfo)
            if found_time.tzinfo is None and lost_time.tzinfo is not None:
                found_time = found_time.replace(tzinfo=lost_time.tzinfo)
            time_delta = abs((found_time - lost_time).total_seconds()) / 3600.0
        else:
            time_delta = 0.0

        found_other_name = str(found.get("otherItemName") or "").strip()
        name_available = bool(lost_other_name and found_other_name)
        text_similarity = float((lost_vec * vectors[idx]).sum())
        name_similarity = 0.0
        if name_available:
            name_vectors = _runtime["embedder"].encode(
                ["query: " + lost_other_name, "query: " + found_other_name],
                show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True
            )
            name_similarity = float((name_vectors[0] * name_vectors[1]).sum())

        image = found.get("imageFeatures")
        image_valid = isinstance(image, dict) and all(
            isinstance(image.get(key), (int, float)) and math.isfinite(float(image[key]))
            for key in ("globalSimilarity", "localSimilarity", "patchMatchCoverage")
        )
        feature_rows.append([
            1.0 if name_available else 0.0,
            name_similarity,
            text_similarity,
            math.log1p(max(0.0, distance)),
            1.0 if location_available else 0.0,
            math.log1p(max(0.0, time_delta)),
            1.0 if time_available else 0.0,
            1.0 if image_valid else 0.0,
            float(image["globalSimilarity"]) if image_valid else 0.0,
            float(image["localSimilarity"]) if image_valid else 0.0,
            float(image["patchMatchCoverage"]) if image_valid else 0.0,
            0.0,
            0.0,
            0.0,
        ])
    return feature_rows


def _predict(payload: dict) -> dict:
    lost = payload.get("lost")
    candidates = payload.get("candidates")
    if not isinstance(lost, dict) or not isinstance(candidates, list) or not candidates:
        raise ValueError("A Lost report and a non-empty candidates array are required.")
    if len(candidates) > 5000:
        raise ValueError("A maximum of 5,000 category-eligible candidates can be ranked per request.")
    for record in [lost] + candidates:
        if not str(record.get("description") or "").strip():
            raise ValueError("Every record must include a short description.")
    _load_runtime()
    import numpy as np
    import torch

    with open(MODEL_DIR / "calibration.json", "r", encoding="utf-8") as handle:
        calibration_data = json.load(handle)["by_image_mode"]
    image_mode = all(
        isinstance(candidate.get("imageFeatures"), dict)
        and all(
            isinstance(candidate["imageFeatures"].get(key), (int, float))
            and math.isfinite(float(candidate["imageFeatures"][key]))
            for key in ("globalSimilarity", "localSimilarity", "patchMatchCoverage")
        )
        for candidate in candidates
    )
    calibration = calibration_data["image_present"] if image_mode else calibration_data["no_image"]
    coefficient = float(calibration["coefficient"])
    intercept = float(calibration["intercept"])
    result = []
    model = _runtime["model"]
    # Keep E5 feature batches bounded on modest local machines.
    for start in range(0, len(candidates), 500):
        batch = candidates[start:start + 500]
        x = np.asarray(_feature_rows(lost, batch), dtype=np.float32)
        with torch.no_grad():
            logits = model(torch.tensor(x, dtype=torch.float32, device=_runtime["device"])).detach().cpu().numpy()
        for candidate, logit in zip(batch, logits):
            z = coefficient * float(logit) + intercept
            probability = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))
            result.append({"id": str(candidate.get("id")), "rawLogit": float(logit), "probability": float(probability)})
    result.sort(key=lambda item: item["rawLogit"], reverse=True)
    return {"items": result, "model": MODEL_NAME, "mode": "image_present" if image_mode else "no_image", "experimentalImageMode": image_mode, "scoresVisibleToClient": False}


@app.get("/health")
def health():
    checkpoint_ok = False
    try:
        _checkpoint_digest()
        checkpoint_ok = True
    except Exception as exc:
        _runtime["error"] = str(exc)
    return jsonify({
        "status": "ok" if checkpoint_ok else "degraded",
        "model": MODEL_NAME,
        "checkpoint_available": checkpoint_ok,
        "ranking_ready": bool(_runtime["loaded"]),
        "mode": "no_image",
        "image_features_enabled": False,
        "error": _runtime["error"],
        "notice": "The supplied benchmark is synthetic. The application uses the no-image feature path only; uploaded photos are not sent to the model.",
    })


@app.post("/api/v1/predict")
def predict():
    supplied = request.headers.get("X-ML-Token", "")
    if not hmac.compare_digest(supplied, ML_TOKEN):
        return jsonify({"message": "Unauthorized ML request."}), 401
    try:
        result = _predict(request.get_json(force=True, silent=False) or {})
        return jsonify(result)
    except Exception as exc:
        status = 400 if isinstance(exc, ValueError) else 503
        return jsonify({"message": str(exc), "ranking_ready": False}), status



@app.post("/api/v1/image/foreground")
def image_foreground():
    supplied = request.headers.get("X-ML-Token", "")
    if not hmac.compare_digest(supplied, ML_TOKEN):
        return jsonify({"message": "Unauthorized ML request."}), 401

    uploaded = request.files.get("image")
    if uploaded is None:
        return jsonify({"message": "An image file is required in the 'image' field."}), 400

    try:
        image_bytes = uploaded.read(8 * 1024 * 1024 + 1)
        if not image_bytes:
            raise ValueError("Image data is empty.")
        if len(image_bytes) > 8 * 1024 * 1024:
            raise ValueError("Image exceeds the 8 MB processing limit.")

        # ISNet is processed sequentially to limit CPU/RAM usage.
        with _image_pipeline_lock:
            png_bytes = remove_background(image_bytes)

        return send_file(
            BytesIO(png_bytes),
            mimetype="image/png",
            as_attachment=False,
            download_name="foreground.png",
        )
    except Exception as exc:
        status = 400 if isinstance(exc, (ValueError, OSError)) else 503
        return jsonify({"message": str(exc)}), status


@app.post("/api/v1/image/pipeline-diagnostic")
def image_pipeline_diagnostic():
    supplied = request.headers.get("X-ML-Token", "")
    if not hmac.compare_digest(supplied, ML_TOKEN):
        return jsonify({"message": "Unauthorized ML request."}), 401

    uploaded = request.files.get("image")
    if uploaded is None:
        return jsonify({"message": "An image file is required in the 'image' field."}), 400

    try:
        image_bytes = uploaded.read(8 * 1024 * 1024 + 1)

        if not image_bytes:
            raise ValueError("Image data is empty.")

        if len(image_bytes) > 8 * 1024 * 1024:
            raise ValueError("Image exceeds the 8 MB processing limit.")

        # Run ISNet and DINOv2 sequentially under the shared pipeline lock.
        with _image_pipeline_lock:
            foreground_png = remove_background(image_bytes)

            # Import DINOv2 lazily so the model is not loaded at service startup.
            from image_pipeline.dinov2_processor import extract_features

            features = extract_features(foreground_png)

        return jsonify({
            "status": "ok",
            "pipeline": ["ISNet", "DINOv2"],
            "foreground": {
                "format": "PNG",
                "size_bytes": len(foreground_png),
            },
            "dinov2": {
                "model": features["model"],
                "device": features["device"],
                "global_dimension": features["global_dimension"],
                "patch_count": features["patch_count"],
                "patch_dimension": features["patch_dimension"],
                "model_unloaded_after_inference": True,
            },
            "mira_net_changed": False,
            "mira_net_mode": "no_image",
        })

    except Exception as exc:
        status = 400 if isinstance(exc, (ValueError, OSError)) else 503
        return jsonify({
            "status": "error",
            "message": str(exc),
            "mira_net_changed": False,
        }), status



@app.post("/api/v1/image/pair-diagnostic")
def image_pair_diagnostic():
    supplied = request.headers.get("X-ML-Token", "")
    if not hmac.compare_digest(supplied, ML_TOKEN):
        return jsonify({"message": "Unauthorized ML request."}), 401

    image_a = request.files.get("image_a")
    image_b = request.files.get("image_b")

    if image_a is None or image_b is None:
        return jsonify({"message": "Both image_a and image_b are required."}), 400

    try:
        image_a_bytes = image_a.read(8 * 1024 * 1024 + 1)
        image_b_bytes = image_b.read(8 * 1024 * 1024 + 1)

        if not image_a_bytes or not image_b_bytes:
            raise ValueError("Both image files must contain data.")

        if len(image_a_bytes) > 8 * 1024 * 1024:
            raise ValueError("Image A exceeds the 8 MB limit.")

        if len(image_b_bytes) > 8 * 1024 * 1024:
            raise ValueError("Image B exceeds the 8 MB limit.")

        with _image_pipeline_lock:
            from image_pipeline.image_feature_adapter import extract_pair_diagnostics
            result = extract_pair_diagnostics(image_a_bytes, image_b_bytes)

        return jsonify({
            **result,
            "pipeline": ["DINOv2"],
            "mira_net_changed": False,
            "mira_net_mode": "no_image",
        })

    except Exception as exc:
        status = 400 if isinstance(exc, (ValueError, OSError)) else 503
        return jsonify({
            "status": "error",
            "message": str(exc),
            "diagnostic_only": True,
            "mira_net_changed": False,
        }), status


@app.post("/api/v1/image/batch-diagnostic")
def image_batch_diagnostic():
    supplied = request.headers.get("X-ML-Token", "")
    if not hmac.compare_digest(supplied, ML_TOKEN):
        return jsonify({"message": "Unauthorized ML request."}), 401

    files = request.files.getlist("images")

    if len(files) < 2:
        return jsonify({"message": "At least two images are required."}), 400

    if len(files) > 50:
        return jsonify({"message": "A maximum of 50 images is allowed."}), 400

    try:
        image_bytes = []

        for file in files:
            data = file.read(8 * 1024 * 1024 + 1)

            if not data:
                raise ValueError("An image file is empty.")

            if len(data) > 8 * 1024 * 1024:
                raise ValueError("An image exceeds the 8 MB limit.")

            image_bytes.append(data)

        with _image_pipeline_lock:
            from image_pipeline.dinov2_processor import (
                extract_features_batch,
                calculate_global_similarity,
                calculate_patch_similarity,
            )

            from image_pipeline.isnet_processor import remove_background

            foreground_images = []

            for image_data in image_bytes:
                foreground_png = remove_background(image_data)

                if not foreground_png:
                    raise ValueError("ISNet returned an empty foreground image.")

                foreground_images.append(foreground_png)

            extracted = extract_features_batch(foreground_images)

            pairs = []

            for i in range(len(extracted)):
                for j in range(i + 1, len(extracted)):
                    global_score = calculate_global_similarity(
                        extracted[i]["global_embedding"],
                        extracted[j]["global_embedding"],
                    )

                    patch_scores = calculate_patch_similarity(
                        extracted[i]["patch_embeddings"],
                        extracted[j]["patch_embeddings"],
                    )

                    pairs.append({
                        "image_a_index": i,
                        "image_b_index": j,
                        "global_similarity": global_score,
                        "local_similarity": patch_scores[
                            "mean_best_patch_similarity"
                        ],
                        "patch_match_coverage": patch_scores[
                            "patch_match_coverage"
                        ],
                    })

        return jsonify({
            "status": "ok",
            "model": "dinov2_vits14",
            "device": "cpu",
            "image_count": len(extracted),
            "pair_count": len(pairs),
            "pairs": pairs,
            "diagnostic_only": True,
            "mira_net_compatible": False,
            "mira_net_changed": False,
            "mira_net_mode": "no_image",
        })

    except Exception as exc:
        status = 400 if isinstance(exc, (ValueError, OSError)) else 503
        return jsonify({
            "status": "error",
            "message": str(exc),
            "diagnostic_only": True,
            "mira_net_changed": False,
        }), status

if __name__ == "__main__":
    port = int(os.getenv("ML_PORT", "5000"))
    print(f"{MODEL_NAME} service listening on http://127.0.0.1:{port}")
    print("The first prediction may download intfloat/multilingual-e5-base if it is not cached.")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)



