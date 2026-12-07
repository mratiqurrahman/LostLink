from pathlib import Path
import re

path = Path(r"D:\LostLink\ml-service\app.py")
text = path.read_text(encoding="utf-8")

start = text.index("def _feature_rows(")
end = text.index("\n\ndef _predict(", start)

new_feature_rows = '''def _feature_rows(lost: dict, candidates: list[dict]) -> list[list[float]]:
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
'''

text = text[:start] + new_feature_rows + text[end:]

old = 'calibration = json.load(handle)["by_image_mode"]["no_image"]'
new = '''calibration_data = json.load(handle)["by_image_mode"]
    image_mode = all(
        isinstance(candidate.get("imageFeatures"), dict)
        and all(
            isinstance(candidate["imageFeatures"].get(key), (int, float))
            and math.isfinite(float(candidate["imageFeatures"][key]))
            for key in ("globalSimilarity", "localSimilarity", "patchMatchCoverage")
        )
        for candidate in candidates
    )
    calibration = calibration_data["image_present"] if image_mode else calibration_data["no_image"]'''
if old not in text:
    raise SystemExit("Calibration anchor not found; file unchanged.")
text = text.replace(old, new, 1)

old_return = 'return {"items": result, "model": MODEL_NAME, "mode": "no_image", "scoresVisibleToClient": False}'
new_return = 'return {"items": result, "model": MODEL_NAME, "mode": "image_present" if image_mode else "no_image", "experimentalImageMode": image_mode, "scoresVisibleToClient": False}'
if old_return not in text:
    raise SystemExit("Prediction return anchor not found; file unchanged.")
text = text.replace(old_return, new_return, 1)

path.write_text(text, encoding="utf-8")
print("PATCHED:", path)
