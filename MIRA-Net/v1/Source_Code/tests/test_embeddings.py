import importlib
import json
import os
import tempfile

import numpy as np

from mira_net.embeddings import (
    IMAGE_SIZE,
    ImageEmbedder,
    build_pair_file,
    build_record,
    pair_needs_images,
    pair_needs_text,
    require_module,
)
from mira_net.features import cosine_matrix, detect_language


class StubImageEmbedder:
    def embed(self, paths):
        vectors = []
        for path in paths:
            seed = sum(ord(character) for character in os.path.basename(path))
            vectors.append(np.random.default_rng(seed).normal(size=16))
        return np.array(vectors)


class StubTextEmbedder:
    def embed(self, texts, prefix="query: "):
        vectors = []
        for text in texts:
            seed = sum(ord(character) for character in text)
            vectors.append(np.random.default_rng(seed).normal(size=16))
        vectors = np.array(vectors)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def pair_spec(**changes):
    spec = {
        "name": "pair_a",
        "kind": "positive",
        "label": 1,
        "mode": "normal",
        "lost": {
            "images": ["lost_1.jpg"],
            "description": "black backpack",
            "lat": 23.80,
            "lng": 90.40,
            "timestamp": "2026-10-01T08:00:00+06:00",
            "main_category": "Bags & Luggage",
            "subcategory": "Backpack",
        },
        "found": {
            "images": ["found_1.jpg", "found_2.jpg", "found_3.jpg"],
            "description": "black bag with straps",
            "lat": 23.81,
            "lng": 90.41,
            "timestamp": "2026-10-01T10:30:00+06:00",
            "main_category": "Bags & Luggage",
            "subcategory": "Backpack",
        },
    }
    spec.update(changes)
    return spec


def test_record_contains_numbers_only():
    record = build_record(pair_spec(), "/base", StubImageEmbedder(), StubTextEmbedder())
    lost = StubImageEmbedder().embed(["lost_1.jpg"])
    found = StubImageEmbedder().embed(["found_1.jpg", "found_2.jpg", "found_3.jpg"])
    assert abs(record["image_similarity_max"] - cosine_matrix(lost, found).max()) < 1e-12
    assert record["lost_image_count"] == 1 and record["found_image_count"] == 3
    vectors = StubTextEmbedder().embed(["black backpack", "black bag with straps"])
    assert abs(record["description_similarity"] - float(vectors[0] @ vectors[1])) < 1e-12
    assert abs(record["time_difference_hours"] - 2.5) < 1e-9
    assert 1.0 < record["distance_km"] < 2.0
    assert record["lost_description_language"] == "en" and record["found_description_language"] == "en"
    forbidden_keys = [key for key in record if any(token in key for token in ("_lat", "_lng", "timestamp", "path"))]
    assert not forbidden_keys, forbidden_keys
    assert not any(isinstance(value, str) and ".jpg" in value for value in record.values())
    assert all(isinstance(value, (int, float, str)) for value in record.values())
    json.dumps(record)


def test_pairs_without_images_or_with_direct_claim_mode():
    spec = pair_spec()
    spec["lost"] = dict(spec["lost"], images=[])
    record = build_record(spec, "/base", None, StubTextEmbedder())
    assert record["lost_image_count"] == 0 and record["found_image_count"] == 3
    assert "image_similarity_max" not in record
    direct = build_record(pair_spec(mode="direct_claim"), "/base", StubImageEmbedder(), None)
    assert direct["mode"] == "direct_claim"
    assert "description_similarity" not in direct


def test_item_name_similarity_and_languages():
    spec = pair_spec()
    spec["lost"] = dict(spec["lost"], item_name="power adapter", description="\u0995\u09be\u09b2\u09cb \u09ac\u09cd\u09af\u09be\u0997")
    spec["found"] = dict(spec["found"], item_name="adapter")
    record = build_record(spec, "/base", StubImageEmbedder(), StubTextEmbedder())
    assert "item_name_similarity" in record
    assert record["lost_description_language"] == detect_language(spec["lost"]["description"]) == "bn"


def test_missing_embedder_is_reported():
    for embedders in ((None, StubTextEmbedder()), (StubImageEmbedder(), None)):
        try:
            build_record(pair_spec(), "/base", embedders[0], embedders[1])
        except ValueError:
            continue
        raise AssertionError("a missing embedder must raise")


def test_precomputed_features_are_used_as_given():
    features = {"mode": "normal", "image_similarity_max": 0.8, "lost_image_count": 1, "found_image_count": 3}
    spec = {"name": "p", "kind": "positive", "label": 1, "features": features}
    assert build_record(spec, "/base") == features
    assert not pair_needs_images(spec) and not pair_needs_text(spec)
    assert pair_needs_images(pair_spec()) and pair_needs_text(pair_spec())
    no_text = pair_spec(mode="direct_claim")
    assert not pair_needs_text(no_text)


def test_pair_file_structure():
    manifest = {"pairs": [pair_spec(), pair_spec(name="pair_b", kind="hard_negative", label=0)]}
    payload = build_pair_file(manifest, "/base", StubImageEmbedder(), StubTextEmbedder())
    assert [item["name"] for item in payload["pairs"]] == ["pair_a", "pair_b"]
    assert all(set(item) == {"name", "kind", "label", "record"} for item in payload["pairs"])


def test_missing_optional_module_message():
    try:
        require_module("module_that_does_not_exist_anywhere", "pip install something")
    except ImportError as error:
        assert "pip install something" in str(error)
        return
    raise AssertionError("a missing module must raise ImportError")


def build_image_embedder_shell(session=None, rembg=None):
    embedder = ImageEmbedder.__new__(ImageEmbedder)
    embedder.pil = importlib.import_module("PIL.Image")
    embedder.pil_ops = importlib.import_module("PIL.ImageOps")
    embedder.session = session
    embedder.rembg = rembg
    return embedder


def write_picture(path, size=(300, 200), color=(200, 30, 30)):
    from PIL import Image

    picture = Image.new("RGB", size, (240, 240, 240))
    picture.paste(Image.new("RGB", (size[0] // 3, size[1] // 2), color), (size[0] // 3, size[1] // 4))
    picture.save(path)


class StubRemover:
    def __init__(self, share):
        self.share = share

    def remove(self, image, session=None):
        from PIL import Image

        width, height = image.size
        alpha = np.zeros((height, width), dtype=np.uint8)
        box_width = max(1, int(width * self.share))
        box_height = max(1, int(height * self.share))
        left = (width - box_width) // 2
        top = (height - box_height) // 2
        alpha[top:top + box_height, left:left + box_width] = 255
        rgba = np.dstack([np.asarray(image), alpha])
        return Image.fromarray(rgba, "RGBA")


def test_image_preparation_without_background_removal():
    embedder = build_image_embedder_shell()
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "picture.png")
        write_picture(path)
        prepared = embedder.prepare(path)
    assert prepared.size == (IMAGE_SIZE, IMAGE_SIZE) and prepared.mode == "RGB"
    assert prepared.getpixel((0, 0)) == (255, 255, 255)


def test_image_preparation_with_background_removal_crops_the_object():
    embedder = build_image_embedder_shell(session=object(), rembg=StubRemover(0.5))
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "picture.png")
        write_picture(path, size=(400, 400), color=(10, 200, 10))
        prepared = embedder.prepare(path)
    assert prepared.size == (IMAGE_SIZE, IMAGE_SIZE)
    assert prepared.getpixel((0, 0)) == (255, 255, 255)
    center = prepared.getpixel((IMAGE_SIZE // 2, IMAGE_SIZE // 2))
    assert center != (255, 255, 255)


def test_tiny_cutout_falls_back_to_the_full_picture():
    embedder = build_image_embedder_shell(session=object(), rembg=StubRemover(0.05))
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "picture.png")
        write_picture(path, size=(400, 400))
        prepared = embedder.prepare(path)
    assert prepared.getpixel((IMAGE_SIZE // 4, IMAGE_SIZE // 4)) == (240, 240, 240)
