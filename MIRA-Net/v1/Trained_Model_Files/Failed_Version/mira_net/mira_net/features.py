import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (
    MAIN_CATEGORIES,
    MAX_DISTANCE_KM,
    MAX_TIME_HOURS,
    MODE_DIRECT,
    MODE_NORMAL,
    OTHER_LABEL,
)
from .data import haversine_km

LANGUAGE_CODES = {"": 0, "bn": 1, "en": 2, "mixed": 3}
CATEGORY_INDEX = {name: index for index, name in enumerate(MAIN_CATEGORIES)}
OTHER_INDEX = CATEGORY_INDEX[OTHER_LABEL]

RAW_FIELDS = (
    "image_similarity_max",
    "lost_image_count",
    "found_image_count",
    "description_similarity",
    "has_description",
    "distance_km",
    "time_difference_hours",
    "is_direct_claim",
    "same_subcategory",
    "main_category_match",
    "lost_language",
    "found_language",
    "item_name_similarity",
    "has_item_name",
    "category_index",
)

FLOAT_FIELDS = ("image_similarity_max", "description_similarity", "distance_km", "time_difference_hours", "item_name_similarity")
INT_FIELDS = ("lost_image_count", "found_image_count", "lost_language", "found_language", "category_index")
BOOL_FIELDS = ("has_description", "is_direct_claim", "same_subcategory", "main_category_match", "has_item_name")

REQUIRED_TABLE_COLUMNS = (
    "image_similarity_max",
    "lost_photo_count",
    "found_photo_count",
    "text_similarity_e5_cosine",
    "text_missing_mask",
    "location_distance_km",
    "time_difference_hours",
    "subcategory_match",
    "main_category_match",
    "item_name_similarity_e5_cosine",
    "item_name_missing_mask",
    "mode",
    "lost_main_category",
    "found_main_category",
)

BENGALI_PATTERN = re.compile("[\u0980-\u09FF]")
LATIN_PATTERN = re.compile("[A-Za-z]")


@dataclass
class RawPairs:
    image_similarity_max: np.ndarray
    lost_image_count: np.ndarray
    found_image_count: np.ndarray
    description_similarity: np.ndarray
    has_description: np.ndarray
    distance_km: np.ndarray
    time_difference_hours: np.ndarray
    is_direct_claim: np.ndarray
    same_subcategory: np.ndarray
    main_category_match: np.ndarray
    lost_language: np.ndarray
    found_language: np.ndarray
    item_name_similarity: np.ndarray
    has_item_name: np.ndarray
    category_index: np.ndarray

    def __len__(self):
        return int(len(self.image_similarity_max))

    def take(self, index):
        return RawPairs(**{name: getattr(self, name)[index] for name in RAW_FIELDS})

    def copy(self):
        return RawPairs(**{name: getattr(self, name).copy() for name in RAW_FIELDS})

    def normalized(self):
        values = {}
        for name in RAW_FIELDS:
            array = np.asarray(getattr(self, name))
            if name in FLOAT_FIELDS:
                array = array.astype(np.float64)
            elif name in INT_FIELDS:
                array = array.astype(np.int64)
            else:
                array = array.astype(bool)
            values[name] = array.copy()
        has_image = values["lost_image_count"] > 0
        values["image_similarity_max"] = np.where(has_image, values["image_similarity_max"], 0.0)
        values["description_similarity"] = np.where(values["has_description"], values["description_similarity"], 0.0)
        values["item_name_similarity"] = np.where(values["has_item_name"], values["item_name_similarity"], 0.0)
        return RawPairs(**values)

    @staticmethod
    def concatenate(parts):
        return RawPairs(**{name: np.concatenate([getattr(part, name) for part in parts]) for name in RAW_FIELDS})


def category_indices(names):
    result = np.empty(len(names), dtype=np.int64)
    for position, name in enumerate(names):
        if name not in CATEGORY_INDEX:
            raise ValueError("unknown main category: %r" % (name,))
        result[position] = CATEGORY_INDEX[name]
    return result


def pair_category_index(lost_names, found_names):
    lost = category_indices(lost_names)
    found = category_indices(found_names)
    return np.where((lost == OTHER_INDEX) & (found != OTHER_INDEX), found, lost)


def language_codes(values):
    codes = np.zeros(len(values), dtype=np.int64)
    for position, value in enumerate(values):
        if isinstance(value, str):
            codes[position] = LANGUAGE_CODES.get(value.strip().lower(), 0)
    return codes


def detect_language(text):
    if not isinstance(text, str) or not text.strip():
        return ""
    has_bengali = BENGALI_PATTERN.search(text) is not None
    has_latin = LATIN_PATTERN.search(text) is not None
    if has_bengali and has_latin:
        return "mixed"
    if has_bengali:
        return "bn"
    if has_latin:
        return "en"
    return ""


def clean_description(text):
    if not isinstance(text, str):
        return ""
    return " ".join(text.lower().split())


def require_complete_table(table):
    incomplete = [name for name in REQUIRED_TABLE_COLUMNS if table[name].isna().any()]
    if incomplete:
        raise ValueError("missing values in columns the model reads: " + ", ".join(incomplete))
    if not table["mode"].isin([MODE_NORMAL, MODE_DIRECT]).all():
        raise ValueError("the mode column must contain only normal or direct_claim")


def raw_from_table(table):
    require_complete_table(table)
    mode = table["mode"].to_numpy()
    raw = RawPairs(
        image_similarity_max=table["image_similarity_max"].to_numpy(dtype=np.float64),
        lost_image_count=table["lost_photo_count"].to_numpy(dtype=np.int64),
        found_image_count=table["found_photo_count"].to_numpy(dtype=np.int64),
        description_similarity=table["text_similarity_e5_cosine"].to_numpy(dtype=np.float64),
        has_description=table["text_missing_mask"].to_numpy() == 0,
        distance_km=table["location_distance_km"].to_numpy(dtype=np.float64),
        time_difference_hours=table["time_difference_hours"].to_numpy(dtype=np.float64),
        is_direct_claim=mode == MODE_DIRECT,
        same_subcategory=table["subcategory_match"].to_numpy() == 1,
        main_category_match=table["main_category_match"].to_numpy() == 1,
        lost_language=language_codes(table["lost_description_language"].tolist()),
        found_language=language_codes(table["found_description_language"].tolist()),
        item_name_similarity=table["item_name_similarity_e5_cosine"].to_numpy(dtype=np.float64),
        has_item_name=table["item_name_missing_mask"].to_numpy() == 0,
        category_index=pair_category_index(table["lost_main_category"].tolist(), table["found_main_category"].tolist()),
    )
    return raw.normalized()


def cosine_matrix(first, second):
    first = np.atleast_2d(np.asarray(first, dtype=np.float64))
    second = np.atleast_2d(np.asarray(second, dtype=np.float64))
    first = first / np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-12)
    second = second / np.maximum(np.linalg.norm(second, axis=1, keepdims=True), 1e-12)
    return first @ second.T


def to_utc(value):
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        return stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC")


def record_image_fields(record):
    matrix = record.get("image_similarity_matrix")
    if matrix is not None:
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.ndim == 2 and matrix.size > 0:
            return float(matrix.max()), int(matrix.shape[0]), int(matrix.shape[1])
        found = int(matrix.shape[1]) if matrix.ndim == 2 else int(record.get("found_image_count", 0))
        return 0.0, 0, found
    lost = record.get("lost_image_embeddings")
    found = record.get("found_image_embeddings")
    if lost is not None and found is not None and len(lost) > 0 and len(found) > 0:
        matrix = cosine_matrix(lost, found)
        return float(matrix.max()), int(matrix.shape[0]), int(matrix.shape[1])
    if record.get("image_similarity_max") is not None:
        lost_count = int(record.get("lost_image_count", 1))
        found_count = int(record.get("found_image_count", 3))
        if lost_count <= 0:
            return 0.0, 0, found_count
        return float(record["image_similarity_max"]), lost_count, found_count
    return 0.0, 0, int(record.get("found_image_count", len(found) if found is not None else 0))


def record_similarity(record, similarity_key, lost_key, found_key):
    if record.get(similarity_key) is not None:
        return float(record[similarity_key]), True
    lost = record.get(lost_key)
    found = record.get(found_key)
    if lost is not None and found is not None:
        return float(cosine_matrix(lost, found)[0, 0]), True
    return 0.0, False


def record_time_difference(record):
    if record.get("time_difference_hours") is not None:
        return float(record["time_difference_hours"])
    delta = to_utc(record["found_timestamp"]) - to_utc(record["lost_timestamp"])
    return float(delta.total_seconds() / 3600.0)


def record_distance(record):
    if record.get("distance_km") is not None:
        return float(record["distance_km"])
    return float(haversine_km(record["lost_lat"], record["lost_lng"], record["found_lat"], record["found_lng"]))


def record_language(record, side, is_direct):
    if side == "lost" and is_direct:
        return 0
    explicit = record.get(side + "_description_language")
    if explicit is not None:
        return LANGUAGE_CODES.get(str(explicit).strip().lower(), 0)
    return LANGUAGE_CODES.get(detect_language(record.get(side + "_description")), 0)


def raw_from_records(records):
    columns = {name: [] for name in RAW_FIELDS}
    for record in records:
        is_direct = record.get("mode", "normal") == MODE_DIRECT
        image_max, lost_count, found_count = record_image_fields(record)
        description, has_description = record_similarity(
            record, "description_similarity", "lost_description_embedding", "found_description_embedding"
        )
        item, has_item = record_similarity(record, "item_name_similarity", "lost_item_name_embedding", "found_item_name_embedding")
        lost_main = record["lost_main_category"]
        found_main = record["found_main_category"]
        if record.get("same_subcategory") is not None:
            same_sub = bool(record["same_subcategory"])
        else:
            same_sub = record.get("lost_subcategory") == record.get("found_subcategory")
        columns["image_similarity_max"].append(image_max)
        columns["lost_image_count"].append(lost_count)
        columns["found_image_count"].append(found_count)
        columns["description_similarity"].append(description)
        columns["has_description"].append(bool(has_description and not is_direct))
        columns["distance_km"].append(record_distance(record))
        columns["time_difference_hours"].append(record_time_difference(record))
        columns["is_direct_claim"].append(is_direct)
        columns["same_subcategory"].append(same_sub)
        columns["main_category_match"].append(lost_main == found_main)
        columns["lost_language"].append(record_language(record, "lost", is_direct))
        columns["found_language"].append(record_language(record, "found", is_direct))
        columns["item_name_similarity"].append(item)
        columns["has_item_name"].append(bool(has_item))
        columns["category_index"].append(int(pair_category_index([lost_main], [found_main])[0]))
    return RawPairs(**{name: np.asarray(values) for name, values in columns.items()}).normalized()


class FeatureBuilder:
    def __init__(self, both_far_mode="doc", language_mode="gated"):
        if both_far_mode not in ("doc", "abs", "off"):
            raise ValueError("both_far_mode must be doc, abs or off")
        if language_mode not in ("gated", "flag"):
            raise ValueError("language_mode must be gated or flag")
        self.both_far_mode = both_far_mode
        self.language_mode = language_mode
        self.stats = None
        names = ["image_similarity_max", "has_lost_image", "log_image_pair_count"]
        signs = [1, 0, -1]
        if language_mode == "gated":
            names += ["description_similarity_same_language", "description_similarity_cross_language", "has_description"]
            signs += [1, 1, 0]
        else:
            names += ["description_similarity", "has_description"]
            signs += [1, 0]
        names += ["log_distance_km", "log_hours_found_after", "log_hours_found_before"]
        signs += [-1, -1, -1]
        if both_far_mode != "off":
            names.append("both_far")
            signs.append(-1)
        names += ["is_direct_claim", "same_subcategory"]
        signs += [0, 1]
        if language_mode == "flag":
            names.append("language_cross")
            signs.append(0)
        names += ["main_category_match", "item_name_similarity", "has_item_name"]
        signs += [0, 1, 0]
        self.names = tuple(names)
        self.signs = tuple(signs)

    @property
    def n_scalar(self):
        return len(self.names)

    @property
    def n_categories(self):
        return len(MAIN_CATEGORIES)

    def columns(self, raw):
        has_image = raw.lost_image_count > 0
        image = np.where(has_image, np.clip(raw.image_similarity_max, 0.0, 1.0), 0.0)
        description = np.where(raw.has_description, np.clip(raw.description_similarity, 0.0, 1.0), 0.0)
        item = np.where(raw.has_item_name, np.clip(raw.item_name_similarity, 0.0, 1.0), 0.0)
        pair_count = np.maximum(raw.lost_image_count * raw.found_image_count, 1).astype(np.float64)
        distance = np.clip(raw.distance_km, 0.0, MAX_DISTANCE_KM)
        hours = np.clip(raw.time_difference_hours, -MAX_TIME_HOURS, MAX_TIME_HOURS)
        log_distance = np.log1p(distance)
        after = np.log1p(np.maximum(hours, 0.0))
        before = np.log1p(np.maximum(-hours, 0.0))
        cross = ((raw.lost_language == 1) & (raw.found_language == 2)) | ((raw.lost_language == 2) & (raw.found_language == 1))
        values = {
            "image_similarity_max": (image, has_image),
            "has_lost_image": (has_image.astype(np.float64), None),
            "log_image_pair_count": (np.log(pair_count), has_image),
            "has_description": (raw.has_description.astype(np.float64), None),
            "log_distance_km": (log_distance, None),
            "log_hours_found_after": (after, None),
            "log_hours_found_before": (before, None),
            "is_direct_claim": (raw.is_direct_claim.astype(np.float64), None),
            "same_subcategory": (raw.same_subcategory.astype(np.float64), None),
            "main_category_match": (raw.main_category_match.astype(np.float64), None),
            "item_name_similarity": (item, raw.has_item_name),
            "has_item_name": (raw.has_item_name.astype(np.float64), None),
        }
        if self.language_mode == "gated":
            values["description_similarity_same_language"] = (description, raw.has_description & ~cross)
            values["description_similarity_cross_language"] = (description, raw.has_description & cross)
        else:
            values["description_similarity"] = (description, raw.has_description)
            values["language_cross"] = (cross.astype(np.float64), None)
        if self.both_far_mode == "doc":
            values["both_far"] = (log_distance * after, None)
        elif self.both_far_mode == "abs":
            values["both_far"] = (log_distance * np.log1p(np.abs(hours)), None)
        return values

    @property
    def standardized_names(self):
        return tuple(
            name
            for name in self.names
            if name
            in (
                "image_similarity_max",
                "log_image_pair_count",
                "description_similarity",
                "description_similarity_same_language",
                "description_similarity_cross_language",
                "log_distance_km",
                "log_hours_found_after",
                "log_hours_found_before",
                "both_far",
                "item_name_similarity",
            )
        )

    def fit(self, raw):
        values = self.columns(raw)
        stats = {}
        for name in self.standardized_names:
            array, present = values[name]
            subset = array[present] if present is not None else array
            mean = float(subset.mean()) if len(subset) else 0.0
            std = float(subset.std()) if len(subset) > 1 else 1.0
            stats[name] = [mean, max(std, 1e-6)]
        self.stats = stats
        return self

    def transform(self, raw):
        if self.stats is None:
            raise RuntimeError("FeatureBuilder must be fitted before transform")
        values = self.columns(raw)
        output = np.empty((len(raw), len(self.names)), dtype=np.float64)
        for position, name in enumerate(self.names):
            array, present = values[name]
            if name in self.stats:
                mean, std = self.stats[name]
                array = (array - mean) / std
                if present is not None:
                    array = np.where(present, array, 0.0)
            output[:, position] = array
        if not np.isfinite(output).all():
            raise ValueError("the feature matrix contains missing or infinite values")
        return output, np.asarray(raw.category_index, dtype=np.int64)

    def to_dict(self):
        return {
            "both_far_mode": self.both_far_mode,
            "language_mode": self.language_mode,
            "names": list(self.names),
            "signs": list(self.signs),
            "stats": self.stats,
            "categories": list(MAIN_CATEGORIES),
            "max_distance_km": MAX_DISTANCE_KM,
            "max_time_hours": MAX_TIME_HOURS,
        }

    @classmethod
    def from_dict(cls, data):
        builder = cls(both_far_mode=data["both_far_mode"], language_mode=data.get("language_mode", "gated"))
        if list(builder.names) != list(data["names"]):
            raise ValueError("feature layout mismatch")
        if list(data["categories"]) != list(MAIN_CATEGORIES):
            raise ValueError("category list mismatch")
        builder.stats = {key: [float(value[0]), float(value[1])] for key, value in data["stats"].items()}
        return builder

    def save(self, path):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def make_builder(config):
    return FeatureBuilder(both_far_mode=config.both_far_mode, language_mode=config.language_mode)
