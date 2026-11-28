import json
import os

import numpy as np
import pandas as pd

from .config import (
    DESCRIPTION_MAX_CHARS,
    FORBIDDEN_COLUMNS,
    MAIN_CATEGORIES,
    MAX_DISTANCE_KM,
    MAX_TIME_HOURS,
    MIN_TRUE_IMAGE_SIMILARITY,
    MODE_DIRECT,
    MODE_NORMAL,
    OTHER_LABEL,
    REQUIRED_COLUMNS,
)

SPLIT_NAMES = ("train", "val", "test")
LABEL_COLUMN = "label_same_physical_item"
EARTH_RADIUS_KM = 6371.0088
BENGALI_RANGE = "[\u0980-\u09FF]"
PLACEHOLDER_TEXT = ("", "nan", "none", "null", "n/a", "na", "-", "--", "?")
TAXONOMY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "taxonomy.json")


def load_taxonomy(path=TAXONOMY_PATH):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_table(path, keep_forbidden=False):
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        header = handle.readline()
    separator = "\t" if header.count("\t") > header.count(",") else ","
    table = pd.read_csv(path, sep=separator, encoding="utf-8-sig")
    table.columns = [str(name).strip() for name in table.columns]
    present = [name for name in FORBIDDEN_COLUMNS if name in table.columns]
    if present and not keep_forbidden:
        table = table.drop(columns=present)
    return table, present


def require_columns(table):
    missing = [name for name in REQUIRED_COLUMNS if name not in table.columns]
    if missing:
        raise ValueError("missing required columns: " + ", ".join(missing))


def haversine_km(lat1, lng1, lat2, lng2):
    lat1 = np.radians(np.asarray(lat1, dtype=np.float64))
    lat2 = np.radians(np.asarray(lat2, dtype=np.float64))
    delta_lat = lat2 - lat1
    delta_lng = np.radians(np.asarray(lng2, dtype=np.float64) - np.asarray(lng1, dtype=np.float64))
    inner = np.sin(delta_lat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lng / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(inner, 0.0, 1.0)))


def physical_pair_key(table):
    return table["lost_physical_item_id"].astype(str) + "|" + table["found_physical_item_id"].astype(str)


def split_tables(table):
    return {name: table[table["dataset_split"] == name].reset_index(drop=True) for name in SPLIT_NAMES}


def prior_matching_factor(train_labels, reference_labels):
    train_labels = np.asarray(train_labels)
    reference_labels = np.asarray(reference_labels)
    train_positives = float(train_labels.sum())
    reference_positives = float(reference_labels.sum())
    train_negatives = float(len(train_labels) - train_positives)
    reference_negatives = float(len(reference_labels) - reference_positives)
    if min(train_positives, reference_positives, train_negatives, reference_negatives) <= 0.0:
        return 1.0
    return float((reference_negatives / reference_positives) / (train_negatives / train_positives))


def apply_prior_factor(weights, labels, factor):
    return np.where(np.asarray(labels) == 0, np.asarray(weights) * float(factor), np.asarray(weights))


def sample_weights(table, pair_balanced=True, direct_claim_negative_weight=1.0):
    labels = table[LABEL_COLUMN].to_numpy(dtype=np.float64)
    weights = np.ones(len(table), dtype=np.float64)
    if pair_balanced:
        key = physical_pair_key(table)
        counts = key.map(key.value_counts()).to_numpy(dtype=np.float64)
        for value in (0.0, 1.0):
            selected = labels == value
            if selected.any():
                raw = 1.0 / counts[selected]
                weights[selected] = raw * (selected.sum() / raw.sum())
    negative_direct = (table["mode"].to_numpy() == MODE_DIRECT) & (labels == 0.0)
    weights[negative_direct] *= float(direct_claim_negative_weight)
    return weights


def _check(results, name, passed, detail=""):
    results.append({"check": name, "passed": bool(passed), "detail": str(detail)})


def validate_table(table):
    results = []
    missing = [name for name in REQUIRED_COLUMNS if name not in table.columns]
    _check(results, "required_columns_present", not missing, ", ".join(missing))
    if missing:
        return {"passed": False, "checks": results}
    forbidden = [name for name in FORBIDDEN_COLUMNS if name in table.columns]
    _check(results, "forbidden_columns_absent", not forbidden, ", ".join(forbidden))
    _check(results, "pair_id_unique", table["pair_id"].is_unique)
    _check(results, "mode_values", table["mode"].isin([MODE_NORMAL, MODE_DIRECT]).all())
    _check(results, "split_values", table["dataset_split"].isin(SPLIT_NAMES).all())
    labels = table[LABEL_COLUMN]
    _check(results, "label_binary", labels.isin([0, 1]).all())
    same_item = (table["lost_physical_item_id"] == table["found_physical_item_id"]).astype(int)
    _check(results, "label_matches_item_identity", (labels == same_item).all())
    groups = table.groupby("split_group_id")["dataset_split"].nunique()
    _check(results, "split_group_in_single_split", (groups <= 1).all(), "groups crossing splits=%d" % int((groups > 1).sum()))
    for column in ("lost_physical_item_id", "found_physical_item_id", "lost_post_id", "found_post_id"):
        spread = table.groupby(column)["dataset_split"].nunique()
        _check(results, column + "_in_single_split", (spread <= 1).all(), "ids crossing splits=%d" % int((spread > 1).sum()))
    known = set(MAIN_CATEGORIES)
    categories_ok = table["lost_main_category"].isin(known).all() and table["found_main_category"].isin(known).all()
    _check(results, "main_categories_known", categories_ok)
    numeric = [
        "lost_lat", "lost_lng", "found_lat", "found_lng", "lost_photo_count", "found_photo_count",
        "time_difference_hours", "location_distance_km", "image_similarity_max",
        "text_similarity_e5_cosine", "item_name_similarity_e5_cosine",
    ]
    _check(results, "numeric_columns_complete", not table[numeric].isna().any().any())
    lost_time = pd.to_datetime(table["lost_event_timestamp_utc"], utc=True)
    found_time = pd.to_datetime(table["found_event_timestamp_utc"], utc=True)
    hours = (found_time - lost_time).dt.total_seconds().to_numpy() / 3600.0
    time_error = float(np.abs(hours - table["time_difference_hours"].to_numpy()).max())
    _check(results, "time_difference_recomputes", time_error < 0.02, "max_abs_error=%.6f" % time_error)
    distance = haversine_km(table["lost_lat"], table["lost_lng"], table["found_lat"], table["found_lng"])
    distance_error = float(np.abs(distance - table["location_distance_km"].to_numpy()).max())
    _check(results, "distance_recomputes", distance_error < 0.01, "max_abs_error=%.6f" % distance_error)
    _check(results, "distance_within_bound", (table["location_distance_km"] <= MAX_DISTANCE_KM + 1e-6).all())
    _check(results, "time_within_bound", (table["time_difference_hours"].abs() <= MAX_TIME_HOURS + 0.05).all())
    image_missing = table["image_missing_mask"] == 1
    _check(results, "image_mask_matches_photo_count", (image_missing == (table["lost_photo_count"] == 0)).all())
    _check(results, "image_similarity_zero_when_missing", (table.loc[image_missing, "image_similarity_max"] == 0).all())
    _check(results, "found_has_three_or_more_photos", (table["found_photo_count"] >= 3).all())
    text_missing = table["text_missing_mask"] == 1
    _check(results, "text_similarity_zero_when_missing", (table.loc[text_missing, "text_similarity_e5_cosine"] == 0).all())
    direct = table["mode"] == MODE_DIRECT
    _check(results, "direct_claim_has_no_description", text_missing[direct].all())
    normal = table["mode"] == MODE_NORMAL
    _check(results, "normal_mode_has_description", (~text_missing[normal]).all())
    item_missing = table["item_name_missing_mask"] == 1
    _check(results, "item_similarity_zero_when_missing", (table.loc[item_missing, "item_name_similarity_e5_cosine"] == 0).all())
    main_equal = (table["lost_main_category"] == table["found_main_category"]).astype(int)
    sub_equal = (table["lost_subcategory"] == table["found_subcategory"]).astype(int)
    _check(results, "main_match_column_consistent", (main_equal == table["main_category_match"]).all())
    _check(results, "sub_match_column_consistent", (sub_equal == table["subcategory_match"]).all())
    _check(results, "normal_mode_subcategory_gate", (table.loc[normal, "subcategory_match"] == 1).all())
    cross = normal & (table["main_category_match"] == 0)
    lost_other = table["lost_main_category"] == OTHER_LABEL
    found_other = table["found_main_category"] == OTHER_LABEL
    gate_ok = ((lost_other ^ found_other) | ~cross)[normal].all()
    _check(results, "normal_cross_main_only_with_other_category", gate_ok)
    positives_with_images = (labels == 1) & ~image_missing
    low = table.loc[positives_with_images, "image_similarity_max"] < MIN_TRUE_IMAGE_SIMILARITY
    _check(results, "positive_image_similarity_floor", not low.any(), "below_floor=%d" % int(low.sum()))
    ranges_ok = True
    for column in ("image_similarity_max", "text_similarity_e5_cosine", "item_name_similarity_e5_cosine"):
        ranges_ok = ranges_ok and bool(table[column].between(0.0, 1.0).all())
    _check(results, "similarity_range", ranges_ok)
    taxonomy = load_taxonomy()
    if taxonomy is not None:
        invalid = 0
        for side in ("lost", "found"):
            pairs = table[[side + "_main_category", side + "_subcategory"]].drop_duplicates()
            for main, sub in zip(pairs[side + "_main_category"], pairs[side + "_subcategory"]):
                if sub not in taxonomy.get(main, []):
                    invalid += 1
        _check(results, "subcategory_belongs_to_main_category", invalid == 0, "invalid pairs=%d" % invalid)
    if "lost_description" in table.columns and "found_description" in table.columns:
        mismatches = 0
        too_long = 0
        for side in ("lost", "found"):
            part = table[[side + "_description", side + "_description_language"]].dropna()
            words = part[side + "_description"].astype(str)
            has_bengali = words.str.contains(BENGALI_RANGE, regex=True).to_numpy()
            has_latin = words.str.contains("[A-Za-z]", regex=True).to_numpy()
            labels = part[side + "_description_language"].astype(str).to_numpy()
            consistent = (
                ((labels == "bn") & has_bengali & ~has_latin)
                | ((labels == "en") & has_latin & ~has_bengali)
                | ((labels == "mixed") & has_bengali & has_latin)
            )
            mismatches += int((~consistent).sum())
            too_long += int((words.str.len() > DESCRIPTION_MAX_CHARS).sum())
        _check(results, "description_language_matches_script", mismatches == 0, "mismatches=%d" % mismatches)
        _check(results, "description_length_within_limit", too_long == 0, "over_limit=%d" % too_long)
    direct_rows = (table["mode"] == MODE_DIRECT).to_numpy()
    required_text = ("lost_description", "lost_description_language", "found_description", "found_description_language")
    if all(name in table.columns for name in required_text):
        problems = int((table["lost_description"].isna().to_numpy() != direct_rows).sum())
        problems += int((table["lost_description_language"].isna().to_numpy() != direct_rows).sum())
        problems += int(table["found_description"].isna().sum()) + int(table["found_description_language"].isna().sum())
        _check(results, "description_presence_follows_mode", problems == 0, "problems=%d" % problems)
    if "lost_item_name" in table.columns and "found_item_name" in table.columns:
        no_name = (table["item_name_missing_mask"] == 1).to_numpy()
        problems = int((table["lost_item_name"].isna().to_numpy() != no_name).sum())
        problems += int((table["found_item_name"].isna().to_numpy() != no_name).sum())
        _check(results, "item_names_follow_mask", problems == 0, "problems=%d" % problems)
    text_names = [name for name in ("lost_description", "found_description", "lost_item_name", "found_item_name") if name in table.columns]
    if text_names:
        blank = 0
        for name in text_names:
            values = table[name].dropna().astype(str).str.strip().str.lower()
            blank += int(values.isin(PLACEHOLDER_TEXT).sum())
        _check(results, "no_placeholder_text_values", blank == 0, "placeholder values=%d" % blank)
    languages = set(table["lost_description_language"].dropna().unique()) | set(table["found_description_language"].dropna().unique())
    _check(results, "language_codes", languages <= {"bn", "en", "mixed"}, ",".join(sorted(languages)))
    return {"passed": all(item["passed"] for item in results), "checks": results}


def table_overview(table):
    labels = table[LABEL_COLUMN]
    rows = []
    for name in SPLIT_NAMES:
        part = table[table["dataset_split"] == name]
        positives = int(part[LABEL_COLUMN].sum())
        rows.append({
            "split": name,
            "rows": int(len(part)),
            "positives": positives,
            "negatives": int(len(part) - positives),
            "positive_share": float(positives / max(1, len(part))),
            "direct_claim_rows": int((part["mode"] == MODE_DIRECT).sum()),
        })
    return {"rows": int(len(table)), "positives": int(labels.sum()), "splits": rows}
