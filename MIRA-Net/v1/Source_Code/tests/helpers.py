import numpy as np
import pandas as pd

from mira_net.data import haversine_km

CATEGORY_OPTIONS = (
    ("Bags & Luggage", "Backpack"),
    ("Bags & Luggage", "Handbag"),
    ("Electronics & Gadgets", "Mobile Phone"),
    ("Keys & Locks", "House Key"),
)
BASE_TIME = pd.Timestamp("2026-10-01T08:00:00", tz="UTC")
LANGUAGES = ("bn", "en", "mixed")


def _round(value):
    return float(np.round(value, 4))


def _make_item(rng, name, split, group):
    main, sub = CATEGORY_OPTIONS[int(rng.integers(0, len(CATEGORY_OPTIONS)))]
    lost_lat = 23.7 + rng.uniform(-0.3, 0.3)
    lost_lng = 90.4 + rng.uniform(-0.3, 0.3)
    offset_km = float(rng.choice([0.05, 0.2, 1.0, 4.0, 15.0, 40.0]))
    angle = rng.uniform(0.0, 2.0 * np.pi)
    found_lat = lost_lat + (offset_km * np.cos(angle)) / 111.0
    found_lng = found_lat * 0.0 + lost_lng + (offset_km * np.sin(angle)) / 102.0
    lost_time = BASE_TIME + pd.Timedelta(hours=float(rng.uniform(0, 600)))
    gap = float(rng.choice([0.5, 2.0, 6.0, 20.0, 60.0, 100.0])) * float(rng.choice([1.0, 1.0, 1.0, -0.05]))
    found_time = lost_time + pd.Timedelta(hours=gap)
    return {
        "item": name,
        "split": split,
        "group": group,
        "main": main,
        "sub": sub,
        "lost_lat": float(lost_lat),
        "lost_lng": float(lost_lng),
        "found_lat": float(found_lat),
        "found_lng": float(found_lng),
        "lost_time": lost_time,
        "found_time": found_time,
        "lost_photos": int(rng.integers(0, 4)),
        "found_photos": int(rng.integers(3, 7)),
        "lost_language": str(rng.choice(LANGUAGES)),
        "found_language": str(rng.choice(LANGUAGES)),
    }


def make_table(seed=0, items_per_split=(70, 24, 24), negatives_per_post=(3, 6, 6), direct_per_split=(12, 6, 6)):
    rng = np.random.default_rng(seed)
    rows = []
    counter = 0
    for split_index, split in enumerate(("train", "val", "test")):
        items = [
            _make_item(rng, "ITEM-%s-%03d" % (split, index), split, "SG-%s-%d" % (split, index % 4))
            for index in range(items_per_split[split_index])
        ]
        for item in items:
            candidates = [other for other in items if other is not item and other["sub"] == item["sub"] and other["main"] == item["main"]]
            rng.shuffle(candidates)
            chosen = candidates[: negatives_per_post[split_index]]
            for other in [item] + chosen:
                counter += 1
                rows.append(_normal_row(rng, counter, item, other))
        for index in range(direct_per_split[split_index]):
            counter += 1
            item = items[index % len(items)]
            positive = index % 3 == 0
            other = item if positive else items[(index + 7) % len(items)]
            rows.append(_direct_row(rng, counter, split, item, other, positive))
    table = pd.DataFrame(rows)
    return table.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _geometry(lost_item, found_item):
    distance = haversine_km(lost_item["lost_lat"], lost_item["lost_lng"], found_item["found_lat"], found_item["found_lng"])
    lost_time = lost_item["lost_time"]
    found_time = found_item["found_time"]
    hours = (found_time - lost_time).total_seconds() / 3600.0
    return float(distance), float(hours)


def _clamp_geometry(distance, hours):
    return min(distance, 70.0), max(min(hours, 120.0), -120.0)


def _similarities(rng, positive, lost_photos):
    if lost_photos == 0:
        image = 0.0
    elif positive:
        image = float(rng.uniform(0.62, 0.96))
    else:
        image = float(rng.uniform(0.05, 0.85))
    description = float(rng.uniform(0.72, 0.95))
    return _round(image), _round(description)


def _normal_row(rng, counter, lost_item, found_item):
    positive = lost_item is found_item
    distance, hours = _clamp_geometry(*_geometry(lost_item, found_item))
    lost_photos = lost_item["lost_photos"]
    image, description = _similarities(rng, positive, lost_photos)
    lost_time = lost_item["lost_time"]
    found_time = lost_time + pd.Timedelta(hours=hours)
    found_lat = lost_item["lost_lat"] + (found_item["found_lat"] - found_item["lost_lat"])
    found_lng = lost_item["lost_lng"] + (found_item["found_lng"] - found_item["lost_lng"])
    distance = float(haversine_km(lost_item["lost_lat"], lost_item["lost_lng"], found_lat, found_lng))
    if distance > 70.0:
        found_lat = lost_item["lost_lat"]
        found_lng = lost_item["lost_lng"]
        distance = 0.0
    return {
        "pair_id": "PAIR-%06d" % counter,
        "mode": "normal",
        "lost_post_id": "L-%s" % lost_item["item"],
        "found_post_id": "F-%s-for-%s" % (found_item["item"], lost_item["item"] if not positive else found_item["item"]),
        "lost_physical_item_id": lost_item["item"],
        "found_physical_item_id": found_item["item"],
        "split_group_id": lost_item["group"],
        "twin_group_id": "TG-%06d" % counter,
        "dataset_split": lost_item["split"],
        "lost_main_category": lost_item["main"],
        "found_main_category": found_item["main"],
        "lost_subcategory": lost_item["sub"],
        "found_subcategory": found_item["sub"],
        "lost_description_language": lost_item["lost_language"],
        "found_description_language": found_item["found_language"],
        "lost_event_timestamp_utc": lost_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "found_event_timestamp_utc": found_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lost_lat": lost_item["lost_lat"],
        "lost_lng": lost_item["lost_lng"],
        "found_lat": found_lat,
        "found_lng": found_lng,
        "lost_photo_count": lost_photos,
        "found_photo_count": found_item["found_photos"],
        "time_difference_hours": _round(hours),
        "location_distance_km": _round(distance),
        "image_similarity_max": image,
        "text_similarity_e5_cosine": description,
        "item_name_similarity_e5_cosine": 0.0,
        "main_category_match": 1,
        "subcategory_match": 1,
        "image_missing_mask": int(lost_photos == 0),
        "text_missing_mask": 0,
        "item_name_missing_mask": 1,
        "label_same_physical_item": int(positive),
        "scenario_tag": "P01" if positive else "N01",
        "difficulty": "easy",
    }


def _direct_row(rng, counter, split, item, other, positive):
    claimant_photos = int(rng.integers(0, 3))
    image, _ = _similarities(rng, positive, claimant_photos)
    claim_lat = item["lost_lat"] if positive else other["lost_lat"]
    claim_lng = item["lost_lng"] if positive else other["lost_lng"]
    found_lat = other["found_lat"] if not positive else item["found_lat"]
    found_lng = other["found_lng"] if not positive else item["found_lng"]
    distance = float(haversine_km(claim_lat, claim_lng, found_lat, found_lng))
    claim_time = item["lost_time"] if positive else other["lost_time"]
    found_time = other["found_time"] if not positive else item["found_time"]
    hours = (found_time - claim_time).total_seconds() / 3600.0
    if distance > 70.0 or abs(hours) > 120.0:
        distance, hours = _clamp_geometry(distance, hours)
        found_lat, found_lng = claim_lat, claim_lng
        found_time = claim_time + pd.Timedelta(hours=hours)
        distance = float(haversine_km(claim_lat, claim_lng, found_lat, found_lng))
    claimant_item = item["item"] if positive else "CLAIMANT-%06d" % counter
    found_item_id = item["item"] if positive else other["item"]
    return {
        "pair_id": "PAIR-%06d" % counter,
        "mode": "direct_claim",
        "lost_post_id": "DC-%06d" % counter,
        "found_post_id": "FD-%06d" % counter,
        "lost_physical_item_id": claimant_item,
        "found_physical_item_id": found_item_id,
        "split_group_id": item["group"],
        "twin_group_id": "TG-%06d" % counter,
        "dataset_split": split,
        "lost_main_category": item["main"] if positive else other["main"],
        "found_main_category": other["main"] if not positive else item["main"],
        "lost_subcategory": item["sub"] if positive else other["sub"],
        "found_subcategory": other["sub"] if not positive else item["sub"],
        "lost_description_language": None,
        "found_description_language": other["found_language"] if not positive else item["found_language"],
        "lost_event_timestamp_utc": claim_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "found_event_timestamp_utc": found_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lost_lat": claim_lat,
        "lost_lng": claim_lng,
        "found_lat": found_lat,
        "found_lng": found_lng,
        "lost_photo_count": claimant_photos,
        "found_photo_count": item["found_photos"] if positive else other["found_photos"],
        "time_difference_hours": _round(hours),
        "location_distance_km": _round(distance),
        "image_similarity_max": image,
        "text_similarity_e5_cosine": 0.0,
        "item_name_similarity_e5_cosine": 0.0,
        "main_category_match": int((item["main"] if positive else other["main"]) == (other["main"] if not positive else item["main"])),
        "subcategory_match": int((item["sub"] if positive else other["sub"]) == (other["sub"] if not positive else item["sub"])),
        "image_missing_mask": int(claimant_photos == 0),
        "text_missing_mask": 1,
        "item_name_missing_mask": 1,
        "label_same_physical_item": int(positive),
        "scenario_tag": "P10" if positive else "N08",
        "difficulty": "medium",
    }


def row_to_record(row):
    is_direct = row["mode"] == "direct_claim"
    record = {
        "mode": row["mode"],
        "lost_main_category": row["lost_main_category"],
        "found_main_category": row["found_main_category"],
        "lost_subcategory": row["lost_subcategory"],
        "found_subcategory": row["found_subcategory"],
        "lost_lat": row["lost_lat"],
        "lost_lng": row["lost_lng"],
        "found_lat": row["found_lat"],
        "found_lng": row["found_lng"],
        "lost_timestamp": row["lost_event_timestamp_utc"],
        "found_timestamp": row["found_event_timestamp_utc"],
        "image_similarity_max": row["image_similarity_max"],
        "lost_image_count": int(row["lost_photo_count"]),
        "found_image_count": int(row["found_photo_count"]),
        "found_description_language": row["found_description_language"],
    }
    if not is_direct:
        record["description_similarity"] = row["text_similarity_e5_cosine"]
        record["lost_description_language"] = row["lost_description_language"]
    if row["item_name_missing_mask"] == 0:
        record["item_name_similarity"] = row["item_name_similarity_e5_cosine"]
    return record


def load_script(name):
    import importlib.util
    import os

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "scripts", name + ".py")
    spec = importlib.util.spec_from_file_location("script_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def demo_pair_file_payload():
    base = {
        "mode": "normal",
        "lost_main_category": "Bags & Luggage",
        "found_main_category": "Bags & Luggage",
        "lost_subcategory": "Backpack",
        "found_subcategory": "Backpack",
        "lost_image_count": 1,
        "found_image_count": 3,
        "lost_description_language": "en",
        "found_description_language": "en",
    }
    entries = [
        ("pair_01", "positive", 1, dict(base, image_similarity_max=0.9, description_similarity=0.9, distance_km=0.2, time_difference_hours=2.0)),
        ("pair_02", "positive", 1, dict(base, image_similarity_max=0.75, description_similarity=0.85, distance_km=3.0, time_difference_hours=20.0)),
        ("pair_03", "hard_negative", 0, dict(base, image_similarity_max=0.8, description_similarity=0.9, distance_km=0.1, time_difference_hours=1.0)),
        ("pair_04", "normal_negative", 0, dict(base, image_similarity_max=0.3, description_similarity=0.8, distance_km=35.0, time_difference_hours=80.0)),
    ]
    return {"pairs": [{"name": name, "kind": kind, "label": label, "record": record} for name, kind, label, record in entries]}
