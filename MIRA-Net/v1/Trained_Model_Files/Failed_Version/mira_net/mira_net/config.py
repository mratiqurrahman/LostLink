import json
from dataclasses import dataclass, field, asdict

MAIN_CATEGORIES = (
    "Electronics & Gadgets",
    "Bags & Luggage",
    "Personal Accessories",
    "Jewelry & Ornaments",
    "Clothing & Footwear",
    "Documents & Cards",
    "Keys & Locks",
    "Books & Stationery",
    "Money & Financial Items",
    "Household Items",
    "Sports & Fitness Equipment",
    "Tools & Equipment",
    "Medical & Health Items",
    "Toys & Games",
    "Musical Instruments",
    "Vehicle Accessories",
    "Baby & Kids Items",
    "Personal Care & Beauty",
    "Other",
)

OTHER_LABEL = "Other"
MODE_NORMAL = "normal"
MODE_DIRECT = "direct_claim"
CALIBRATION_MODES = ("image", "no_image", "direct_claim")

MAX_DISTANCE_KM = 70.0
MAX_TIME_HOURS = 120.0
MIN_TRUE_IMAGE_SIMILARITY = 0.60
DESCRIPTION_MAX_CHARS = 60

FORBIDDEN_COLUMNS = (
    "lost_image_path",
    "found_image_path",
    "lost_image_paths",
    "found_image_paths",
    "data_origin",
)

REQUIRED_COLUMNS = (
    "pair_id",
    "mode",
    "lost_post_id",
    "found_post_id",
    "lost_physical_item_id",
    "found_physical_item_id",
    "split_group_id",
    "dataset_split",
    "lost_main_category",
    "found_main_category",
    "lost_subcategory",
    "found_subcategory",
    "lost_description_language",
    "found_description_language",
    "lost_event_timestamp_utc",
    "found_event_timestamp_utc",
    "lost_lat",
    "lost_lng",
    "found_lat",
    "found_lng",
    "lost_photo_count",
    "found_photo_count",
    "time_difference_hours",
    "location_distance_km",
    "image_similarity_max",
    "text_similarity_e5_cosine",
    "item_name_similarity_e5_cosine",
    "main_category_match",
    "subcategory_match",
    "image_missing_mask",
    "text_missing_mask",
    "item_name_missing_mask",
    "label_same_physical_item",
    "scenario_tag",
)

PAIR_MONITOR_EPOCHS = (5, 10, 15, 20, 25, 30, 35, 40)


@dataclass
class AugmentConfig:
    enabled: bool = True
    image_drop_prob: float = 0.08
    distance_floor_sigma_km: float = 0.02
    distance_relative_sigma: float = 0.10
    time_noise_prob: float = 0.5
    time_noise_sigma_hours: float = 1.5
    time_noise_max_hours: float = 3.0
    image_similarity_sigma: float = 0.03
    text_similarity_sigma: float = 0.02
    similarity_scale_jitter: float = 0.06


@dataclass
class TrainConfig:
    architecture: str = "monotone"
    activation: str = "default"
    hidden: tuple = (64, 32)
    dropout: float = 0.1
    embedding_dim: int = 4
    both_far_mode: str = "doc"
    language_mode: str = "gated"
    learning_rate: float = 5e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    max_epochs: int = 40
    patience: int = 8
    seeds: tuple = (11, 23, 37, 41, 53)
    pair_balanced_weights: bool = False
    prior_match: bool = True
    direct_claim_negative_weight: float = 1.0
    augment: AugmentConfig = field(default_factory=AugmentConfig)

    def to_dict(self):
        data = asdict(self)
        data["hidden"] = list(self.hidden)
        data["seeds"] = list(self.seeds)
        return data

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        augment = AugmentConfig(**data.pop("augment", {}))
        data["hidden"] = tuple(data.get("hidden", (64, 32)))
        data["seeds"] = tuple(data.get("seeds", (11, 23, 37, 41, 53)))
        return cls(augment=augment, **data)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))
