import os
import tempfile

import numpy as np

from mira_net.config import MAX_DISTANCE_KM, MAX_TIME_HOURS
from mira_net.data import split_tables
from mira_net.features import (
    FeatureBuilder,
    RawPairs,
    clean_description,
    detect_language,
    pair_category_index,
    raw_from_records,
    raw_from_table,
)
from tests.helpers import make_table, row_to_record


def fitted_builder(language_mode="gated", both_far_mode="doc"):
    table = make_table(0)
    train = split_tables(table)["train"]
    builder = FeatureBuilder(both_far_mode=both_far_mode, language_mode=language_mode).fit(raw_from_table(train))
    return builder, table


def minimal_record(**changes):
    record = {
        "mode": "normal",
        "lost_main_category": "Bags & Luggage",
        "found_main_category": "Bags & Luggage",
        "lost_subcategory": "Backpack",
        "found_subcategory": "Backpack",
        "image_similarity_max": 0.8,
        "lost_image_count": 1,
        "found_image_count": 3,
        "description_similarity": 0.85,
        "distance_km": 0.5,
        "time_difference_hours": 2.0,
        "lost_description_language": "en",
        "found_description_language": "en",
    }
    record.update(changes)
    return record


def test_feature_matrix_is_finite_and_has_expected_shape():
    builder, table = fitted_builder()
    raw = raw_from_table(table)
    scalars, categories = builder.transform(raw)
    assert scalars.shape == (len(table), builder.n_scalar)
    assert np.isfinite(scalars).all()
    assert categories.min() >= 0 and categories.max() < builder.n_categories


def test_missing_evidence_is_neutral():
    builder, table = fitted_builder()
    raw = raw_from_table(table)
    scalars, _ = builder.transform(raw)
    names = list(builder.names)
    no_image = raw.lost_image_count == 0
    assert no_image.any()
    assert np.allclose(scalars[no_image, names.index("image_similarity_max")], 0.0)
    assert np.allclose(scalars[no_image, names.index("log_image_pair_count")], 0.0)
    assert np.allclose(scalars[no_image, names.index("has_lost_image")], 0.0)
    no_description = ~raw.has_description
    assert no_description.any()
    assert np.allclose(scalars[no_description, names.index("description_similarity_same_language")], 0.0)
    assert np.allclose(scalars[no_description, names.index("description_similarity_cross_language")], 0.0)
    no_item = ~raw.has_item_name
    assert np.allclose(scalars[no_item, names.index("item_name_similarity")], 0.0)


def test_table_and_record_routes_agree():
    builder, table = fitted_builder()
    subset = table.sample(150, random_state=1).reset_index(drop=True)
    from_table, categories_table = builder.transform(raw_from_table(subset))
    records = [row_to_record(row) for _, row in subset.iterrows()]
    from_records, categories_records = builder.transform(raw_from_records(records))
    assert np.array_equal(categories_table, categories_records)
    assert np.allclose(from_table, from_records, atol=5e-3), np.abs(from_table - from_records).max()


def test_language_detection_and_cleaning():
    assert detect_language("black wallet") == "en"
    assert detect_language("\u0995\u09be\u09b2\u09cb \u09ac\u09cd\u09af\u09be\u0997") == "bn"
    assert detect_language("\u0995\u09be\u09b2\u09cb wallet") == "mixed"
    assert detect_language("12345") == ""
    assert detect_language(None) == ""
    assert clean_description("  Black   WALLET ") == "black wallet"


def test_category_index_is_orientation_free():
    first = pair_category_index(["Other"], ["Keys & Locks"])
    second = pair_category_index(["Keys & Locks"], ["Other"])
    same = pair_category_index(["Keys & Locks"], ["Keys & Locks"])
    assert first[0] == second[0] == same[0]


def test_unknown_category_is_rejected():
    try:
        pair_category_index(["Unlisted"], ["Keys & Locks"])
    except ValueError:
        return
    raise AssertionError("an unknown category must raise")


def test_distance_and_time_are_capped():
    builder, _ = fitted_builder()
    far = raw_from_records([minimal_record(distance_km=500.0, time_difference_hours=2000.0)])
    cap = raw_from_records([minimal_record(distance_km=MAX_DISTANCE_KM, time_difference_hours=MAX_TIME_HOURS)])
    assert np.allclose(builder.transform(far)[0], builder.transform(cap)[0])
    early = raw_from_records([minimal_record(time_difference_hours=-5000.0)])
    early_cap = raw_from_records([minimal_record(time_difference_hours=-MAX_TIME_HOURS)])
    assert np.allclose(builder.transform(early)[0], builder.transform(early_cap)[0])


def test_builder_json_roundtrip():
    builder, table = fitted_builder()
    raw = raw_from_table(table.head(40))
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "builder.json")
        builder.save(path)
        loaded = FeatureBuilder.load(path)
    assert loaded.names == builder.names and loaded.signs == builder.signs
    assert np.allclose(loaded.transform(raw)[0], builder.transform(raw)[0])


def test_direction_signs():
    builder = FeatureBuilder()
    signs = dict(zip(builder.names, builder.signs))
    for name in ("image_similarity_max", "description_similarity_same_language", "description_similarity_cross_language", "item_name_similarity", "same_subcategory"):
        assert signs[name] == 1, name
    for name in ("log_distance_km", "log_hours_found_after", "log_hours_found_before", "both_far", "log_image_pair_count"):
        assert signs[name] == -1, name
    for name in ("has_lost_image", "has_description", "is_direct_claim", "main_category_match", "has_item_name"):
        assert signs[name] == 0, name


def test_language_modes_change_feature_layout():
    gated = FeatureBuilder(language_mode="gated")
    flag = FeatureBuilder(language_mode="flag")
    assert "language_cross" not in gated.names
    assert "language_cross" in flag.names
    assert "description_similarity" in flag.names
    assert "description_similarity_cross_language" in gated.names
    assert FeatureBuilder(both_far_mode="off").n_scalar == gated.n_scalar - 1


def test_cross_language_activates_only_the_cross_feature():
    builder, _ = fitted_builder()
    names = list(builder.names)
    cross = builder.transform(raw_from_records([minimal_record(lost_description_language="bn", found_description_language="en")]))[0][0]
    same = builder.transform(raw_from_records([minimal_record(lost_description_language="en", found_description_language="en")]))[0][0]
    assert cross[names.index("description_similarity_same_language")] == 0.0
    assert cross[names.index("description_similarity_cross_language")] != 0.0
    assert same[names.index("description_similarity_cross_language")] == 0.0
    assert same[names.index("description_similarity_same_language")] != 0.0


def test_record_routes_for_images_and_direct_claims():
    builder, _ = fitted_builder()
    rng = np.random.default_rng(0)
    lost = rng.normal(size=(2, 8))
    found = rng.normal(size=(3, 8))
    record = minimal_record()
    record.pop("image_similarity_max")
    record.pop("lost_image_count")
    record.pop("found_image_count")
    record["lost_image_embeddings"] = lost
    record["found_image_embeddings"] = found
    raw = raw_from_records([record])
    lost_norm = lost / np.linalg.norm(lost, axis=1, keepdims=True)
    found_norm = found / np.linalg.norm(found, axis=1, keepdims=True)
    assert abs(raw.image_similarity_max[0] - (lost_norm @ found_norm.T).max()) < 1e-12
    assert raw.lost_image_count[0] == 2 and raw.found_image_count[0] == 3
    direct = raw_from_records([minimal_record(mode="direct_claim")])
    assert bool(direct.is_direct_claim[0]) and not bool(direct.has_description[0])
    assert direct.lost_language[0] == 0
    matrix_record = minimal_record(image_similarity_matrix=[[0.2, 0.7], [0.1, 0.4]])
    matrix_raw = raw_from_records([matrix_record])
    assert abs(matrix_raw.image_similarity_max[0] - 0.7) < 1e-12
    no_image = raw_from_records([minimal_record(lost_image_count=0)])
    assert no_image.image_similarity_max[0] == 0.0 and no_image.lost_image_count[0] == 0


def test_raw_pairs_take_copy_concatenate():
    table = make_table(0)
    raw = raw_from_table(table)
    part = raw.take(np.arange(10))
    assert len(part) == 10
    clone = part.copy()
    clone.distance_km[:] = 99.0
    assert not np.allclose(part.distance_km, 99.0)
    joined = RawPairs.concatenate([part, clone])
    assert len(joined) == 20


def test_missing_values_in_model_columns_are_rejected():
    table = make_table(0).head(40).copy()
    for column in ("location_distance_km", "image_similarity_max", "main_category_match"):
        broken = table.copy()
        broken.loc[broken.index[0], column] = np.nan
        try:
            raw_from_table(broken)
        except ValueError as error:
            assert column in str(error)
            continue
        raise AssertionError("missing values in %s must be rejected" % column)
    wrong_mode = table.copy()
    wrong_mode.loc[wrong_mode.index[0], "mode"] = "other"
    try:
        raw_from_table(wrong_mode)
    except ValueError:
        return
    raise AssertionError("an unknown mode must be rejected")


def test_non_finite_serving_values_are_rejected():
    builder, _ = fitted_builder()
    for field in ("description_similarity", "distance_km", "time_difference_hours", "image_similarity_max"):
        raw = raw_from_records([minimal_record(**{field: float("nan")})])
        try:
            builder.transform(raw)
        except ValueError:
            continue
        raise AssertionError("a missing %s must be rejected" % field)
    unbounded = raw_from_records([minimal_record(distance_km=float("inf"))])
    capped = raw_from_records([minimal_record(distance_km=MAX_DISTANCE_KM)])
    assert np.allclose(builder.transform(unbounded)[0], builder.transform(capped)[0])
