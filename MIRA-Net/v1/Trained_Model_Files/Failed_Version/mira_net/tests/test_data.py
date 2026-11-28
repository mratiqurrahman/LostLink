import os
import tempfile

import numpy as np
import pandas as pd

from mira_net.config import FORBIDDEN_COLUMNS
from mira_net.data import (
    apply_prior_factor,
    haversine_km,
    physical_pair_key,
    prior_matching_factor,
    read_table,
    sample_weights,
    split_tables,
    validate_table,
)
from tests.helpers import make_table


def failed_checks(report):
    return [item["check"] for item in report["checks"] if not item["passed"]]


def test_validator_accepts_valid_table():
    report = validate_table(make_table(0))
    assert report["passed"], failed_checks(report)


def test_validator_flags_wrong_label():
    table = make_table(0)
    table.loc[0, "label_same_physical_item"] = 1 - int(table.loc[0, "label_same_physical_item"])
    assert "label_matches_item_identity" in failed_checks(validate_table(table))


def test_validator_flags_low_positive_image_similarity():
    table = make_table(0)
    index = table[(table["label_same_physical_item"] == 1) & (table["image_missing_mask"] == 0)].index[0]
    table.loc[index, "image_similarity_max"] = 0.3
    assert "positive_image_similarity_floor" in failed_checks(validate_table(table))


def test_validator_flags_split_leak():
    table = make_table(0)
    group = table.loc[0, "split_group_id"]
    other = "val" if table.loc[0, "dataset_split"] != "val" else "test"
    index = table[table["split_group_id"] == group].index[1]
    table.loc[index, "dataset_split"] = other
    assert "split_group_in_single_split" in failed_checks(validate_table(table))


def test_validator_flags_wrong_distance():
    table = make_table(0)
    table.loc[3, "location_distance_km"] = table.loc[3, "location_distance_km"] + 5.0
    assert "distance_recomputes" in failed_checks(validate_table(table))


def test_validator_flags_unknown_subcategory():
    table = make_table(0)
    table.loc[5, "lost_subcategory"] = "Unlisted Subcategory"
    assert "subcategory_belongs_to_main_category" in failed_checks(validate_table(table))


def table_with_descriptions():
    table = make_table(0)
    samples = {
        "bn": "\u0995\u09be\u09b2\u09cb \u09ac\u09cd\u09af\u09be\u0997",
        "en": "black bag",
        "mixed": "\u0995\u09be\u09b2\u09cb bag",
    }
    table["lost_description"] = [samples[value] if isinstance(value, str) else None for value in table["lost_description_language"]]
    table["found_description"] = [samples[value] for value in table["found_description_language"]]
    return table


def test_validator_checks_description_script_and_length():
    table = table_with_descriptions()
    report = validate_table(table)
    assert report["passed"], failed_checks(report)
    names = [item["check"] for item in report["checks"]]
    assert "description_language_matches_script" in names and "description_length_within_limit" in names
    damaged = table.copy()
    index = damaged[damaged["lost_description_language"] == "bn"].index[0]
    damaged.loc[index, "lost_description"] = "??? ????"
    assert "description_language_matches_script" in failed_checks(validate_table(damaged))
    long_text = table.copy()
    long_text.loc[0, "found_description"] = "black bag " * 8
    long_text.loc[0, "found_description_language"] = "en"
    assert "description_length_within_limit" in failed_checks(validate_table(long_text))


def test_validator_skips_text_checks_when_text_columns_are_absent():
    names = [item["check"] for item in validate_table(make_table(0))["checks"]]
    assert "description_language_matches_script" not in names


def test_read_table_handles_separators_bom_and_forbidden_columns():
    table = make_table(0).head(30)
    table = table.assign(lost_image_path="a.jpg", found_image_path="b.jpg", data_origin="x")
    with tempfile.TemporaryDirectory() as directory:
        tab_path = os.path.join(directory, "table.tsv")
        comma_path = os.path.join(directory, "table.csv")
        table.to_csv(tab_path, sep="\t", index=False, encoding="utf-8")
        table.to_csv(comma_path, index=False, encoding="utf-8-sig")
        for path in (tab_path, comma_path):
            loaded, dropped = read_table(path)
            assert set(dropped) == {"lost_image_path", "found_image_path", "data_origin"}
            assert not any(name in loaded.columns for name in FORBIDDEN_COLUMNS)
            assert len(loaded) == 30
            assert "pair_id" in loaded.columns


def test_sample_weights_balance_repeated_positives():
    table = make_table(0)
    train = split_tables(table)["train"]
    positive = train[train["label_same_physical_item"] == 1].iloc[0]
    copies = pd.DataFrame([positive.to_dict() for _ in range(3)])
    copies["pair_id"] = ["COPY-1", "COPY-2", "COPY-3"]
    extended = pd.concat([train, copies], ignore_index=True)
    weights = sample_weights(extended, pair_balanced=True)
    labels = extended["label_same_physical_item"].to_numpy()
    assert abs(weights[labels == 1].mean() - 1.0) < 1e-9
    assert abs(weights[labels == 0].mean() - 1.0) < 1e-9
    key = physical_pair_key(extended)
    repeated = (key == key[extended.index[-1]]).to_numpy()
    assert repeated.sum() == 4
    assert weights[repeated].max() < weights[(labels == 1) & ~repeated].min()
    plain = sample_weights(extended, pair_balanced=False)
    assert np.allclose(plain, 1.0)


def test_direct_claim_negative_weight_multiplier():
    table = make_table(0)
    weights = sample_weights(table, pair_balanced=False, direct_claim_negative_weight=2.5)
    selected = (table["mode"] == "direct_claim") & (table["label_same_physical_item"] == 0)
    assert np.allclose(weights[selected.to_numpy()], 2.5)
    assert np.allclose(weights[~selected.to_numpy()], 1.0)


def test_haversine_known_distance():
    distance = float(haversine_km(0.0, 0.0, 0.0, 1.0))
    assert abs(distance - 111.195) < 0.05
    assert float(haversine_km(23.8, 90.4, 23.8, 90.4)) == 0.0


def test_split_tables_cover_every_row():
    table = make_table(0)
    parts = split_tables(table)
    assert sum(len(part) for part in parts.values()) == len(table)
    for name, part in parts.items():
        assert (part["dataset_split"] == name).all()


def test_prior_matching_factor_and_weights():
    train = np.array([1] * 20 + [0] * 80)
    reference = np.array([1] * 5 + [0] * 100)
    factor = prior_matching_factor(train, reference)
    assert abs(factor - 5.0) < 1e-12
    weights = apply_prior_factor(np.ones(len(train)), train, factor)
    assert np.allclose(weights[train == 1], 1.0) and np.allclose(weights[train == 0], 5.0)
    weighted_negatives_per_positive = weights[train == 0].sum() / weights[train == 1].sum()
    assert abs(weighted_negatives_per_positive - 100 / 5) < 1e-12
    assert prior_matching_factor(np.zeros(10), reference) == 1.0
    assert prior_matching_factor(train, np.ones(10)) == 1.0


def test_read_table_can_keep_forbidden_columns_for_the_audit():
    table = make_table(0).head(20).assign(lost_image_paths="a.jpg", found_image_paths="b.jpg", data_origin="x")
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "table.csv")
        table.to_csv(path, index=False, encoding="utf-8-sig")
        kept, present = read_table(path, keep_forbidden=True)
        dropped, present_again = read_table(path)
    assert set(present) == set(present_again) == {"lost_image_paths", "found_image_paths", "data_origin"}
    assert "data_origin" in kept.columns and "data_origin" not in dropped.columns
