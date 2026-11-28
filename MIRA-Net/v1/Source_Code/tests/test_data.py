import os
import tempfile

import numpy as np
import pandas as pd

from mira_net.config import FORBIDDEN_COLUMNS
from mira_net.data import haversine_km, physical_pair_key, read_table, sample_weights, split_tables, validate_table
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
