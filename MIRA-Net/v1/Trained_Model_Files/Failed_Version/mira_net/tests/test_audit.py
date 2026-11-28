import numpy as np

from mira_net.audit import (
    masked_value_report,
    missing_value_report,
    path_count_report,
    purity_scan,
    repeated_pair_report,
    split_report,
)
from mira_net.data import validate_table
from tests.helpers import make_table
from tests.test_data import failed_checks, table_with_descriptions


def full_table():
    table = table_with_descriptions()
    table["lost_item_name"] = None
    table["found_item_name"] = None
    table["lost_desc_writer_id"] = [None if mode == "direct_claim" else "W1" for mode in table["mode"]]
    table["lost_image_paths"] = [";".join("l%d.jpg" % index for index in range(int(count))) if count > 0 else None for count in table["lost_photo_count"]]
    table["found_image_paths"] = [";".join("f%d.jpg" % index for index in range(int(count))) for count in table["found_photo_count"]]
    return table


def validation_view(table):
    return table.drop(columns=["lost_image_paths", "found_image_paths"])


def test_missing_value_report_accepts_expected_patterns():
    report = missing_value_report(full_table())
    verdicts = dict(zip(report["column"], report["verdict"]))
    assert verdicts["lost_description"] == "expected"
    assert verdicts["lost_item_name"] == "expected"
    assert verdicts["lost_image_paths"] == "expected"
    assert verdicts["lost_desc_writer_id"] == "expected"
    assert "UNEXPECTED" not in set(report["verdict"])


def test_missing_value_report_flags_unexpected_patterns():
    table = full_table()
    normal_index = table[table["mode"] == "normal"].index[0]
    table.loc[normal_index, "lost_description"] = None
    table.loc[3, "location_distance_km"] = np.nan
    direct_index = table[table["mode"] == "direct_claim"].index[0]
    table.loc[direct_index, "lost_description_language"] = "en"
    report = missing_value_report(table).set_index("column")
    assert report.loc["lost_description", "verdict"] == "UNEXPECTED"
    assert report.loc["lost_description", "unexpected_missing"] == 1
    assert report.loc["lost_description_language", "unexpected_present"] == 1
    assert report.loc["location_distance_km", "verdict"] == "UNEXPECTED"
    assert report.loc["location_distance_km", "rule"].startswith("no rule")


def test_masked_value_report_and_path_counts():
    table = full_table()
    clean = masked_value_report(table)
    assert (clean["masked_rows_with_nonzero_value"] == 0).all() and (clean["unmasked_rows_with_zero_value"] == 0).all()
    assert path_count_report(table) == {"lost_path_count_differs_from_photo_count": 0, "found_path_count_differs_from_photo_count": 0}
    damaged = table.copy()
    masked_index = damaged[damaged["text_missing_mask"] == 1].index[0]
    damaged.loc[masked_index, "text_similarity_e5_cosine"] = 0.5
    report = masked_value_report(damaged).set_index("value_column")
    assert report.loc["text_similarity_e5_cosine", "masked_rows_with_nonzero_value"] == 1
    damaged.loc[0, "lost_photo_count"] = damaged.loc[0, "lost_photo_count"] + 1
    assert path_count_report(damaged)["lost_path_count_differs_from_photo_count"] == 1


def test_split_report_structure_and_integrity():
    table = make_table(0)
    frame, summary = split_report(table)
    assert list(frame["split"]) == ["test", "train", "val"]
    assert frame["rows"].sum() == len(table)
    assert summary["groups_crossing_splits"] == 0 and summary["physical_pairs_crossing_splits"] == 0
    assert summary["negative_scenario_share_max_gap_points"] >= 0.0
    broken = table.copy()
    group = broken.loc[0, "split_group_id"]
    other = "val" if broken.loc[0, "dataset_split"] != "val" else "test"
    broken.loc[broken[broken["split_group_id"] == group].index[1], "dataset_split"] = other
    assert split_report(broken)[1]["groups_crossing_splits"] >= 1


def test_repeated_pair_and_purity_reports_run_on_valid_tables():
    table = make_table(0)
    report = repeated_pair_report(table)
    assert report["physical_pairs"] > 0 and report["rows"] == len(table)
    scan = purity_scan(table, min_rows=5, min_rate=0.9)
    assert set(scan.columns) >= {"features", "values", "rows", "positives", "positive_rate"} or scan.empty


def test_validator_flags_missing_value_semantics():
    table = validation_view(full_table())
    assert validate_table(table)["passed"], failed_checks(validate_table(table))
    normal_index = table[table["mode"] == "normal"].index[0]
    broken = table.copy()
    broken.loc[normal_index, "lost_description"] = None
    assert "description_presence_follows_mode" in failed_checks(validate_table(broken))
    named = table.copy()
    named.loc[normal_index, "lost_item_name"] = "adapter"
    assert "item_names_follow_mask" in failed_checks(validate_table(named))
    placeholder = table.copy()
    placeholder.loc[normal_index, "found_description"] = "nan"
    assert "no_placeholder_text_values" in failed_checks(validate_table(placeholder))
