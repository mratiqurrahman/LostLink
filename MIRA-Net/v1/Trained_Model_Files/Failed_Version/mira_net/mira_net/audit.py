import itertools
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import MODE_DIRECT, MODE_NORMAL, OTHER_LABEL
from .data import LABEL_COLUMN, physical_pair_key, sample_weights, validate_table
from .features import FeatureBuilder, raw_from_table

DISTANCE_BINS = (0.0, 0.05, 0.2, 0.5, 1.0, 5.0, 20.0, 70.0001)
TIME_BINS = (-120.1, -24.0, -12.0, -3.0, 0.0, 3.0, 12.0, 24.0, 48.0, 72.0, 120.1)
ABS_TIME_BINS = (0.0, 1.0, 3.0, 6.0, 12.0, 24.0, 48.0, 72.0, 96.0, 120.1)


def frame_to_markdown(frame, digits=4):
    if frame is None or len(frame) == 0:
        return "(no rows)"
    columns = list(frame.columns)
    lines = ["| " + " | ".join(str(column) for column in columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                cells.append("" if value != value else ("%.*f" % (digits, value)))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def repeated_pair_report(table):
    key = physical_pair_key(table)
    frame = table.assign(pair_key=key)
    counts = frame["pair_key"].value_counts()
    repeated_keys = counts[counts > 1].index
    repeated = frame[frame["pair_key"].isin(repeated_keys)]
    grouped = repeated.groupby("pair_key")
    changes = pd.DataFrame({
        "rows": grouped.size(),
        "scenario_tags": grouped["scenario_tag"].nunique(),
        "twin_groups": grouped["twin_group_id"].nunique() if "twin_group_id" in frame.columns else grouped.size() * 0 + 1,
        "lost_posts": grouped["lost_post_id"].nunique(),
        "found_posts": grouped["found_post_id"].nunique(),
        "lost_photo_counts": grouped["lost_photo_count"].nunique(),
        "found_photo_counts": grouped["found_photo_count"].nunique(),
        "lost_timestamps": grouped["lost_event_timestamp_utc"].nunique(),
        "found_timestamps": grouped["found_event_timestamp_utc"].nunique(),
        "lost_locations": grouped["lost_lat"].nunique(),
        "found_locations": grouped["found_lat"].nunique(),
        "label": grouped[LABEL_COLUMN].first(),
    })
    labels = frame.groupby("pair_key")[LABEL_COLUMN].first()
    weights = sample_weights(table, pair_balanced=True)
    positive = table[LABEL_COLUMN].to_numpy() == 1
    found_post_reuse = frame.groupby("found_post_id").size()
    report = {
        "rows": int(len(table)),
        "physical_pairs": int(len(counts)),
        "pairs_used_more_than_once": int(len(repeated_keys)),
        "rows_in_repeated_pairs": int(counts[counts > 1].sum()),
        "repeated_pairs_by_label": {str(int(k)): int(v) for k, v in labels.loc[repeated_keys].value_counts().items()},
        "all_pairs_by_label": {str(int(k)): int(v) for k, v in labels.value_counts().items()},
        "repeat_count_distribution": {str(int(k)): int(v) for k, v in counts.value_counts().sort_index().items()},
        "repeated_pairs_with_multiple_scenarios": int((changes["scenario_tags"] > 1).sum()),
        "repeated_pairs_with_multiple_twin_groups": int((changes["twin_groups"] > 1).sum()),
        "repeated_pairs_where_lost_post_changes": int((changes["lost_posts"] > 1).sum()),
        "repeated_pairs_where_found_post_changes": int((changes["found_posts"] > 1).sum()),
        "repeated_pairs_where_lost_photo_count_changes": int((changes["lost_photo_counts"] > 1).sum()),
        "repeated_pairs_where_found_photo_count_changes": int((changes["found_photo_counts"] > 1).sum()),
        "repeated_pairs_where_lost_time_changes": int((changes["lost_timestamps"] > 1).sum()),
        "repeated_pairs_where_found_time_changes": int((changes["found_timestamps"] > 1).sum()),
        "repeated_pairs_where_lost_location_changes": int((changes["lost_locations"] > 1).sum()),
        "repeated_pairs_where_found_location_changes": int((changes["found_locations"] > 1).sum()),
        "found_posts_reused_across_rows": int((found_post_reuse > 1).sum()),
        "positive_weight_min": float(weights[positive].min()) if positive.any() else float("nan"),
        "positive_weight_max": float(weights[positive].max()) if positive.any() else float("nan"),
        "positive_weight_mean": float(weights[positive].mean()) if positive.any() else float("nan"),
        "independent_positive_pairs": int(labels.sum()),
        "positive_rows": int(positive.sum()),
    }
    return report


def share_table(table, column, bins, label):
    cut = pd.cut(table[column], bins, include_lowest=True)
    grouped = table.groupby(cut, observed=True)[LABEL_COLUMN]
    frame = pd.DataFrame({"rows": grouped.size(), "positives": grouped.sum(), "positive_rate": grouped.mean()}).reset_index()
    frame[label] = frame[column].astype(str)
    return frame[[label, "rows", "positives", "positive_rate"]]


def scenario_by_bin(table, column, bins):
    cut = pd.cut(table[column], bins, include_lowest=True)
    counts = pd.crosstab(table["scenario_tag"], cut)
    counts.columns = [str(item) for item in counts.columns]
    return counts.reset_index()


def distance_time_report(table):
    frame = table.copy()
    frame["abs_time_hours"] = frame["time_difference_hours"].abs()
    labels = frame[LABEL_COLUMN]
    normal = frame["mode"] == MODE_NORMAL
    direct = frame["mode"] == MODE_DIRECT
    result = {
        "distance_bins_all": share_table(frame, "location_distance_km", DISTANCE_BINS, "distance_bin_km"),
        "distance_bins_normal": share_table(frame[normal], "location_distance_km", DISTANCE_BINS, "distance_bin_km"),
        "distance_bins_direct_claim": share_table(frame[direct], "location_distance_km", DISTANCE_BINS, "distance_bin_km"),
        "time_bins_all": share_table(frame, "time_difference_hours", TIME_BINS, "signed_time_bin_hours"),
        "abs_time_bins_normal": share_table(frame[normal], "abs_time_hours", ABS_TIME_BINS, "absolute_time_bin_hours"),
        "abs_time_bins_direct_claim": share_table(frame[direct], "abs_time_hours", ABS_TIME_BINS, "absolute_time_bin_hours"),
        "negative_scenarios_by_distance": scenario_by_bin(frame[labels == 0], "location_distance_km", DISTANCE_BINS),
        "positive_scenarios_by_distance": scenario_by_bin(frame[labels == 1], "location_distance_km", DISTANCE_BINS),
        "negative_scenarios_by_abs_time": scenario_by_bin(frame[labels == 0], "abs_time_hours", ABS_TIME_BINS),
        "positive_scenarios_by_abs_time": scenario_by_bin(frame[labels == 1], "abs_time_hours", ABS_TIME_BINS),
    }
    auc_rows = []
    for name, part in (("all", frame), ("normal", frame[normal]), ("direct_claim", frame[direct])):
        if part[LABEL_COLUMN].nunique() == 2:
            auc_rows.append({
                "subset": name,
                "auc_of_distance": float(roc_auc_score(part[LABEL_COLUMN], part["location_distance_km"])),
                "auc_of_absolute_time_gap": float(roc_auc_score(part[LABEL_COLUMN], part["abs_time_hours"])),
            })
    result["single_feature_auc"] = pd.DataFrame(auc_rows)
    quantiles = []
    for tag, part in frame.groupby("scenario_tag"):
        quantiles.append({
            "scenario_tag": tag,
            "rows": int(len(part)),
            "distance_p10": float(part["location_distance_km"].quantile(0.1)),
            "distance_median": float(part["location_distance_km"].median()),
            "distance_p90": float(part["location_distance_km"].quantile(0.9)),
            "distance_max": float(part["location_distance_km"].max()),
            "abs_time_p10": float(part["abs_time_hours"].quantile(0.1)),
            "abs_time_median": float(part["abs_time_hours"].median()),
            "abs_time_p90": float(part["abs_time_hours"].quantile(0.9)),
            "abs_time_max": float(part["abs_time_hours"].max()),
        })
    result["scenario_distance_time_quantiles"] = pd.DataFrame(quantiles)
    return result


def fit_boosting(train_x, train_y, weights, categorical_mask, constraints):
    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        min_samples_leaf=20,
        categorical_features=categorical_mask,
        monotonic_cst=constraints,
        random_state=0,
    )
    model.fit(train_x, train_y, sample_weight=weights)
    return model


def feature_group_ablation(tables):
    train = tables["train"]
    validation = tables["val"]
    raw_train = raw_from_table(train)
    raw_validation = raw_from_table(validation)
    builder = FeatureBuilder("doc").fit(raw_train)
    train_scalars, train_categories = builder.transform(raw_train)
    validation_scalars, validation_categories = builder.transform(raw_validation)
    train_x = np.column_stack([train_scalars, train_categories])
    validation_x = np.column_stack([validation_scalars, validation_categories])
    names = list(builder.names) + ["main_category"]
    signs = dict(zip(builder.names, builder.signs))
    train_y = train[LABEL_COLUMN].to_numpy(dtype=int)
    validation_y = validation[LABEL_COLUMN].to_numpy(dtype=int)
    weights = sample_weights(train)
    distance_time = {"log_distance_km", "log_hours_found_after", "log_hours_found_before", "both_far"}
    similarity = {"image_similarity_max", "description_similarity", "item_name_similarity"}
    image_group = {"image_similarity_max", "has_lost_image", "log_image_pair_count"}
    description_group = {"description_similarity", "has_description"}
    everything = set(names)

    def run(label, use, constrained=None):
        columns = [index for index, name in enumerate(names) if name in use]
        mask = [names[index] == "main_category" for index in columns]
        constraints = None
        if constrained:
            constraints = [signs.get(names[index], 0) if names[index] in constrained else 0 for index in columns]
        model = fit_boosting(train_x[:, columns], train_y, weights, mask if any(mask) else None, constraints)
        probabilities = model.predict_proba(validation_x[:, columns])[:, 1]
        return {
            "feature_set": label,
            "val_pr_auc": float(average_precision_score(validation_y, probabilities)),
            "val_roc_auc": float(roc_auc_score(validation_y, probabilities)),
        }

    constrained_all = {name for name, sign in signs.items() if sign != 0}
    rows = [
        run("all features, unconstrained", everything),
        run("without distance and time features", everything - distance_time),
        run("only distance, time and mode flag", distance_time | {"is_direct_claim"}),
        run("without image features", everything - image_group),
        run("without description features", everything - description_group),
        run("direction-constrained: similarities only", everything, similarity),
        run("direction-constrained: distance and time only", everything, distance_time),
        run("direction-constrained: all directional features", everything, constrained_all),
    ]
    return pd.DataFrame(rows)


def data_notes(table):
    notes = {}
    text_columns = [name for name in ("lost_description", "found_description", "lost_item_name", "found_item_name") if name in table.columns]
    notes["text_columns_checked"] = text_columns
    placeholder_share = {}
    for name in text_columns:
        values = table[name].dropna().astype(str)
        if len(values):
            placeholder_share[name] = float((values.str.contains(r"\?{2,}", regex=True)).mean())
    notes["share_of_text_values_with_question_mark_runs"] = placeholder_share
    normal = table[table["mode"] == MODE_NORMAL]
    cross = normal[normal["main_category_match"] == 0]
    notes["cross_main_pairs"] = int(len(cross))
    notes["cross_main_with_lost_other"] = int((cross["lost_main_category"] == OTHER_LABEL).sum())
    notes["cross_main_with_found_other"] = int((cross["found_main_category"] == OTHER_LABEL).sum())
    if "twin_group_id" in table.columns:
        key = physical_pair_key(table)
        groups_per_pair = table.assign(pair_key=key).groupby("pair_key")["twin_group_id"].nunique()
        notes["physical_pairs_spanning_multiple_twin_groups"] = int((groups_per_pair > 1).sum())
    direct = table[table["mode"] == MODE_DIRECT]
    positives = direct[direct[LABEL_COLUMN] == 1]
    negatives = direct[direct[LABEL_COLUMN] == 0]
    if len(positives) and len(negatives):
        notes["direct_claim_positive_max_distance_km"] = float(positives["location_distance_km"].max())
        notes["direct_claim_positive_max_abs_time_hours"] = float(positives["time_difference_hours"].abs().max())
        notes["direct_claim_negative_min_distance_km"] = float(negatives["location_distance_km"].min())
        notes["direct_claim_negative_share_beyond_positive_max_distance"] = float(
            (negatives["location_distance_km"] > positives["location_distance_km"].max()).mean()
        )
    return notes


BANGLADESH_LAT = (20.5, 26.7)
BANGLADESH_LNG = (88.0, 92.8)
PURITY_MIN_ROWS = 30
PURITY_MIN_RATE = 0.6
PURITY_MAX_CELLS = 60


def consistency_report(table):
    report = {}
    lost_columns = [
        "lost_physical_item_id", "lost_main_category", "lost_subcategory", "lost_lat", "lost_lng",
        "lost_event_timestamp_utc", "lost_photo_count",
    ]
    found_columns = [
        "found_physical_item_id", "found_main_category", "found_subcategory", "found_lat", "found_lng",
        "found_event_timestamp_utc", "found_photo_count",
    ]
    for side, columns, key in (("lost", lost_columns, "lost_post_id"), ("found", found_columns, "found_post_id")):
        spread = table.groupby(key)[columns].nunique(dropna=False)
        report[side + "_posts"] = int(len(spread))
        report[side + "_posts_with_varying_attributes"] = int((spread > 1).any(axis=1).sum())
    report["lost_posts_spanning_both_modes"] = int((table.groupby("lost_post_id")["mode"].nunique() > 1).sum())
    if "twin_group_id" in table.columns:
        groups = table.groupby("twin_group_id").agg(
            labels=(LABEL_COLUMN, "nunique"),
            lost_items=("lost_physical_item_id", "nunique"),
            found_items=("found_physical_item_id", "nunique"),
            found_posts=("found_post_id", "nunique"),
        )
        report["twin_groups"] = int(len(groups))
        report["twin_groups_mixing_labels"] = int((groups["labels"] > 1).sum())
        report["twin_groups_spanning_several_items"] = int(((groups["lost_items"] > 1) | (groups["found_items"] > 1)).sum())
        report["twin_groups_spanning_several_found_posts"] = int((groups["found_posts"] > 1).sum())
    for side in ("lost", "found"):
        latitude = table[side + "_lat"]
        longitude = table[side + "_lng"]
        outside = (latitude < BANGLADESH_LAT[0]) | (latitude > BANGLADESH_LAT[1]) | (longitude < BANGLADESH_LNG[0]) | (longitude > BANGLADESH_LNG[1])
        report[side + "_coordinates_outside_country_bounds"] = int(outside.sum())
    positives = table[table[LABEL_COLUMN] == 1]
    report["positives_with_different_main_category"] = int((positives["lost_main_category"] != positives["found_main_category"]).sum())
    report["positives_with_different_subcategory"] = int((positives["lost_subcategory"] != positives["found_subcategory"]).sum())
    return report


def language_text_report(table):
    rows = []
    for side in ("lost", "found"):
        text_column = side + "_description"
        language_column = side + "_description_language"
        if text_column not in table.columns or language_column not in table.columns:
            continue
        part = table[[text_column, language_column]].dropna()
        text = part[text_column].astype(str)
        frame = part.assign(
            with_question_mark_run=text.str.contains(r"\?\?", regex=True),
            with_latin_letters=text.str.contains(r"[A-Za-z]", regex=True),
            with_bengali_letters=text.str.contains("[\u0980-\u09FF]", regex=True),
            length=text.str.len(),
        )
        grouped = frame.groupby(language_column)
        summary = pd.DataFrame({
            "rows": grouped.size(),
            "share_with_latin_letters": grouped["with_latin_letters"].mean(),
            "share_with_bengali_letters": grouped["with_bengali_letters"].mean(),
            "share_with_question_mark_runs": grouped["with_question_mark_run"].mean(),
            "length_min": grouped["length"].min(),
            "length_max": grouped["length"].max(),
        }).reset_index().rename(columns={language_column: "language"})
        summary.insert(0, "side", side)
        rows.append(summary)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def ranking_structure_report(table):
    normal = table[table["mode"] == MODE_NORMAL]
    per_post = normal.groupby(["dataset_split", "lost_post_id"])[LABEL_COLUMN].agg(["size", "sum"]).reset_index()
    rows = []
    for split, part in per_post.groupby("dataset_split"):
        rows.append({
            "split": split,
            "normal_mode_lost_posts": int(len(part)),
            "posts_with_exactly_one_positive": int((part["sum"] == 1).sum()),
            "posts_without_positive": int((part["sum"] == 0).sum()),
            "posts_with_several_positives": int((part["sum"] > 1).sum()),
            "mean_candidates_per_post": float(part["size"].mean()),
        })
    return pd.DataFrame(rows)


def purity_scan(table, min_rows=PURITY_MIN_ROWS, min_rate=PURITY_MIN_RATE):
    frame = pd.DataFrame({
        "mode": table["mode"].to_numpy(),
        "has_lost_image": (table["lost_photo_count"].to_numpy() > 0).astype(int),
        "has_description": (table["text_missing_mask"].to_numpy() == 0).astype(int),
        "has_item_name": (table["item_name_missing_mask"].to_numpy() == 0).astype(int),
        "subcategory_match": table["subcategory_match"].to_numpy().astype(int),
        "main_category_match": table["main_category_match"].to_numpy().astype(int),
    })
    lost_language = table["lost_description_language"].fillna("none").to_numpy()
    found_language = table["found_description_language"].fillna("none").to_numpy()
    frame["language_cross"] = (
        ((lost_language == "bn") & (found_language == "en")) | ((lost_language == "en") & (found_language == "bn"))
    ).astype(int)
    frame["lost_language"] = lost_language
    frame["found_language"] = found_language
    frame["lost_photo_count"] = np.minimum(table["lost_photo_count"].to_numpy(), 4)
    frame["found_photo_count"] = table["found_photo_count"].to_numpy()
    frame["lost_main_category"] = table["lost_main_category"].to_numpy()
    frame["distance_bin"] = pd.cut(table["location_distance_km"].to_numpy(), [-1, 0.05, 0.5, 5, 20, 71], labels=["<=0.05", "<=0.5", "<=5", "<=20", "<=70"]).astype(str)
    frame["time_gap_bin"] = pd.cut(np.abs(table["time_difference_hours"].to_numpy()), [-1, 3, 12, 48, 121], labels=["<=3h", "<=12h", "<=48h", "<=120h"]).astype(str)
    frame["found_before_lost"] = (table["time_difference_hours"].to_numpy() < 0).astype(int)
    frame["label"] = table[LABEL_COLUMN].to_numpy()
    features = [name for name in frame.columns if name != "label"]
    rows = []
    for size in (1, 2):
        for combo in itertools.combinations(features, size):
            grouped = frame.groupby(list(combo))["label"].agg(["size", "sum", "mean"]).reset_index()
            grouped = grouped[(grouped["size"] >= min_rows) & (grouped["mean"] >= min_rate)]
            columns = [grouped[name].tolist() for name in combo]
            for position in range(len(grouped)):
                rows.append({
                    "features": " + ".join(combo),
                    "values": " + ".join(str(column[position]) for column in columns),
                    "rows": int(grouped["size"].iloc[position]),
                    "positives": int(grouped["sum"].iloc[position]),
                    "positive_rate": float(grouped["mean"].iloc[position]),
                })
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result = result.sort_values(["positive_rate", "rows"], ascending=[False, False]).reset_index(drop=True)
    return result.head(PURITY_MAX_CELLS)


def missing_value_report(table):
    direct = (table["mode"] == MODE_DIRECT).to_numpy()
    no_item = (table["item_name_missing_mask"] == 1).to_numpy()
    no_image = (table["lost_photo_count"] == 0).to_numpy()
    rules = {
        "lost_description": ("missing exactly on direct-claim rows", direct),
        "lost_description_language": ("missing exactly on direct-claim rows", direct),
        "lost_desc_writer_id": ("missing exactly on direct-claim rows", direct),
        "lost_item_name": ("missing exactly where the item name mask is 1", no_item),
        "found_item_name": ("missing exactly where the item name mask is 1", no_item),
        "lost_image_paths": ("missing exactly where the Lost post has no photo", no_image),
    }
    optional = {"dataset_note": "free-text note, optional"}
    rows = []
    for column in table.columns:
        missing = table[column].isna().to_numpy()
        if column in rules:
            rule, expected = rules[column]
            unexpected_missing = int((missing & ~expected).sum())
            unexpected_present = int((~missing & expected).sum())
            verdict = "expected" if unexpected_missing == 0 and unexpected_present == 0 else "UNEXPECTED"
        elif column in optional:
            rule, unexpected_missing, unexpected_present = optional[column], 0, 0
            verdict = "optional"
        elif missing.any():
            rule, unexpected_missing, unexpected_present = "no rule: this column must be complete", int(missing.sum()), 0
            verdict = "UNEXPECTED"
        else:
            continue
        rows.append({
            "column": column,
            "missing_rows": int(missing.sum()),
            "missing_share": float(missing.mean()),
            "rule": rule,
            "unexpected_missing": unexpected_missing,
            "unexpected_present": unexpected_present,
            "verdict": verdict,
        })
    return pd.DataFrame(rows)


def masked_value_report(table):
    pairs = (
        ("image_similarity_max", "image_missing_mask"),
        ("image_similarity_mean", "image_missing_mask"),
        ("image_similarity_top3_mean", "image_missing_mask"),
        ("text_similarity_e5_cosine", "text_missing_mask"),
        ("item_name_similarity_e5_cosine", "item_name_missing_mask"),
    )
    rows = []
    for value_column, mask_column in pairs:
        if value_column not in table.columns or mask_column not in table.columns:
            continue
        masked = (table[mask_column] == 1).to_numpy()
        zero = (table[value_column] == 0).to_numpy()
        rows.append({
            "value_column": value_column,
            "mask_column": mask_column,
            "masked_rows": int(masked.sum()),
            "masked_rows_with_nonzero_value": int((masked & ~zero).sum()),
            "unmasked_rows_with_zero_value": int((~masked & zero).sum()),
        })
    return pd.DataFrame(rows)


def path_count_report(table):
    report = {}
    for side in ("lost", "found"):
        column = side + "_image_paths"
        counts_column = side + "_photo_count"
        if column not in table.columns or counts_column not in table.columns:
            continue
        listed = table[column].fillna("").astype(str).map(lambda value: len([part for part in re.split(r"[;|,]", value) if part.strip()]))
        report[side + "_path_count_differs_from_photo_count"] = int((listed.to_numpy() != table[counts_column].to_numpy()).sum())
    return report


def split_report(table):
    frame = table.copy()
    frame["_label"] = frame[LABEL_COLUMN]
    key = physical_pair_key(frame)
    frame["_pair"] = key
    rows = []
    for split, part in frame.groupby("dataset_split"):
        positives = int(part["_label"].sum())
        negatives = int(len(part) - positives)
        groups = part.groupby("split_group_id")["_label"].agg(["size", "sum"])
        share = groups["sum"] / groups["size"]
        normal = part[part["mode"] == MODE_NORMAL]
        per_post = normal.groupby("lost_post_id")["_label"].agg(["size", "sum"])
        rows.append({
            "split": split,
            "rows": int(len(part)),
            "positives": positives,
            "negatives": negatives,
            "negatives_per_positive": float(negatives / max(1, positives)),
            "split_groups": int(len(groups)),
            "group_positive_share_min": float(share.min()),
            "group_positive_share_max": float(share.max()),
            "independent_positive_pairs": int(part.loc[part["_label"] == 1, "_pair"].nunique()),
            "normal_candidates_per_lost_post": float(per_post["size"].mean()) if len(per_post) else float("nan"),
            "direct_claim_positives": int(((part["mode"] == MODE_DIRECT) & (part["_label"] == 1)).sum()),
        })
    result = pd.DataFrame(rows)
    shares = {}
    for label, name in ((0, "negative"), (1, "positive")):
        counts = pd.crosstab(frame.loc[frame["_label"] == label, "scenario_tag"], frame.loc[frame["_label"] == label, "dataset_split"], normalize="columns") * 100.0
        spread = (counts.max(axis=1) - counts.min(axis=1)).max() if len(counts.columns) > 1 else 0.0
        shares[name + "_scenario_share_max_gap_points"] = float(spread)
    ratios = result.set_index("split")
    train_range = (ratios.loc["train", "group_positive_share_min"], ratios.loc["train", "group_positive_share_max"]) if "train" in ratios.index else None
    others = [name for name in ratios.index if name != "train"]
    overlap = None
    if train_range is not None and others:
        evaluation_max = max(ratios.loc[name, "group_positive_share_max"] for name in others)
        overlap = bool(evaluation_max >= train_range[0])
    summary = dict(shares)
    summary["train_and_evaluation_group_ratios_overlap"] = overlap
    summary["groups_crossing_splits"] = int((frame.groupby("split_group_id")["dataset_split"].nunique() > 1).sum())
    summary["physical_pairs_crossing_splits"] = int((frame.groupby("_pair")["dataset_split"].nunique() > 1).sum())
    return result, summary


def build_audit(table, tables, full_table=None):
    complete = table if full_table is None else full_table
    split_frame, split_summary = split_report(table)
    return {
        "validation": validate_table(table),
        "repeated_pairs": repeated_pair_report(table),
        "distance_time": distance_time_report(table),
        "feature_group_ablation": feature_group_ablation(tables),
        "notes": data_notes(table),
        "consistency": consistency_report(table),
        "language_text": language_text_report(table),
        "ranking_structure": ranking_structure_report(table),
        "purity_scan": purity_scan(table),
        "missing_values": missing_value_report(complete),
        "masked_values": masked_value_report(complete),
        "path_counts": path_count_report(complete),
        "split_report": split_frame,
        "split_summary": split_summary,
    }
