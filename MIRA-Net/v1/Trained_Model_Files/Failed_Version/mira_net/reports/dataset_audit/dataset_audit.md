# Dataset audit

Columns removed on load: lost_image_paths, found_image_paths, data_origin

## Overview

| split | rows | positives | negatives | positive_share | direct_claim_rows |
|---|---|---|---|---|---|
| train | 6993 | 1393 | 5600 | 0.1992 | 975 |
| val | 6295 | 295 | 6000 | 0.0469 | 828 |
| test | 6312 | 312 | 6000 | 0.0494 | 825 |

## Integrity checks

| check | passed | detail |
|---|---|---|
| required_columns_present | pass |  |
| forbidden_columns_absent | pass |  |
| pair_id_unique | pass |  |
| mode_values | pass |  |
| split_values | pass |  |
| label_binary | pass |  |
| label_matches_item_identity | pass |  |
| split_group_in_single_split | pass | groups crossing splits=0 |
| lost_physical_item_id_in_single_split | pass | ids crossing splits=0 |
| found_physical_item_id_in_single_split | pass | ids crossing splits=0 |
| lost_post_id_in_single_split | pass | ids crossing splits=0 |
| found_post_id_in_single_split | pass | ids crossing splits=0 |
| main_categories_known | pass |  |
| numeric_columns_complete | pass |  |
| time_difference_recomputes | pass | max_abs_error=0.000033 |
| distance_recomputes | pass | max_abs_error=0.000050 |
| distance_within_bound | pass |  |
| time_within_bound | pass |  |
| image_mask_matches_photo_count | pass |  |
| image_similarity_zero_when_missing | pass |  |
| found_has_three_or_more_photos | pass |  |
| text_similarity_zero_when_missing | pass |  |
| direct_claim_has_no_description | pass |  |
| normal_mode_has_description | pass |  |
| item_similarity_zero_when_missing | pass |  |
| main_match_column_consistent | pass |  |
| sub_match_column_consistent | pass |  |
| normal_mode_subcategory_gate | pass |  |
| normal_cross_main_only_with_other_category | pass |  |
| positive_image_similarity_floor | pass | below_floor=0 |
| similarity_range | pass |  |
| subcategory_belongs_to_main_category | pass | invalid pairs=0 |
| description_language_matches_script | pass | mismatches=0 |
| description_length_within_limit | pass | over_limit=0 |
| description_presence_follows_mode | pass | problems=0 |
| item_names_follow_mask | pass | problems=0 |
| no_placeholder_text_values | pass | placeholder values=0 |
| language_codes | pass | bn,en,mixed |

## Check 1: repeated physical pairs

- rows: 19600
- physical_pairs: 18110
- pairs_used_more_than_once: 474
- rows_in_repeated_pairs: 1964
- repeated_pairs_by_label: {'1': 474}
- all_pairs_by_label: {'0': 17600, '1': 510}
- repeat_count_distribution: {'1': 17636, '2': 84, '3': 100, '4': 106, '5': 80, '6': 68, '7': 26, '8': 8, '9': 2}
- repeated_pairs_with_multiple_scenarios: 465
- repeated_pairs_with_multiple_twin_groups: 421
- repeated_pairs_where_lost_post_changes: 474
- repeated_pairs_where_found_post_changes: 0
- repeated_pairs_where_lost_photo_count_changes: 392
- repeated_pairs_where_found_photo_count_changes: 0
- repeated_pairs_where_lost_time_changes: 449
- repeated_pairs_where_found_time_changes: 0
- repeated_pairs_where_lost_location_changes: 442
- repeated_pairs_where_found_location_changes: 0
- found_posts_reused_across_rows: 500
- positive_weight_min: 0.43572984749455335
- positive_weight_max: 3.9215686274509802
- positive_weight_mean: 1.0
- independent_positive_pairs: 510
- positive_rows: 2000

## Check 2: distance and time

### distance_bins_all

| distance_bin_km | rows | positives | positive_rate |
|---|---|---|---|
| (-0.001, 0.05] | 5599 | 455 | 0.0813 |
| (0.05, 0.2] | 4464 | 469 | 0.1051 |
| (0.2, 0.5] | 2228 | 286 | 0.1284 |
| (0.5, 1.0] | 1020 | 175 | 0.1716 |
| (1.0, 5.0] | 2430 | 435 | 0.1790 |
| (5.0, 20.0] | 2326 | 113 | 0.0486 |
| (20.0, 70.0] | 1533 | 67 | 0.0437 |

### distance_bins_normal

| distance_bin_km | rows | positives | positive_rate |
|---|---|---|---|
| (-0.001, 0.05] | 5540 | 396 | 0.0715 |
| (0.05, 0.2] | 4377 | 382 | 0.0873 |
| (0.2, 0.5] | 2180 | 238 | 0.1092 |
| (0.5, 1.0] | 698 | 112 | 0.1605 |
| (1.0, 5.0] | 1700 | 352 | 0.2071 |
| (5.0, 20.0] | 1483 | 113 | 0.0762 |
| (20.0, 70.0] | 994 | 67 | 0.0674 |

### distance_bins_direct_claim

| distance_bin_km | rows | positives | positive_rate |
|---|---|---|---|
| (-0.001, 0.05] | 59 | 59 | 1.0000 |
| (0.05, 0.2] | 87 | 87 | 1.0000 |
| (0.2, 0.5] | 48 | 48 | 1.0000 |
| (0.5, 1.0] | 322 | 63 | 0.1957 |
| (1.0, 5.0] | 730 | 83 | 0.1137 |
| (5.0, 20.0] | 843 | 0 | 0.0000 |
| (20.0, 70.0] | 539 | 0 | 0.0000 |

### time_bins_all

| signed_time_bin_hours | rows | positives | positive_rate |
|---|---|---|---|
| (-120.101, -24.0] | 528 | 0 | 0.0000 |
| (-12.0, -3.0] | 276 | 33 | 0.1196 |
| (-3.0, 0.0] | 196 | 27 | 0.1378 |
| (0.0, 3.0] | 7396 | 761 | 0.1029 |
| (3.0, 12.0] | 5312 | 536 | 0.1009 |
| (12.0, 24.0] | 1167 | 203 | 0.1740 |
| (24.0, 48.0] | 1252 | 260 | 0.2077 |
| (48.0, 72.0] | 1357 | 76 | 0.0560 |
| (72.0, 120.1] | 2116 | 104 | 0.0491 |

### abs_time_bins_normal

| absolute_time_bin_hours | rows | positives | positive_rate |
|---|---|---|---|
| (-0.001, 1.0] | 1439 | 126 | 0.0876 |
| (1.0, 3.0] | 5622 | 519 | 0.0923 |
| (3.0, 6.0] | 3984 | 308 | 0.0773 |
| (6.0, 12.0] | 1240 | 177 | 0.1427 |
| (12.0, 24.0] | 788 | 149 | 0.1891 |
| (24.0, 48.0] | 1021 | 201 | 0.1969 |
| (48.0, 72.0] | 1115 | 76 | 0.0682 |
| (72.0, 96.0] | 1098 | 65 | 0.0592 |
| (96.0, 120.1] | 665 | 39 | 0.0586 |

### abs_time_bins_direct_claim

| absolute_time_bin_hours | rows | positives | positive_rate |
|---|---|---|---|
| (-0.001, 1.0] | 103 | 19 | 0.1845 |
| (1.0, 3.0] | 431 | 125 | 0.2900 |
| (3.0, 6.0] | 219 | 34 | 0.1553 |
| (6.0, 12.0] | 142 | 49 | 0.3451 |
| (12.0, 24.0] | 379 | 54 | 0.1425 |
| (24.0, 48.0] | 389 | 59 | 0.1517 |
| (48.0, 72.0] | 384 | 0 | 0.0000 |
| (72.0, 96.0] | 362 | 0 | 0.0000 |
| (96.0, 120.1] | 219 | 0 | 0.0000 |

### single_feature_auc

| subset | auc_of_distance | auc_of_absolute_time_gap |
|---|---|---|
| all | 0.5100 | 0.4838 |
| normal | 0.5664 | 0.5186 |
| direct_claim | 0.0677 | 0.2407 |

### scenario_distance_time_quantiles

| scenario_tag | rows | distance_p10 | distance_median | distance_p90 | distance_max | abs_time_p10 | abs_time_median | abs_time_p90 | abs_time_max |
|---|---|---|---|---|---|---|---|---|---|
| N01 | 2112 | 0.0222 | 0.3974 | 6.8736 | 47.2068 | 1.1333 | 5.4417 | 50.2766 | 117.4333 |
| N02 | 3872 | 0.0145 | 0.0671 | 0.3401 | 0.5000 | 0.9500 | 2.5500 | 6.8667 | 12.0000 |
| N03 | 1056 | 0.0152 | 0.0712 | 0.3000 | 0.3001 | 0.9833 | 2.6250 | 6.0000 | 6.0000 |
| N04 | 1760 | 0.0226 | 0.4667 | 3.1548 | 4.9996 | 1.2167 | 5.4000 | 33.7850 | 47.7833 |
| N05 | 2112 | 8.1401 | 17.5483 | 38.6921 | 68.9902 | 55.1184 | 78.4583 | 105.6450 | 119.7000 |
| N06 | 2464 | 0.0059 | 0.0268 | 0.1365 | 0.1999 | 0.9667 | 2.6000 | 4.0000 | 6.0000 |
| N07 | 1408 | 0.0147 | 0.0665 | 0.3272 | 0.4990 | 0.9000 | 2.5167 | 7.2583 | 12.0000 |
| N08 | 1056 | 0.8098 | 4.7406 | 29.9354 | 70.0000 | 1.6084 | 19.1416 | 84.4583 | 116.2333 |
| N09 | 704 | 0.8254 | 4.9709 | 29.2881 | 56.0000 | 1.5600 | 20.5166 | 85.2133 | 114.8667 |
| N10 | 528 | 7.4529 | 16.6149 | 38.9455 | 69.9999 | 54.7167 | 78.7250 | 105.6767 | 119.2833 |
| N11 | 528 | 0.0237 | 0.5143 | 3.4038 | 4.9821 | 29.9067 | 64.9583 | 107.7900 | 119.6333 |
| P01 | 400 | 0.0148 | 0.0723 | 0.3185 | 0.4959 | 0.9650 | 2.6583 | 7.6516 | 12.0000 |
| P02 | 400 | 0.0317 | 0.7459 | 3.5148 | 4.9618 | 1.2316 | 12.8917 | 38.0400 | 47.7833 |
| P03 | 240 | 0.0192 | 0.1532 | 2.2601 | 4.9042 | 1.1483 | 3.6000 | 29.9783 | 47.0667 |
| P04 | 200 | 0.0222 | 0.5955 | 3.4549 | 4.7155 | 1.0650 | 4.5500 | 35.3917 | 47.6333 |
| P05 | 120 | 9.4492 | 17.1247 | 37.9265 | 69.8031 | 0.9634 | 2.6083 | 7.9467 | 12.0000 |
| P06 | 120 | 0.0139 | 0.0741 | 0.3010 | 0.4938 | 55.8850 | 77.3000 | 103.7733 | 117.5833 |
| P07 | 60 | 8.7190 | 16.0987 | 36.5141 | 42.8352 | 54.4750 | 78.1250 | 104.9650 | 115.6500 |
| P08 | 60 | 0.0174 | 0.1336 | 2.3944 | 4.5941 | 1.1667 | 3.3250 | 5.4667 | 5.9333 |
| P09 | 60 | 0.0283 | 0.9222 | 3.7870 | 4.5859 | 1.5750 | 3.9583 | 35.6416 | 42.7500 |
| P10 | 160 | 0.0242 | 0.2334 | 2.7562 | 4.7510 | 1.2316 | 5.7333 | 34.1083 | 45.4667 |
| P11 | 100 | 0.0284 | 0.5131 | 1.9576 | 4.8084 | 1.1467 | 4.6917 | 29.0516 | 45.4500 |
| P12 | 80 | 0.0384 | 0.2594 | 2.7869 | 3.7812 | 1.2134 | 4.3000 | 29.3017 | 45.4667 |

### negative_scenarios_by_distance

| scenario_tag | (-0.001, 0.05] | (0.05, 0.2] | (0.2, 0.5] | (0.5, 1.0] | (1.0, 5.0] | (5.0, 20.0] | (20.0, 70.0] |
|---|---|---|---|---|---|---|---|
| N01 | 441 | 428 | 250 | 238 | 537 | 118 | 100 |
| N02 | 1639 | 1375 | 858 | 0 | 0 | 0 | 0 |
| N03 | 423 | 396 | 237 | 0 | 0 | 0 | 0 |
| N04 | 353 | 330 | 218 | 259 | 600 | 0 | 0 |
| N05 | 0 | 0 | 0 | 0 | 33 | 1252 | 827 |
| N06 | 1586 | 878 | 0 | 0 | 0 | 0 | 0 |
| N07 | 597 | 495 | 316 | 0 | 0 | 0 | 0 |
| N08 | 0 | 0 | 0 | 163 | 383 | 309 | 201 |
| N09 | 0 | 0 | 0 | 96 | 256 | 212 | 140 |
| N10 | 0 | 0 | 0 | 0 | 8 | 322 | 198 |
| N11 | 105 | 93 | 63 | 89 | 178 | 0 | 0 |

### positive_scenarios_by_distance

| scenario_tag | (-0.001, 0.05] | (0.05, 0.2] | (0.2, 0.5] | (0.5, 1.0] | (1.0, 5.0] | (5.0, 20.0] | (20.0, 70.0] |
|---|---|---|---|---|---|---|---|
| P01 | 159 | 153 | 88 | 0 | 0 | 0 | 0 |
| P02 | 57 | 60 | 44 | 62 | 177 | 0 | 0 |
| P03 | 69 | 66 | 36 | 18 | 51 | 0 | 0 |
| P04 | 39 | 32 | 22 | 24 | 83 | 0 | 0 |
| P05 | 0 | 0 | 0 | 0 | 0 | 73 | 47 |
| P06 | 46 | 46 | 28 | 0 | 0 | 0 | 0 |
| P07 | 0 | 0 | 0 | 0 | 0 | 40 | 20 |
| P08 | 18 | 15 | 13 | 2 | 12 | 0 | 0 |
| P09 | 8 | 10 | 7 | 6 | 29 | 0 | 0 |
| P10 | 30 | 45 | 21 | 29 | 35 | 0 | 0 |
| P11 | 17 | 17 | 15 | 19 | 32 | 0 | 0 |
| P12 | 12 | 25 | 12 | 15 | 16 | 0 | 0 |

### negative_scenarios_by_abs_time

| scenario_tag | (-0.001, 1.0] | (1.0, 3.0] | (3.0, 6.0] | (6.0, 12.0] | (12.0, 24.0] | (24.0, 48.0] | (48.0, 72.0] | (72.0, 96.0] | (96.0, 120.1] |
|---|---|---|---|---|---|---|---|---|---|
| N01 | 166 | 587 | 341 | 185 | 301 | 316 | 94 | 71 | 51 |
| N02 | 462 | 1792 | 1112 | 506 | 0 | 0 | 0 | 0 | 0 |
| N03 | 114 | 495 | 447 | 0 | 0 | 0 | 0 | 0 | 0 |
| N04 | 112 | 482 | 332 | 150 | 338 | 346 | 0 | 0 | 0 |
| N05 | 0 | 0 | 0 | 0 | 0 | 0 | 803 | 844 | 465 |
| N06 | 271 | 1126 | 1067 | 0 | 0 | 0 | 0 | 0 | 0 |
| N07 | 188 | 621 | 377 | 222 | 0 | 0 | 0 | 0 | 0 |
| N08 | 49 | 197 | 106 | 56 | 201 | 206 | 84 | 91 | 66 |
| N09 | 35 | 109 | 79 | 37 | 124 | 124 | 90 | 64 | 42 |
| N10 | 0 | 0 | 0 | 0 | 0 | 0 | 210 | 207 | 111 |
| N11 | 0 | 0 | 0 | 0 | 0 | 158 | 142 | 118 | 110 |

### positive_scenarios_by_abs_time

| scenario_tag | (-0.001, 1.0] | (1.0, 3.0] | (3.0, 6.0] | (6.0, 12.0] | (12.0, 24.0] | (24.0, 48.0] | (48.0, 72.0] | (72.0, 96.0] | (96.0, 120.1] |
|---|---|---|---|---|---|---|---|---|---|
| P01 | 44 | 176 | 109 | 71 | 0 | 0 | 0 | 0 | 0 |
| P02 | 22 | 105 | 48 | 23 | 88 | 114 | 0 | 0 | 0 |
| P03 | 20 | 80 | 46 | 36 | 26 | 32 | 0 | 0 | 0 |
| P04 | 19 | 59 | 35 | 17 | 28 | 42 | 0 | 0 | 0 |
| P05 | 15 | 51 | 29 | 25 | 0 | 0 | 0 | 0 | 0 |
| P06 | 0 | 0 | 0 | 0 | 0 | 0 | 50 | 43 | 27 |
| P07 | 0 | 0 | 0 | 0 | 0 | 0 | 26 | 22 | 12 |
| P08 | 3 | 25 | 32 | 0 | 0 | 0 | 0 | 0 | 0 |
| P09 | 3 | 23 | 9 | 5 | 7 | 13 | 0 | 0 | 0 |
| P10 | 10 | 55 | 18 | 22 | 26 | 29 | 0 | 0 | 0 |
| P11 | 6 | 37 | 10 | 14 | 15 | 18 | 0 | 0 | 0 |
| P12 | 3 | 33 | 6 | 13 | 13 | 12 | 0 | 0 | 0 |

## Feature group ablation (gradient boosting, validation split)

| feature_set | val_pr_auc | val_roc_auc |
|---|---|---|
| all features, unconstrained | 0.8673 | 0.9834 |
| without distance and time features | 0.4275 | 0.9042 |
| only distance, time and mode flag | 0.2263 | 0.7626 |
| without image features | 0.4013 | 0.8227 |
| without description features | 0.8673 | 0.9834 |
| direction-constrained: similarities only | 0.8540 | 0.9823 |
| direction-constrained: distance and time only | 0.5616 | 0.9502 |
| direction-constrained: all directional features | 0.4750 | 0.9415 |

## Split structure

| split | rows | positives | negatives | negatives_per_positive | split_groups | group_positive_share_min | group_positive_share_max | independent_positive_pairs | normal_candidates_per_lost_post | direct_claim_positives |
|---|---|---|---|---|---|---|---|---|---|---|
| test | 6312 | 312 | 6000 | 19.2308 | 6 | 0.0432 | 0.0509 | 75 | 20.5506 | 45 |
| train | 6993 | 1393 | 5600 | 4.0201 | 28 | 0.1729 | 0.2232 | 358 | 5.2513 | 247 |
| val | 6295 | 295 | 6000 | 20.3390 | 6 | 0.0402 | 0.0500 | 77 | 22.1336 | 48 |

- negative_scenario_share_max_gap_points: 0.0
- positive_scenario_share_max_gap_points: 7.30877879182964
- train_and_evaluation_group_ratios_overlap: False
- groups_crossing_splits: 0
- physical_pairs_crossing_splits: 0

## Missing values

| column | missing_rows | missing_share | rule | unexpected_missing | unexpected_present | verdict |
|---|---|---|---|---|---|---|
| lost_item_name | 17895 | 0.9130 | missing exactly where the item name mask is 1 | 0 | 0 | expected |
| found_item_name | 17895 | 0.9130 | missing exactly where the item name mask is 1 | 0 | 0 | expected |
| lost_description | 2628 | 0.1341 | missing exactly on direct-claim rows | 0 | 0 | expected |
| lost_description_language | 2628 | 0.1341 | missing exactly on direct-claim rows | 0 | 0 | expected |
| lost_desc_writer_id | 2628 | 0.1341 | missing exactly on direct-claim rows | 0 | 0 | expected |
| lost_image_paths | 3056 | 0.1559 | missing exactly where the Lost post has no photo | 0 | 0 | expected |
| dataset_note | 6933 | 0.3537 | free-text note, optional | 0 | 0 | optional |

### Masked similarity values

| value_column | mask_column | masked_rows | masked_rows_with_nonzero_value | unmasked_rows_with_zero_value |
|---|---|---|---|---|
| image_similarity_max | image_missing_mask | 3056 | 0 | 0 |
| image_similarity_mean | image_missing_mask | 3056 | 0 | 0 |
| image_similarity_top3_mean | image_missing_mask | 3056 | 0 | 0 |
| text_similarity_e5_cosine | text_missing_mask | 2628 | 0 | 0 |
| item_name_similarity_e5_cosine | item_name_missing_mask | 17895 | 0 | 0 |

- lost_path_count_differs_from_photo_count: 0
- found_path_count_differs_from_photo_count: 0

## Label-pure sub-populations

Cells with at least 30 rows and a positive rate of at least 0.6 (the overall positive rate is about 0.10). A cell like this lets a model read the label from a flag or a count instead of from matching evidence.

| features | values | rows | positives | positive_rate |
|---|---|---|---|---|
| mode + distance_bin | direct_claim + <=0.5 | 135 | 135 | 1.0000 |
| has_description + distance_bin | 0 + <=0.5 | 135 | 135 | 1.0000 |
| lost_language + distance_bin | none + <=0.5 | 135 | 135 | 1.0000 |
| subcategory_match | 0 | 100 | 100 | 1.0000 |
| mode + subcategory_match | direct_claim + 0 | 100 | 100 | 1.0000 |
| has_lost_image + subcategory_match | 1 + 0 | 100 | 100 | 1.0000 |
| has_description + subcategory_match | 0 + 0 | 100 | 100 | 1.0000 |
| has_item_name + subcategory_match | 0 + 0 | 100 | 100 | 1.0000 |
| subcategory_match + main_category_match | 0 + 1 | 100 | 100 | 1.0000 |
| subcategory_match + language_cross | 0 + 0 | 100 | 100 | 1.0000 |
| subcategory_match + lost_language | 0 + none | 100 | 100 | 1.0000 |
| subcategory_match + found_before_lost | 0 + 0 | 100 | 100 | 1.0000 |
| has_lost_image + language_cross | 0 + 1 | 83 | 83 | 1.0000 |
| language_cross + lost_photo_count | 1 + 0 | 83 | 83 | 1.0000 |
| subcategory_match + lost_photo_count | 0 + 1 | 82 | 82 | 1.0000 |
| subcategory_match + found_photo_count | 0 + 3 | 66 | 66 | 1.0000 |
| mode + distance_bin | direct_claim + <=0.05 | 59 | 59 | 1.0000 |
| has_description + distance_bin | 0 + <=0.05 | 59 | 59 | 1.0000 |
| lost_language + distance_bin | none + <=0.05 | 59 | 59 | 1.0000 |
| subcategory_match + distance_bin | 0 + <=5 | 51 | 51 | 1.0000 |
| mode + lost_photo_count | direct_claim + 2 | 48 | 48 | 1.0000 |
| has_description + lost_photo_count | 0 + 2 | 48 | 48 | 1.0000 |
| lost_language + lost_photo_count | none + 2 | 48 | 48 | 1.0000 |
| subcategory_match + found_language | 0 + mixed | 44 | 44 | 1.0000 |
| subcategory_match + time_gap_bin | 0 + <=3h | 43 | 43 | 1.0000 |
| subcategory_match + found_language | 0 + en | 35 | 35 | 1.0000 |
| subcategory_match + time_gap_bin | 0 + <=48h | 33 | 33 | 1.0000 |
| subcategory_match + distance_bin | 0 + <=0.5 | 32 | 32 | 1.0000 |

## Consistency checks

- lost_posts: 4288
- lost_posts_with_varying_attributes: 0
- found_posts: 15822
- found_posts_with_varying_attributes: 0
- lost_posts_spanning_both_modes: 0
- twin_groups: 18860
- twin_groups_mixing_labels: 0
- twin_groups_spanning_several_items: 0
- twin_groups_spanning_several_found_posts: 0
- lost_coordinates_outside_country_bounds: 0
- found_coordinates_outside_country_bounds: 0
- positives_with_different_main_category: 25
- positives_with_different_subcategory: 100

## Language labels against description text

| side | language | rows | share_with_latin_letters | share_with_bengali_letters | share_with_question_mark_runs | length_min | length_max |
|---|---|---|---|---|---|---|---|
| lost | bn | 6876 | 0.0000 | 1.0000 | 0.0000 | 3 | 46 |
| lost | en | 6001 | 1.0000 | 0.0000 | 0.0000 | 3 | 46 |
| lost | mixed | 4095 | 1.0000 | 1.0000 | 0.0000 | 7 | 48 |
| found | bn | 7239 | 0.0000 | 1.0000 | 0.0000 | 3 | 60 |
| found | en | 5887 | 1.0000 | 0.0000 | 0.0000 | 3 | 59 |
| found | mixed | 6474 | 1.0000 | 1.0000 | 0.0000 | 8 | 57 |

## Ranking structure (normal mode)

| split | normal_mode_lost_posts | posts_with_exactly_one_positive | posts_without_positive | posts_with_several_positives | mean_candidates_per_post |
|---|---|---|---|---|---|
| test | 267 | 267 | 0 | 0 | 20.5506 |
| train | 1146 | 1146 | 0 | 0 | 5.2513 |
| val | 247 | 247 | 0 | 0 | 22.1336 |

## Data notes

- text_columns_checked: ['lost_description', 'found_description', 'lost_item_name', 'found_item_name']
- share_of_text_values_with_question_mark_runs: {'lost_description': 0.0, 'found_description': 0.0, 'lost_item_name': 0.0, 'found_item_name': 0.0}
- cross_main_pairs: 268
- cross_main_with_lost_other: 268
- cross_main_with_found_other: 0
- physical_pairs_spanning_multiple_twin_groups: 421
- direct_claim_positive_max_distance_km: 4.8084
- direct_claim_positive_max_abs_time_hours: 45.4667
- direct_claim_negative_min_distance_km: 0.5012
- direct_claim_negative_share_beyond_positive_max_distance: 0.6105769230769231
