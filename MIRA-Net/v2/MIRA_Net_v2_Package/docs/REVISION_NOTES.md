# MIRA-Net v2 — Dataset Revision Notes

## Why the earlier percentages differed
The earlier dataset used two separate deterministic cycles: `image_available = 0` for every fourth query, and positive type from a 5:3:2 repeating list. Since the cycles were not aligned, their intersection created different mixes in Image-present and No-image groups. The percentages previously reported came from counting only positive rows in each mode:

- Image-present: 1,050 standard, 570 hard, 405 weak (2,025 positives) = 51.9%, 28.1%, 20.0%.
- No-image: 300 standard, 240 hard, 135 weak (675 positives) = 44.4%, 35.6%, 20.0%.

These were computed from the old CSV, not model predictions or evaluation results. The revision removes both deterministic cycles and uses randomized stratification. The revised exact counts are in `data/dataset_audit.json`.

## Text revision
Descriptions were rewritten using varied short Lost/Found post forms in Bengali and English, with safe common synonyms. The wording is closer to everyday posts, rather than generic phrases such as only `Lost item` or `Found item`. The 60-character project limit is preserved. No private Other Item Name is copied into the public Short Description. Brand, model, color, material, scratch, sticker, damage, serial and Secret Detail content remain prohibited.

Examples:
- Lost: `আমার পেনড্রাইভটা কোথায়?`
- Lost: `Can't find my padlock`
- Found: `একটি গ্লুকোমিটার কুড়িয়ে পেয়েছি`
- Found: `Someone left a puzzle here.`

The examples are synthetic and should be described as human-post-style, not human-authored. No automatic process can guarantee that each generated sentence is indistinguishable from an actual person's writing.

## Location and time revision
The earlier generator sampled `location_distance_km` and `time_difference_hours` directly from distributions selected by `pair_type`. The revised generator creates private synthetic post coordinates and event timestamps, then calculates Haversine distance and absolute time difference. Standard/hard/weak Positive subtype no longer controls context generation. Positive events are generated relative to a Lost event; hard-negative and easy-negative candidates receive different but overlapping latent context scenarios. These values are still synthetic and cannot represent real user/map distributions without external validation.

## Training-ratio revision
The earlier code only changed BCE class weights. The revised code now creates actual per-epoch Training sample ratios while preserving one positive per Lost query:
- 25%: 1 positive + 3 sampled negatives per query.
- 40%: half of queries use 1 negative and half use 2 negatives.
- 50%: 1 positive + 1 sampled negative per query.

Negative examples are resampled each epoch, hard/easy types balanced or alternated where possible. Validation and Test continue to use the full candidate sets.


## Full Short Description rewrite
The two Short Description columns were regenerated for all 50,667 unique Lost posts and 582,670 unique Found posts, with stable per-post text across all Pair rows. The rewritten wording uses concise ordinary Lost/Found phrasing similar to the earlier v1 CSV and the user-approved 50-pair preview. Bengali, English and mixed-language proportions approximate the earlier CSV. The rewrite is independent of label and pair difficulty.

- Unique Lost descriptions: 24,097 / 50,667 posts.
- Unique Found descriptions: 43,495 / 582,670 posts.
- Maximum length: 58 Lost / 60 Found characters.
- Row-weighted mean length: 28.93 Lost / 28.50 Found characters.
- Private Other Item Name leakage into descriptions: 0.
- E5-derived columns remain blank.
- All non-description Dataset values were preserved.
- Synthetic text is human-post-style, not human-authored; it must be disclosed as synthetic in Research documentation.

Reproduce with `python src/rewrite_descriptions.py --input data/MIRA_Net_v2_dataset.csv --output data/MIRA_Net_v2_dataset.csv`.


## 28 November 2026 — Independent double-check corrections
- Corrected the Directional Probe sign convention: every probe increases its input feature; negatively associated features (visible conflict, location distance and time difference) are checked for a non-increasing model logit.
- Features excluded by the selected E0/E1/E2 ablation are now skipped and explicitly labelled instead of being interpreted as zero-change evidence.
- Updated the expanded split query counts and post-rewrite description statistics in the audit documentation.
- Refreshed `data/dataset_audit.json` description statistics from the actual rewritten CSV.
- No dataset rows, labels, model input features or model architecture were changed by these audit corrections.
