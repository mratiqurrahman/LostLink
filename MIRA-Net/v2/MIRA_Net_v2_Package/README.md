# MIRA-Net v2 — Synthetic Dataset and Training Package

## Package status
This package contains the revised MIRA-Net v2 architecture, synthetic Lost–Found candidate-pair dataset, E5 feature-generation script, training and validation experiment scripts, evaluation code, and dataset audit files. It does **not** contain fitted weights. Both E5-derived similarity columns remain blank until the raw text is processed with `intfloat/multilingual-e5-base`.

MIRA-Net v1 Candidate E5 remains frozen and unchanged. v2 has its own schema, dataset, training, validation and independent one-time Final Test.

## Dataset structure
- `data/MIRA_Net_v2_dataset.csv`: 582,670 rows × 29 columns (27 base columns + 2 E5-derived columns).
- `data/split_manifest.csv`: query-level split assignment, kept outside the 29-column dataset.
- `data/taxonomy_reference_map.csv`: canonical v4.1 category/subcategory IDs and Other mapping.
- `data/schema.json`: exact schema and 14 model-input feature definitions.
- `data/column_dictionary.csv`: column purpose and model-input status.
- `data/dataset_audit.json`: dataset integrity and distribution audit.

One row is one Lost–Found candidate pair. Each Lost post is a ranking query with exactly one confirmed positive Found candidate and multiple confirmed negatives.

| Split | Queries | Candidates/query | Rows | Positive | Negative |
|---|---:|---:|---:|---:|---:|
| Train | 35,467 | 10 | 354,670 | 35,467 (10.00%) | 319,203 |
| Validation | 7,600 | 15 | 114,000 | 7,600 (6.67%) | 106,400 |
| Final Test | 7,600 | 15 | 114,000 | 7,600 (6.67%) | 106,400 |

Validation/Test prevalence is a controlled synthetic ranking-benchmark design, not measured production prevalence. Each of the 19 main categories has exactly 400 Lost queries in Validation and Test: 100 No-image and 300 Image-present. One positive is retained for every Lost query to preserve the candidate-ranking task. The query split is approximately 70/15/15 (Train/Validation/Test).

## Why the earlier Image-present / No-image positive mix looked different
The earlier CSV selected positive pair types by a repeating query-ID cycle and selected Image availability using a separate modulo-4 cycle. These independent cycles did not align evenly inside the two image modes. The previously reported figures were calculated directly from the earlier CSV's positive rows:
- Image-present: 1,050 standard / 570 hard / 405 weak = 51.9% / 28.1% / 20.0%.
- No-image: 300 standard / 240 hard / 135 weak = 44.4% / 35.6% / 20.0%.

The revised generator now randomizes Image availability within each split × main-category stratum, then allocates standard/hard/weak positives within each split × main-category × image-mode stratum. Largest-remainder integer allocation preserves the target 50% / 30% / 20% totals for each split and mode while keeping category strata as close as integer counts allow. See `data/dataset_audit.json` for exact counts. Small category/mode cells may differ by one or two pairs because they cannot contain fractional rows.

## Description style and text policy
The entire `lost_short_description` and `found_short_description` columns have been rewritten. The style follows the earlier v1 CSV and the user's approved 50-pair examples: short item-centred Lost/Found posts, varied everyday wording, natural Bengali, English and code-switched phrases, and restrained punctuation/capitalization variation. Descriptions are generated once per post ID, so every row referring to the same Lost or Found post carries the same description. Wording is selected independently of `label` and `pair_type`.

Illustrative examples:
- Lost: `আমার পেনড্রাইভটা কোথায়?`
- Lost: `Can't find my bank passbook`
- Lost: `কেউ কি আমার car key দেখেছেন?`
- Found: `একটি গ্লুকোমিটার কুড়িয়ে পেয়েছি`
- Found: `Someone left a puzzle here`
- Found: `Found: house key`

The descriptions are **synthetic human-post-style examples, not actual user-authored text**. They may read naturally, but no process can guarantee that a reader or detector cannot distinguish every synthetic sentence from real writing. Research reports must disclose that the text is synthetic.

The descriptions do not contain brand, model number, color, material, scratch, sticker, damage, serial number, Secret Detail prompts/answers, or Finder follow-up content. The 60-character limit is retained. For v4.1 `is_other` subcategories, private `lost_item_name` / `found_item_name` values stay in their separate private columns and are never copied into Short Description. The language mix approximately follows the earlier CSV's observed Bengali / English / mixed proportions.

To reproduce the wording rewrite after regenerating the base dataset, run:
```bash
python src/generate_dataset.py
python src/rewrite_descriptions.py --input data/MIRA_Net_v2_dataset.csv --output data/MIRA_Net_v2_dataset.csv
```
This script updates only the two Short Description columns and deliberately leaves the two E5-derived columns blank for later E5 processing. Its audit is saved to `data/description_generation_audit.json`.

**Text limitation:** Category gating means most candidates for a query already share the same subcategory. With Secret Details excluded, short descriptions mainly represent item class, ordinary wording and Bengali-English semantic variation; they cannot reliably identify an individual physical object by themselves. E5 performance must be measured after real E5 feature generation, not assumed in advance.

## Category gate
Category/subcategory IDs are canonical numeric IDs from v4.1 (19 main categories, 272 subcategories). Category Gate runs before MIRA-Net:
- Normal subcategories require the same main category and same subcategory.
- Main Category `Other` may match another Main Category `Other` or a regular-category subcategory marked `is_other`.
- A regular category's `Other` subcategory may match itself or Main Category `Other`.

IDs stay in the CSV for Gate, auditing and category-wise evaluation, but are not Model Input features.

## Privacy and labels
- `label=1`: confirmed same physical item (standard, hard or weak positive).
- `label=0`: confirmed different physical items (easy or hard negative).
- Uncertain identity is excluded/unlabeled.
- `pair_type` is metadata for sampling and error analysis, never a model input.
- Brand, model number, color, material, scratch, sticker, damage, serial number, Secret Detail prompts/answers, and Finder follow-up Q&A are excluded.
- No `data_origin`, `synthetic_or_original`, image path, image URL, image file, raw image embedding, or vector column exists in the CSV.
- Synthetic generation is disclosed in research documentation, not through a CSV source-type column.

## Image features
Six numeric image scores are synthetic proxies in [0,1], not live DINOv2 outputs: global similarity, local similarity, local match coverage, visible conflict, image quality, and view availability. Similarity/coverage/quality/availability are higher-is-better; higher visible conflict means more conflict. No-image rows (`Lost` has no usable photo; `Found` still has at least three photos) use `image_modality_available=0` and all six scores as NULL, not zero.

The future live visual pipeline should retain private originals, apply ISNet/rembg with boundary/artifact checks, use DINOv2 representations, compare Lost-photo × Found-photo matrices, and use comparable-view and robust multi-correspondence matching. Synthetic-score training cannot establish real DINOv2 performance. Validate and, where needed, retrain/adapt with genuine DINOv2-derived features before deployment claims.

## Location and time feature generation
The CSV contains only `location_distance_km` and `time_difference_hours`, not coordinates or timestamps. The generator creates private synthetic Bangladesh-region post coordinates and synthetic event timestamps, then calculates geographic distance with the Haversine formula and absolute event-time difference from those simulated records. Positive subtype (standard/hard/weak) does not control these features. Positive Found events are simulated relative to the Lost event; hard-negative candidates are sampled from a near/recent scenario and easy-negative candidates from a broad independent scenario, with deliberate overlap. These are still **synthetic values**, not real map measurements, real user events, or observed production distributions. The generated class distributions must not be presented as real-world evidence.

## E5 feature preparation
Generate the two derived features before training:

```bash
pip install -r requirements.txt
python src/prepare_e5_features.py --input data/MIRA_Net_v2_dataset.csv --output data/MIRA_Net_v2_dataset_e5.csv --device auto
```

The script uses `intfloat/multilingual-e5-base`, the v1-compatible `query: ` prefix, 128-token maximum sequence length, normalized embeddings and cosine similarity. It fills:
- `item_name_similarity_e5_cosine`
- `text_similarity_e5_cosine`

## Model inputs and fusion
There are 14 inputs: Item Name availability + two E5 similarities; Location distance + availability; Time difference + availability; Image availability + six synthetic image scores. IDs, category/subcategory IDs, `pair_type` and `label` are excluded from Model Input.

Text, Location, Time and Image use separate encoders. Independent sigmoid modality gates are applied. Both the summed representation and per-modality representations entering the Fusion Head are gated; raw ungated modality embeddings cannot bypass the gates. Missing modalities contribute zero and their missing evidence is not redistributed or renormalized to other branches.

## Training and ratio experiments
Run one selected configuration:

```bash
python src/train.py --dataset data/MIRA_Net_v2_dataset_e5.csv --split-manifest data/split_manifest.csv --output-dir outputs/E2_R04 --experiment E2 --target-positive-ratio 0.4 --device auto
```

Run the nine E0/E1/E2 × 25%/40%/50% Validation settings across the three initial fixed seeds (11, 23, 37), for 27 runs total:

```bash
python src/run_experiments.py --dataset data/MIRA_Net_v2_dataset_e5.csv --split-manifest data/split_manifest.csv --output-root outputs/grid --device auto
```

After selecting the Validation configuration, repeat that configuration with the five fixed seeds 11, 23, 37, 41 and 53 before freezing it. Final Test is run once only after that freeze.

The complete Train CSV contains 354,670 rows with one positive per query (10% positive). The requested 25% / 40% / 50% experiments are now **actual per-epoch training sample ratios**, produced by keeping each query's positive and sampling negatives within that query:
- 25%: 1 positive + 3 negatives per query.
- 40%: alternate 1-positive/1-negative and 1-positive/2-negative query samples (50% of queries each), producing approximately 40% overall (40.00% when rounded for the odd full Training query count).
- 50%: 1 positive + 1 negative per query.

Hard and easy negatives are balanced or alternated when possible. Negative candidates are resampled each epoch; no CSV rows are duplicated. Validation and Test retain all candidates and are unchanged across ratio experiments. Thus the ratios describe the actual rows seen by the optimizer in an epoch, not the raw CSV prevalence and not class weights.

- E0: Global image feature only (within the full multimodal model).
- E1: Global + Local image features.
- E2: Global + Local + Coverage + Visible Conflict + Quality.
- View Availability is a separate ablation with `--include-view-availability`.
- Training objective: unweighted BCE on sampled training pairs + pairwise softplus ranking loss within each Lost query group.
- Checkpoint selection: Validation MRR, then Recall@5, then PR-AUC.
- Separate Image-present and No-image Platt calibrators are fitted on Validation only. Ranking metrics use raw logits.
- Query-level bootstrap: 2,000 resamples of complete Lost-query groups for 95% CIs on Recall@1, Recall@5 and MRR.
- Directional probes increase one active input feature at a time on Validation only. Positive-support features are checked for a non-decreasing logit; conflict, distance and time are checked for a non-increasing logit. Features omitted by the selected E0/E1/E2 ablation are skipped. Expected directions are diagnostic, not hard monotonic constraints.
- Final Test is never used for checkpoint selection.

## Evaluation and safeguards
Validation/Test reports include overall, category × image-mode, image-mode metrics; ranking Recall@1/Recall@5/MRR; calibration; and false-positive/false-negative examples by pair ID. Pair-type reporting is restricted to label-consistent error support (counts, score summaries, FP/FN counts); one-class Pair Type slices are not reported with misleading ROC-AUC or PR-AUC. The default 0.5 classification threshold is diagnostic only, not a product threshold.

MIRA-Net does not create a staff manual-review approval queue or use T_low/T_high as ownership decisions. Its scores support candidate retrieval and ranking only. Ownership remains subject to the separate mandatory Secret Detail Verification and Finder approval workflow.

Direct Claim is separate and is not included in these 582,670 ordinary candidate pairs. Secret Detail Verification remains mandatory outside MIRA-Net for all potential-positive paths, including Image, No-image and Direct Claim. Contact disclosure and handover require successful verification and Finder approval.


Run directional probes after a Validation checkpoint is selected:

```bash
python src/directional_probes.py --dataset data/MIRA_Net_v2_dataset_e5.csv --split-manifest data/split_manifest.csv --model-dir outputs/selected_config --output outputs/selected_config/directional_probes.json --device auto
```

Final Test is a one-time evaluation after model freeze:

```bash
python src/evaluate.py --dataset data/MIRA_Net_v2_dataset_e5.csv --split-manifest data/split_manifest.csv --model-dir outputs/E2_R04 --split test --output outputs/E2_R04/final_test_report.json --device auto
```

The evaluator writes a dataset-level `FINAL_TEST_EVALUATION_LOCK.json` and refuses a second Test evaluation. Do not use Test to tune features, thresholds or model selection. Validation and the one-time Final Test report query-level bootstrap 95% confidence intervals for Recall@1, Recall@5 and MRR using 2,000 resamples of complete Lost-query groups.

## Current scientific limitations
1. Text and image values in this initial benchmark are synthetic; the text is human-post-style but not human-authored.
2. Secret-detail-free short text has limited within-subcategory physical-item identity information.
3. Synthetic image scores do not prove live DINOv2 performance.
4. Location and time values are calculated from synthetic coordinates/timestamps and do not represent observed real-world distributions.
5. This benchmark uses one positive per Lost query. Its prevalence and metrics do not represent verified real-world LostLink traffic.
6. Category-level and mode-level reports must be interpreted with their support counts; bootstrap intervals are provided for the primary overall ranking metrics.
7. Real-world external validation and model-drift monitoring remain future steps.
