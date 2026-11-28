# MIRA-Net v2 Model Specification — Revised

## Purpose
MIRA-Net ranks post-gate Lost–Found candidate pairs. E5 (`intfloat/multilingual-e5-base`) only generates text embeddings and text semantic-similarity features; it does not classify pairs or decide ownership. DINOv2 is the intended source for future real image features, while the current benchmark image values are synthetic numeric proxies. MIRA-Net combines available E5, image, location and time evidence to rank candidate relevance; it does not establish ownership. Mandatory Secret Detail Verification, Finder follow-up and Finder approval remain separate application-level checks for every potential-positive path.

## Inputs
The CSV has 29 columns (27 base + 2 E5-derived) and 582,670 candidate-pair rows. The 14 Model Input features are:
1. `item_name_comparison_available`
2. `item_name_similarity_e5_cosine`
3. `text_similarity_e5_cosine`
4. `location_distance_km`
5. `location_available`
6. `time_difference_hours`
7. `time_available`
8. `image_modality_available`
9. `image_global_similarity`
10. `image_local_similarity`
11. `image_local_match_coverage`
12. `image_visible_conflict_score`
13. `image_quality_score`
14. `image_view_availability`

IDs, category/subcategory IDs, `pair_type`, and `label` are excluded from Model Input. Category Gate runs upstream using canonical v4.1 taxonomy IDs.

## Architecture
- Separate Text, Location, Time and Image encoders.
- Text branch receives Item Name availability + two E5 cosine scores.
- Location and Time branches each receive numeric difference + availability mask.
- Image branch receives image availability + six synthetic image scores.
- Each modality receives an independent sigmoid gate; gates are not softmax-normalized.
- Both the modality-summed representation and each per-modality representation passed to the Fusion Head are gated. The Fusion Head receives no raw ungated branch bypass.
- If a modality is absent, its branch contribution is exactly zero. Missing image evidence is not redistributed or renormalized into other modalities.
- Missing numeric values are zero-filled only alongside explicit availability masks; no-image scores are NULL in the CSV.
- Distance and time differences use `log1p` transformation.

## Training objective and positive-ratio experiments
- Objective: standard BCE on the sampled training pairs + 0.25 pairwise softplus ranking loss within Lost query groups.
- The complete Training CSV has one positive and nine negatives per query (10% positive). For experiments, all positives are retained and negatives are sampled per query each epoch:
  - 25%: 1 positive + 3 sampled negatives.
  - 40%: alternate 1 or 2 sampled negatives per query (half the queries each), producing approximately 40% overall (40.00% when rounded for the odd full Training query count).
  - 50%: 1 positive + 1 sampled negative.
- Hard/easy negative types are balanced or alternated where possible. Negative candidates are resampled each epoch; CSV rows are not duplicated.
- Validation/Test use all candidate rows and keep the same candidate-group structure across experiments.
- Checkpoint selection: Validation MRR, then Recall@5, then PR-AUC.
- Separate Image-present and No-image Platt calibrators are fitted on Validation only. Ranking metrics use raw logits.
- Initial experiment grid uses fixed seeds 11, 23 and 37; repeat the selected Validation configuration with fixed seeds 11, 23, 37, 41 and 53.
- Use 2,000 complete-query bootstrap resamples for 95% confidence intervals on Recall@1, Recall@5 and MRR.
- One-feature-at-a-time directional probes are diagnostic only; do not impose monotonic constraints unless a later Validation study explicitly justifies them.

## Split design
- Train: 35,467 Lost queries × 10 candidates = 354,670 rows.
- Validation: 7,600 Lost queries × 15 candidates = 114,000 rows.
- Final Test: 7,600 Lost queries × 15 candidates = 114,000 rows.
- In each of the 19 main categories, Validation and Test each contain 100 No-image and 300 Image-present queries.
- Query-level split is approximately 70/15/15; physical item identities are disjoint across splits.

## Experiments
- E0: Global image similarity only (within the multimodal model).
- E1: Global + Local similarity.
- E2: Global + Local + Coverage + Visible Conflict + Quality.
- View Availability is a separate ablation.

## Data semantics
- Positive = confirmed same physical item, including standard/hard/weak positive.
- Negative = confirmed different physical items, including easy/hard negative.
- Uncertain identity = excluded/unlabeled.
- `pair_type` is metadata, not a Model Input feature.
- Six Image scores are synthetic proxies, not DINOv2 output.
- Location/Time distances are derived from private synthetic coordinates/timestamps, not real user or map data.
- Short Descriptions use varied natural Bengali/English Lost/Found wording, taxonomy-safe synonyms and no secret attributes; they remain synthetic, not human-authored.

## Safety boundary
Secret prompts/answers, brand/model/color/material/scratch/sticker/damage/serial details, and Finder follow-up Q&A are excluded. Every potential-positive pair must pass separate Secret Detail Verification before contact disclosure or handover.

## Current limitations
The model has not been trained with final E5 features. Synthetic benchmark results cannot establish real user, real context or live DINOv2 performance. A real-world external validation set and drift monitoring remain future work. MIRA-Net does not make ownership decisions or introduce a staff manual-review approval queue.
