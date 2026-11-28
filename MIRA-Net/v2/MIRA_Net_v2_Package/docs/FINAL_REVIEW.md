# MIRA-Net v2 — Revision Review

## Updated dataset
- 582,670 candidate-pair rows; 29 columns.
- 35,467 train queries × 10 candidates; 7,600 validation queries × 15; 7,600 test queries × 15.
- Exactly one positive per Lost query group.
- Positive type assignment randomized and stratified by split × main category × image mode. Exact 50/30/20 totals are maintained for each split × mode, with category-level integer allocation as close as possible.
- Image availability is randomized within split × category strata at approximately 75/25.
- Category Gate, Other matching rule and private Other Item Name mapping follow v4.1.
- No physical-item identity overlap across train, validation and test.
- Labels agree with physical item identity and pair type.
- No-image rows have availability mask 0 and all six image scores NULL.
- All 50,667 Lost and 582,670 Found post descriptions were rewritten in concise, varied everyday post style, using Bengali/English/mixed wording. Each post ID has one stable description; text generation is independent of label/pair difficulty; 60-character limit retained.
- Brand/model/color/material/scratch/sticker/damage/serial details and Secret Detail/Finder follow-up information are excluded.
- No image paths/URLs/vectors/source-type column.
- E5-derived columns remain blank pending actual E5 processing.
- Location/time columns are derived from private simulated coordinates/timestamps; no raw coordinates or timestamps are stored. Values are synthetic and not production observations.

## Updated model and code
- 14 Model Input features; IDs, taxonomy IDs, pair_type and label are excluded.
- Independent sigmoid modality gates now gate every per-branch representation entering the Fusion Head; no raw branch bypass remains.
- Actual 25/40/50 per-epoch Training row ratios are implemented through within-query negative subsampling, not only BCE class weights.
- Hard/easy negatives are balanced or alternated where possible.
- Pair Type evaluation is corrected to show counts and FP/FN error support instead of one-class PR-AUC/ROC-AUC.
- Separate Image-present and No-image Validation calibrators remain.
- Test is not run during development.

## Verified in this revision
- Dataset generation audit passed (582,670 × 29; category and label consistency; split disjointness; image NULL policy; secret-term policy; unique IDs; one positive per query).
- Python source compile checks passed.
- Training sampler arithmetic verified for 25%, 40%, and 50% per-epoch ratios.
- Model forward and missing-image invariance smoke tests passed using temporary test values.
- One-epoch Training/Validation smoke test passed using disposable placeholder E5 values only; those are not research results and were not written into the final Dataset.

## Not completed by design
- Final E5 values have not been generated for the release CSV.
- No fitted checkpoint or performance metrics are included because E5-derived features have not yet been generated.
- Query-level bootstrap CIs (2,000 resamples) and directional probe code are included; pipeline smoke tests passed with temporary placeholder E5 values, not final research features.
- No Final Test evaluation has been run.
- Synthetic Image values are not DINOv2 outputs; simulated context values are not real map/time measurements.
- Real-world external validation and drift monitoring remain future work.


## Description provenance
The rewritten descriptions are synthetic human-post-style text and are not actual user-authored reports. Their natural wording must not be used to conceal the dataset generation method in any research submission.


## Description provenance
The rewritten descriptions are synthetic human-post-style text, not actual user-authored reports. Natural wording must not be used to conceal the dataset generation method in a research submission.
