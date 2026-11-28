# Build and Audit Notes — Revised Dataset/Model Package

- Dataset generation seed: 20261128 (revised generator; deterministic reproduction).
- Rows: 582,670; columns: 29 (27 base + 2 E5-derived, pending).
- Text: synthetic concise everyday Lost/Found posts, Bengali and English, with varied post wording and safe item-class synonyms. Descriptions exclude secret attributes and remain <=60 characters. Text is not human-authored.
- v4.1 taxonomy: 19 main categories and 272 subcategories.
- Train/Validation/Test rows: 354,670 / 114,000 / 114,000.
- Query groups: Train 35,467 / Validation 7,600 / Final Test 7,600; one positive per Lost query.
- Candidates/query: 10 / 15 / 15.
- Image-present/no-image queries: randomized and approximately 75% / 25% inside each split × category stratum.
- Positive types: randomized approximately 50% standard / 30% hard / 20% weak inside each split × category × image-mode stratum; totals are exact per split × image mode up to integer allocation.
- Full CSV Train prevalence remains 10% positive because each query has one positive among 10 candidates. Training scripts now implement actual 25% / 40% / 50% per-epoch sampled pair ratios by within-query negative subsampling; they do not only reweight BCE.
- Location/time: private synthetic coordinates/timestamps are generated and used to calculate Haversine distance and absolute time difference. Positive subtype does not determine these features. Positive events are generated relative to Lost events; hard-negative and easy-negative events use distinct but overlapping synthetic context scenarios. No coordinates/timestamps are written to CSV.
- Image values remain six synthetic proxies, not DINOv2 outputs.
- Physical item IDs shared across splits: 0.
- Category-gate mismatches: 0.
- Label/physical-identity mismatches: 0.
- No-image rows with non-NULL Image scores: 0.
- Other item-name availability violations: 0.
- Duplicate pair IDs: 0; duplicate Found post IDs: 0.
- Query groups with incorrect candidate count or positive count: 0.
- Missing/overlength descriptions: 0; forbidden secret-term scan hits: 0.
- E5 columns pending: all 582,670 rows by design.
- Current rewritten descriptions: 24,097 unique Lost descriptions / 43,495 unique Found descriptions; maximum lengths 58 / 60 characters. Post-rewrite counts are recorded in `data/dataset_audit.json` and `data/description_generation_audit.json`.
- No fitted model weights included because actual E5 features have not yet been generated and the final model has not been trained.
- Validation/Test each contain 7,600 queries, with 100 No-image and 300 Image-present queries per main category.
- The initial experiment grid uses seeds 11, 23 and 37; the selected Validation configuration is repeated with seeds 11, 23, 37, 41 and 53.
- Query-level bootstrap CIs use 2,000 resamples of complete Lost-query groups for Recall@1, Recall@5 and MRR.

## Model/code changes
- Corrected modality gating: no raw ungated branch representation bypasses the independent sigmoid gates on its way to the Fusion Head.
- 25% / 40% / 50% experiments now use per-query negative subsampling to create actual training sample ratios, with all positives retained. Hard/easy negatives are balanced or alternated where possible.
- Pair-type evaluation reports support, mean/median predicted score, and FP/FN counts only. It no longer reports misleading one-class ROC-AUC/PR-AUC for homogeneous pair-type slices.
- E0/E1/E2 feature ablations and mode-specific Validation calibration remain.

## Checks to rerun after E5 generation
- Confirm both E5 columns are finite where required and Item Name similarity is NULL only when unavailable.
- Run all 9 Validation experiments; compare MRR, Recall@5, PR-AUC, and Image-present/No-image results.
- Inspect category support counts and uncertainty intervals.
- Freeze selected architecture/configuration before one-time Final Test.
- Do not claim real DINOv2 or real-user performance from synthetic benchmark results.
