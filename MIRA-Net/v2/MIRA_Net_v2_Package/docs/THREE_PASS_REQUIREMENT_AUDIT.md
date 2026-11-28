# MIRA-Net v2 — Three-Pass Requirement Audit

Audit date: 28 November 2026  
Scope: latest user-approved MIRA-Net v2 requirements and the expanded dataset/model source package. MIRA-Net v1 Candidate E5 was not modified.

## Pass 1 — Requirement-to-design alignment

| Requirement | Result | Evidence |
|---|---|---|
| v1 remains frozen; v2 is independent | PASS | Separate v2 dataset, schema, source and evaluation package; no v1 artifact touched |
| 29 CSV columns and 14 model inputs | PASS | 27 base + 2 E5-derived columns; exact 14-feature schema |
| Category Gate before MIRA-Net; category IDs not model inputs | PASS | v4.1 taxonomy map and `model.py` feature builder |
| E5 only creates text embeddings/similarity; no Positive/Negative or ownership decision | PASS | Model spec and E5 preparation pipeline |
| Multimodal evidence uses E5, image, location, time and availability masks | PASS | Separate encoders and independent sigmoid gates in `model.py` |
| No fixed 70% image threshold or fixed 30% image weight | PASS | No such threshold or fixed modality weight in model or training source |
| Missing image means mask 0 and six image scores NULL; no redistribution | PASS | Dataset and feature-builder mask logic |
| No Secret Detail or Finder follow-up data in CSV/features | PASS | Exact schema and description/data audit |
| Candidate ranking is separate from ownership verification | PASS | Secret Detail Verification and Finder approval remain mandatory outside MIRA-Net |
| Direct Claim is not mixed into ordinary pair dataset | PASS | Documented as separate workflow |
| No new staff manual-review queue or T_low/T_high ownership system | PASS | No such workflow or threshold logic added |
| Validation/Test target 7,600 queries each; 100 No-image + 300 Image-present per category | PASS | Expanded split manifest and category-mode audit |
| Initial 3 seeds; selected config 5 fixed seeds | PASS | `run_experiments.py` defaults 11/23/37; docs specify 11/23/37/41/53 for selected config |
| 2,000 query-level bootstrap and one-feature directional probes | PASS | `evaluate.py`, `directional_probes.py` |

## Pass 2 — Independent dataset integrity

- Dataset shape: **582,670 rows × 29 columns**.
- Query counts: Train 35,467; Validation 7,600; Final Test 7,600.
- Pair rows: Train 354,670; Validation 114,000; Final Test 114,000.
- Labels: 50,667 positives and 532,003 negatives; exactly one positive per Lost query.
- Validation and Test each contain 400 queries in every one of 19 categories: exactly 100 No-image and 300 Image-present.
- Candidate counts: 10 per Train query; 15 per Validation/Test query.
- Unique pair IDs and Found post IDs; physical item identities disjoint across splits.
- Label/physical identity agreement and pair-type/label agreement.
- Category Gate checks pass; canonical taxonomy has 19 main categories and 272 subcategories.
- No-image mask and NULL rules pass for all six image scores; location/time NULLs agree with availability masks.
- All descriptions are <=60 characters and consistent per post ID; zero private Other Item Name leaks.
- Both E5-derived columns are blank by design pending actual `intfloat/multilingual-e5-base` processing.
- No image path, image URL, raw image vector, source-origin, Secret Detail, or Finder follow-up columns.
- `dataset_audit.json` and `description_generation_audit.json` both report `checks_passed: true`.

## Pass 3 — Model/code/package checks

- All 8 Python source files compile successfully.
- The 14-input model forward pass returns finite outputs; direct model checks confirm that changing image values while the image mask is 0 does not change the output. Missing location/time values are similarly masked by the feature builder.
- E0, E1 and E2 ablation masks were checked, including the separate View Availability flag.
- Training sampler tests retained exactly one positive in every sampled query. The 25%, 40% and 50% ratios were each reproduced across three epochs on 100 complete real Training query groups. On all 35,467 Training query groups, the 40% design alternates 1-negative and 2-negative groups; because the group count is odd, the two group counts differ by one and the effective ratio is 39.99977% (40.00% rounded), not mathematically exact 40%.
- A disposable smoke run used 10 Train queries (100 pairs) and 10 Validation queries (150 pairs), with temporary placeholder E5 values only in the disposable copy. Two training epochs completed; Validation evaluation completed with 2,000 complete-query bootstrap resamples; the corrected Directional Probe script executed. No smoke-test values or weights were added to the release dataset/package.
- Directional-probe helper tests confirm the input feature is increased, negatively associated features expect a non-increasing logit, and features excluded by E0/E1/E2 are skipped instead of being treated as zero-change evidence.
- The 26 entries listed in `SHA256SUMS.txt` verify. The standalone CSV SHA-256 matches the dataset inside the ZIP.
- No fitted checkpoint, Validation performance claim, Final Test result, or Final Test lock is included.

## Double-check corrections

The second review found that the first Directional Probe implementation decreased Location, Time and Visible Conflict values while testing for a decreasing model logit. That was a sign-direction error. The corrected implementation always increases the tested input and checks the expected logit direction. It also skips image features excluded by the selected ablation. The split-size line in `docs/BUILD_AND_AUDIT.md` and pre-rewrite description statistics in `docs/REVISION_NOTES.md` / `data/dataset_audit.json` were stale; they have been updated against the actual expanded CSV. No row, label or model architecture was changed. The training-ratio wording was also clarified: with 35,467 odd query groups, the alternating 40% sampler yields 39.99977% per epoch (40.00% rounded). The dataset CSV, labels and model architecture remain unchanged.

## Not claimed as completed

- Final E5 feature values have not been generated.
- No fitted v2 weights or model-performance metrics are included.
- The six image values are synthetic proxies, not DINOv2 inference results.
- Location/time values are synthetic, not real user/map observations.
- The two-epoch smoke test used temporary placeholder E5 values and is only a code-path test, not a research result.
- Final Test remains untouched until E5 features are generated, Validation experiments and five-seed stability checks are complete, and the model is frozen.
