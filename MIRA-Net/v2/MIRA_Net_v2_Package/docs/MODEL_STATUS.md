# Model Build Status — Revised

MIRA-Net v2 source architecture, revised 582,670-row synthetic Dataset and executable E5/training/evaluation pipeline are included. A fitted checkpoint is intentionally not included: the two E5-derived features remain blank until generated from raw text with `intfloat/multilingual-e5-base`.

Recent corrections:
1. Positive type allocation is randomized and stratified by split, category and image mode, replacing query-ID modulo cycles.
2. Both Short Description columns have been fully rewritten in concise, varied, everyday Lost/Found wording inspired by the earlier v1 CSV and approved examples. Bengali, English and natural code-switched forms are used. Descriptions are consistent per post ID, independent of labels, and do not reveal Secret Details or private Other Item Names. Text remains synthetic, not human-authored.
3. Location/time values are calculated from private synthetic coordinates and timestamps; they are not real map/user data. Positive subtype does not control context features.
4. Fusion receives only gated modality representations, removing the raw ungated branch bypass.
5. 25%, 40% and 50% Training experiments use actual per-epoch negative subsampling within query groups rather than only BCE class weights.
6. Pair-type error reporting no longer produces misleading one-class AUC metrics.

After E5 feature generation:
- Run the nine E0/E1/E2 × 25%/40%/50% Validation settings across the three initial seeds 11, 23 and 37 (27 runs total).
- Select using Validation MRR, then Recall@5, then PR-AUC.
- Inspect category-wise, mode-wise, pair-type error, calibration and FP/FN reports.
- Repeat the selected Validation configuration with five fixed seeds: 11, 23, 37, 41 and 53.
- Freeze the selected configuration.
- Evaluate Final Test once only.

This package is still a synthetic research benchmark. It does not establish real-user text, real map/time, or live DINOv2 performance. Real DINOv2 validation and suitable real-world external validation remain necessary before deployment claims.

MIRA-Net v1 Candidate E5 remains frozen and unchanged.
