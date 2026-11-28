from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, accuracy_score, log_loss, brier_score_loss,
)
from model import MIRANetV2, prepare_feature_matrix


def expected_calibration_error(y, probs, bins=15):
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        mask = (probs >= edges[i]) & (probs < edges[i + 1] if i < bins - 1 else probs <= edges[i + 1])
        if mask.any():
            ece += float(mask.mean()) * abs(float(y[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def ranking_metrics(frame, scores):
    temp = frame[['lost_item_id', 'label']].copy()
    temp['score'] = scores
    ranks = []
    for _, group in temp.groupby('lost_item_id', sort=False):
        group = group.sort_values('score', ascending=False)
        positions = np.flatnonzero(group['label'].to_numpy(dtype=int) == 1)
        if len(positions):
            ranks.append(int(positions[0]) + 1)
    return {
        'queries': len(ranks),
        'recall_at_1': float(np.mean([r <= 1 for r in ranks])) if ranks else None,
        'recall_at_5': float(np.mean([r <= 5 for r in ranks])) if ranks else None,
        'mrr': float(np.mean([1.0 / r for r in ranks])) if ranks else None,
        'mean_positive_rank': float(np.mean(ranks)) if ranks else None,
    }


def classification_metrics(y, probs, threshold=0.5):
    pred = (probs >= threshold).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else None
    specificity = tn / (tn + fp) if (tn + fp) else None
    f1 = (2 * precision * recall / (precision + recall)) if recall is not None and (precision + recall) else (0.0 if recall is not None else None)
    balanced = (recall + specificity) / 2 if recall is not None and specificity is not None else None
    return {
        'threshold_for_diagnostic_metrics_only': threshold,
        'true_positive': tp, 'true_negative': tn, 'false_positive': fp, 'false_negative': fn,
        'accuracy': float((tp + tn) / len(y)) if len(y) else None,
        'balanced_accuracy': float(balanced) if balanced is not None else None,
        'precision': float(precision),
        'recall': float(recall) if recall is not None else None,
        'specificity': float(specificity) if specificity is not None else None,
        'f1': float(f1) if f1 is not None else None,
        'roc_auc': float(roc_auc_score(y, probs)) if len(np.unique(y)) > 1 else None,
        'pr_auc_average_precision': float(average_precision_score(y, probs)) if y.sum() > 0 else None,
        'log_loss': float(log_loss(y, probs, labels=[0, 1])),
        'brier_score': float(brier_score_loss(y, probs)),
        'ece_15_bins': expected_calibration_error(y, probs, bins=15),
    }


def grouped_report(frame, logits, probs, group_columns):
    temp = frame[group_columns + ['lost_item_id', 'label']].copy()
    temp['logit'] = logits
    temp['probability'] = probs
    rows = []
    for keys, group in temp.groupby(group_columns, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        y = group['label'].to_numpy(dtype=int)
        p = group['probability'].to_numpy(dtype=float)
        result = {col: (int(val) if isinstance(val, (np.integer,)) else val) for col, val in zip(group_columns, keys)}
        result.update({'rows': len(group), 'positive_rows': int(y.sum()), 'negative_rows': int((y == 0).sum())})
        result.update(classification_metrics(y, p))
        # Ranking metrics are meaningful only when full candidate groups are retained.
        # A pair_type slice drops other candidates from each query, so report it as
        # classification/error-analysis support only.
        if group_columns != ['pair_type']:
            result['ranking'] = ranking_metrics(group, group['logit'].to_numpy(dtype=float))
        rows.append(result)
    return rows


def pair_type_error_report(frame, logits, probs, threshold=0.5):
    temp = frame[['pair_type', 'label', 'pair_id', 'lost_item_id']].copy()
    temp['logit'] = logits
    temp['probability'] = probs
    pred = (probs >= threshold).astype(int)
    temp['prediction'] = pred
    report = []
    for pair_type, group in temp.groupby('pair_type', sort=True):
        labels = group['label'].to_numpy(dtype=int)
        probs_g = group['probability'].to_numpy(dtype=float)
        expected_label = int(labels[0]) if len(np.unique(labels)) == 1 else None
        report.append({
            'pair_type': str(pair_type),
            'rows': int(len(group)),
            'label_class': expected_label,
            'queries': int(group['lost_item_id'].nunique()),
            'mean_probability': float(np.mean(probs_g)),
            'median_probability': float(np.median(probs_g)),
            'false_positive_count': int(((group['prediction'] == 1) & (group['label'] == 0)).sum()),
            'false_negative_count': int(((group['prediction'] == 0) & (group['label'] == 1)).sum()),
            'diagnostic_threshold': float(threshold),
        })
    return report


def query_level_bootstrap_ranking(frame, logits, n_resamples=2000, seed=20261128):
    """Percentile CIs from resampling complete Lost-query groups, never individual pairs."""
    if n_resamples <= 0:
        return {"resamples": 0, "method": "disabled"}
    base = frame.reset_index(drop=True)
    labels = base['label'].to_numpy(dtype=int)
    scores = np.asarray(logits, dtype=float)
    query_rr, query_hit1, query_hit5 = [], [], []
    for _query_id, group in base.groupby('lost_item_id', sort=False):
        idx = group.index.to_numpy(dtype=int)
        order = np.argsort(-scores[idx], kind='stable')
        positive_positions = np.flatnonzero(labels[idx][order] == 1)
        if len(positive_positions) != 1:
            raise ValueError('Bootstrap requires exactly one positive per Lost query group.')
        rank = int(positive_positions[0]) + 1
        query_rr.append(1.0 / rank)
        query_hit1.append(float(rank <= 1))
        query_hit5.append(float(rank <= 5))
    if not query_rr:
        return {"resamples": 0, "method": "no query groups"}
    metrics = {
        'recall_at_1': np.asarray(query_hit1, dtype=np.float64),
        'recall_at_5': np.asarray(query_hit5, dtype=np.float64),
        'mrr': np.asarray(query_rr, dtype=np.float64),
    }
    rng = np.random.default_rng(seed)
    n_groups = len(query_rr)
    intervals = {}
    for name, values in metrics.items():
        bootstrap_means = np.empty(n_resamples, dtype=np.float64)
        for b in range(n_resamples):
            sampled = rng.integers(0, n_groups, size=n_groups)
            bootstrap_means[b] = values[sampled].mean()
        low, high = np.percentile(bootstrap_means, [2.5, 97.5])
        intervals[name] = {"lower_95": float(low), "upper_95": float(high), "bootstrap_mean": float(bootstrap_means.mean())}
    return {
        "resamples": int(n_resamples),
        "unit": "Lost query group; all candidate pairs in a sampled query stay together",
        "seed": int(seed),
        "interval_method": "percentile 95% confidence interval",
        "ranking_metric_intervals": intervals,
    }


def main():
    ap = argparse.ArgumentParser(description='Evaluate a frozen MIRA-Net v2 checkpoint. Test is one-time and locked.')
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--split-manifest', required=True)
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--split', choices=['validation', 'test'], default='validation')
    ap.add_argument('--output', required=True)
    ap.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    ap.add_argument('--diagnostic-threshold', type=float, default=0.5,
                    help='Diagnostic classification cutoff only; do not treat as a deployment threshold.')
    ap.add_argument('--bootstrap-resamples', type=int, default=2000,
                    help='Query-level bootstrap resamples for ranking metric CIs; use 0 to skip during the experiment grid.')
    ap.add_argument('--bootstrap-seed', type=int, default=20261128)
    args = ap.parse_args()

    mdir = Path(args.model_dir)
    out = Path(args.output)
    lock = Path(args.dataset).resolve().parent / 'FINAL_TEST_EVALUATION_LOCK.json'
    if args.split == 'test' and lock.exists():
        raise SystemExit('Final Test lock already exists. Test evaluation is locked; do not rerun or tune against it.')

    df = pd.read_csv(args.dataset)
    manifest = pd.read_csv(args.split_manifest)
    ids = set(manifest.loc[manifest['split'] == args.split, 'lost_item_id'].astype(str))
    df = df[df['lost_item_id'].astype(str).isin(ids)].copy().reset_index(drop=True)
    if df.empty:
        raise ValueError(f'No rows for split {args.split}')
    if df['text_similarity_e5_cosine'].isna().any():
        raise ValueError('E5 scores missing; prepare features first.')
    name_mask = df['item_name_comparison_available'].fillna(0).astype(int).eq(1)
    if df.loc[name_mask, 'item_name_similarity_e5_cosine'].isna().any():
        raise ValueError('Item-name E5 score is missing where comparison is marked available.')

    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable.')
    checkpoint = torch.load(mdir / 'model_state.pt', map_location=device, weights_only=False)
    cfg = checkpoint['config']
    model = MIRANetV2().to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    x = prepare_feature_matrix(df, cfg['experiment'], cfg['include_view_availability'])
    with torch.no_grad():
        logits = model(torch.tensor(x, dtype=torch.float32, device=device)).cpu().numpy()

    calibration = json.loads((mdir / 'calibration.json').read_text(encoding='utf-8'))
    image_mask = df['image_modality_available'].to_numpy(dtype=int)
    probs = np.zeros_like(logits, dtype=float)
    calibrators = calibration.get('by_image_mode')
    if calibrators:
        for mask_value, mode_name in ((1, 'image_present'), (0, 'no_image')):
            selected = image_mask == mask_value
            if not selected.any():
                continue
            mode_cal = calibrators.get(mode_name, calibration.get('global_fallback', {'coefficient':1.0,'intercept':0.0}))
            z = mode_cal['coefficient'] * logits[selected] + mode_cal['intercept']
            probs[selected] = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
    else:
        # Backward-compatible support for early single-calibrator development artifacts.
        z = calibration['coefficient'] * logits + calibration['intercept']
        probs = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
    y = df['label'].to_numpy(dtype=int)

    report = {
        'split': args.split,
        'rows': len(df),
        'queries': int(df['lost_item_id'].nunique()),
        'positive_rows': int(y.sum()),
        'negative_rows': int((y == 0).sum()),
        'positive_prevalence': float(y.mean()),
        'model_selection_priority': ['mrr', 'recall_at_5', 'pr_auc_average_precision'],
        'ranking_score_source': 'raw model logits (before mode-specific calibration)',
        'calibration': calibration,
        'classification': classification_metrics(y, probs, args.diagnostic_threshold),
        'ranking': ranking_metrics(df, logits),
        'query_level_bootstrap': query_level_bootstrap_ranking(df, logits, args.bootstrap_resamples, args.bootstrap_seed),
        'by_category_and_image_mode': grouped_report(df, logits, probs, ['lost_category_id', 'image_modality_available']),
        'by_pair_type_error_support': pair_type_error_report(df, logits, probs, args.diagnostic_threshold),
        'by_image_mode': grouped_report(df, logits, probs, ['image_modality_available']),
    }

    diagnostic_pred = probs >= args.diagnostic_threshold
    errors = df[['pair_id', 'lost_item_id', 'found_item_id', 'pair_type', 'label']].copy()
    errors['probability'] = probs
    fp = errors[(diagnostic_pred) & (y == 0)].sort_values('probability', ascending=False).head(100)
    fn = errors[(~diagnostic_pred) & (y == 1)].sort_values('probability', ascending=True).head(100)
    report['error_analysis'] = {
        'false_positive_count': int(((diagnostic_pred) & (y == 0)).sum()),
        'false_negative_count': int(((~diagnostic_pred) & (y == 1)).sum()),
        'top_false_positives': fp.to_dict(orient='records'),
        'top_false_negatives': fn.to_dict(orient='records'),
    }
    report['uncertainty_note'] = (
        'Bootstrap intervals quantify uncertainty in candidate-ranking metrics by resampling complete Lost query groups. '
        'MIRA-Net scores are retrieval evidence only, not ownership decisions. Secret Detail Verification and Finder approval '
        'remain separate mandatory application checks; this model does not introduce a staff manual-review approval queue.'
    )
    report['synthetic_data_note'] = (
        'This benchmark uses synthetic text and synthetic image scores. Results do not establish real-user '
        'or live DINOv2 performance.'
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.split == 'test':
        lock.write_text(json.dumps({
            'evaluated': True,
            'report_path': str(out),
            'rows': len(df),
            'checkpoint': str(mdir / 'model_state.pt'),
            'warning': 'Global one-time Final Test lock for this dataset file.',
        }, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'error_analysis'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
