from __future__ import annotations
import argparse, csv
from pathlib import Path
import numpy as np

MODEL_NAME = 'intfloat/multilingual-e5-base'
PREFIX = 'query: '
BATCH_SIZE = 64


def main():
    ap=argparse.ArgumentParser(description='Create the two E5 cosine features for MIRA-Net v2.')
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--device', default='auto', choices=['auto','cpu','cuda'])
    ap.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    args=ap.parse_args()
    import pandas as pd
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit("sentence-transformers is missing. Install package requirements first: pip install -r requirements.txt") from exc
    df=pd.read_csv(args.input,keep_default_na=True)
    required=['lost_item_name','found_item_name','lost_short_description','found_short_description','item_name_comparison_available']
    missing=[c for c in required if c not in df.columns]
    if missing: raise ValueError(f'Missing required columns: {missing}')
    if df[['lost_short_description','found_short_description']].isna().any().any():
        raise ValueError('Short descriptions are required by this dataset specification; NULL text found.')
    device=args.device
    if device=='auto':
        import torch
        device='cuda' if torch.cuda.is_available() else 'cpu'
    model=SentenceTransformer(MODEL_NAME,device=device)
    model.max_seq_length=128  # Align with the frozen v1 text-embedding setup.
    # Encode each unique text once, then calculate pairwise cosine similarities
    # by index in chunks. This avoids materializing two 582k x 768 embedding arrays.
    text_values = set('query: ' + str(v) for v in df['lost_short_description'])
    text_values.update('query: ' + str(v) for v in df['found_short_description'])
    name_mask = df['item_name_comparison_available'].fillna(0).astype(int).to_numpy() == 1
    if name_mask.any():
        text_values.update('query: ' + str(v) for v in df.loc[name_mask, 'lost_item_name'])
        text_values.update('query: ' + str(v) for v in df.loc[name_mask, 'found_item_name'])
    unique_texts = sorted(text_values)
    unique_embeddings = model.encode(
        unique_texts, batch_size=args.batch_size, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True
    ).astype(np.float32, copy=False)
    text_to_index = {value: i for i, value in enumerate(unique_texts)}

    lost_desc_idx = df['lost_short_description'].map(lambda v: text_to_index['query: ' + str(v)]).to_numpy(dtype=np.int64)
    found_desc_idx = df['found_short_description'].map(lambda v: text_to_index['query: ' + str(v)]).to_numpy(dtype=np.int64)
    text_scores = np.empty(len(df), dtype=np.float32)
    chunk_size = 100000
    for start in range(0, len(df), chunk_size):
        end = min(start + chunk_size, len(df))
        text_scores[start:end] = np.einsum(
            'ij,ij->i', unique_embeddings[lost_desc_idx[start:end]],
            unique_embeddings[found_desc_idx[start:end]], optimize=True
        )
    df['text_similarity_e5_cosine'] = text_scores.astype(float)

    name_scores = np.full(len(df), np.nan, dtype=np.float32)
    if name_mask.any():
        name_rows = np.flatnonzero(name_mask)
        lost_name_idx = df.loc[name_mask, 'lost_item_name'].map(lambda v: text_to_index['query: ' + str(v)]).to_numpy(dtype=np.int64)
        found_name_idx = df.loc[name_mask, 'found_item_name'].map(lambda v: text_to_index['query: ' + str(v)]).to_numpy(dtype=np.int64)
        for start in range(0, len(name_rows), chunk_size):
            end = min(start + chunk_size, len(name_rows))
            name_scores[name_rows[start:end]] = np.einsum(
                'ij,ij->i', unique_embeddings[lost_name_idx[start:end]],
                unique_embeddings[found_name_idx[start:end]], optimize=True
            )
    df['item_name_similarity_e5_cosine'] = name_scores
    # Keep the approved 29-column order.
    expected=[
        'pair_id','lost_item_id','found_item_id','lost_physical_item_id','found_physical_item_id',
        'lost_category_id','found_category_id','lost_subcategory_id','found_subcategory_id',
        'lost_item_name','found_item_name','lost_short_description','found_short_description',
        'item_name_comparison_available','location_distance_km','location_available','time_difference_hours',
        'time_available','image_modality_available','image_global_similarity','image_local_similarity',
        'image_local_match_coverage','image_visible_conflict_score','image_quality_score','image_view_availability',
        'pair_type','label','item_name_similarity_e5_cosine','text_similarity_e5_cosine'
    ]
    if set(expected)!=set(df.columns):
        raise ValueError(f'Unexpected schema. Missing={set(expected)-set(df.columns)}, extra={set(df.columns)-set(expected)}')
    df=df[expected]
    df.to_csv(args.output,index=False,encoding='utf-8-sig')
    print(f'Saved {len(df):,} rows with 29 columns to {args.output}')
    print(f'Device: {device}; E5 model: {MODEL_NAME}; prefix: {PREFIX!r}')

if __name__=='__main__': main()
