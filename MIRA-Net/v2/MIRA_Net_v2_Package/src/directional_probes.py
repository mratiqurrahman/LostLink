from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from model import MIRANetV2, prepare_feature_matrix

PROBES = {
    'image_global_similarity': ('increase', 'expected supporting evidence; exploratory, not a hard constraint'),
    'image_local_similarity': ('increase', 'expected supporting evidence when views are comparable; exploratory'),
    'image_local_match_coverage': ('increase', 'expected supporting evidence; exploratory'),
    'image_visible_conflict_score': ('decrease', 'higher conflict should generally reduce candidate relevance; exploratory'),
    'text_similarity_e5_cosine': ('increase', 'positive supporting relationship to be measured, not hard-constrained'),
    'item_name_similarity_e5_cosine': ('increase', 'only where both private Other item names are available; exploratory'),
    'location_distance_km': ('decrease', 'smaller distance may support relevance but is contextual evidence'),
    'time_difference_hours': ('decrease', 'smaller time difference may support relevance but is contextual evidence'),
    'image_quality_score': ('observe_only', 'reliability indicator; no direct identity direction is imposed'),
    'image_view_availability': ('observe_only', 'comparability indicator; no direct identity direction is imposed'),
}


def predict(model, x, device):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x, dtype=torch.float32, device=device)).cpu().numpy()


def active_probe_features(experiment: str, include_view_availability: bool) -> set[str]:
    """Return image features that survive the selected ablation configuration."""
    exp = experiment.upper()
    active = {'image_global_similarity'}
    if exp in {'E1', 'E2'}:
        active.add('image_local_similarity')
    if exp == 'E2':
        active.update({
            'image_local_match_coverage',
            'image_visible_conflict_score',
            'image_quality_score',
        })
        if include_view_availability:
            active.add('image_view_availability')
    if exp not in {'E0', 'E1', 'E2'}:
        raise ValueError(f'Unknown experiment: {experiment}')
    return active


def increase_feature(values: np.ndarray, feature: str, step: float) -> np.ndarray:
    """Increase the input feature; direction then refers to the expected logit change."""
    if feature in {'location_distance_km', 'time_difference_hours'}:
        return values + step * np.maximum(1.0, np.abs(values))
    return np.clip(values + step, -1.0, 1.0)


def main():
    ap=argparse.ArgumentParser(description='One-feature-at-a-time Validation directional probes; no parameter updates.')
    ap.add_argument('--dataset', required=True); ap.add_argument('--split-manifest', required=True)
    ap.add_argument('--model-dir', required=True); ap.add_argument('--output', required=True)
    ap.add_argument('--device', default='auto', choices=['auto','cpu','cuda'])
    ap.add_argument('--step', type=float, default=0.05)
    args=ap.parse_args()
    if args.step <= 0:
        raise ValueError('--step must be greater than zero.')
    df=pd.read_csv(args.dataset)
    manifest=pd.read_csv(args.split_manifest)
    val_ids=set(manifest.loc[manifest['split']=='validation','lost_item_id'].astype(str))
    df=df[df['lost_item_id'].astype(str).isin(val_ids)].copy().reset_index(drop=True)
    if df.empty: raise ValueError('Validation split is empty.')
    if df['text_similarity_e5_cosine'].isna().any(): raise ValueError('Generate E5 features before running probes.')
    if (df.loc[df['item_name_comparison_available'].eq(1),'item_name_similarity_e5_cosine'].isna()).any():
        raise ValueError('Item Name E5 values are missing where comparison is available.')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable.')
    ckpt=torch.load(Path(args.model_dir)/'model_state.pt',map_location=device,weights_only=False)
    cfg=ckpt['config']; model=MIRANetV2().to(device); model.load_state_dict(ckpt['state_dict'])
    base_x=prepare_feature_matrix(df,cfg['experiment'],cfg['include_view_availability'])
    base=predict(model,base_x,device)
    results=[]
    active_image_features = active_probe_features(cfg['experiment'], cfg['include_view_availability'])
    for col,(direction,note) in PROBES.items():
        if col.startswith('image_') and col not in active_image_features:
            results.append({
                'feature': col, 'direction': direction, 'input_change': 'increase',
                'rows_probed': 0, 'status': 'excluded_by_selected_ablation',
                'fraction_in_expected_direction': None, 'note': note,
            })
            continue
        mask=np.ones(len(df),dtype=bool)
        if col=='item_name_similarity_e5_cosine': mask=df['item_name_comparison_available'].fillna(0).astype(int).to_numpy()==1
        if col=='location_distance_km': mask=df['location_available'].fillna(0).astype(int).to_numpy()==1
        if col=='time_difference_hours': mask=df['time_available'].fillna(0).astype(int).to_numpy()==1
        if col.startswith('image_'): mask &= df['image_modality_available'].fillna(0).astype(int).to_numpy()==1
        if not mask.any():
            results.append({'feature':col,'direction':direction,'input_change':'increase',
                            'rows_probed':0,'status':'no_available_rows',
                            'fraction_in_expected_direction':None,'note':note})
            continue
        altered=df.copy()
        values=altered.loc[mask,col].astype(float).to_numpy()
        # Always increase the input feature. For negatively associated features
        # (conflict, distance, time), the expected logit direction is therefore down.
        altered.loc[mask,col]=increase_feature(values, col, args.step)
        changed_x=prepare_feature_matrix(altered,cfg['experiment'],cfg['include_view_availability'])
        changed=predict(model,changed_x,device)
        delta=changed[mask]-base[mask]
        if direction=='increase': consistent=float(np.mean(delta>=0))
        elif direction=='decrease': consistent=float(np.mean(delta<=0))
        else: consistent=None
        results.append({'feature':col,'direction':direction,'input_change':'increase',
                        'rows_probed':int(mask.sum()), 'status':'probed',
                        'mean_logit_delta':float(np.mean(delta)),'median_logit_delta':float(np.median(delta)),
                        'fraction_in_expected_direction':consistent,'note':note})
    report={'split':'validation','model_experiment':cfg['experiment'],'rows':len(df),'queries':int(df['lost_item_id'].nunique()),
            'step':args.step,'parameters_updated':False,'test_split_accessed':False,'probes':results,
            'interpretation':'Each selected feature is increased one at a time; negatively associated features should reduce the logit. Features excluded by the selected E0/E1/E2 ablation are marked and skipped. Directional probes are diagnostics, not hard monotonic constraints. Do not alter model parameters or use Final Test to tune based on these results.'}
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
