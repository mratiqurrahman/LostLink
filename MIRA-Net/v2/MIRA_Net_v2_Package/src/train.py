from __future__ import annotations
import argparse, json, random
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss, brier_score_loss
from sklearn.linear_model import LogisticRegression
from model import MIRANetV2, prepare_feature_matrix, FEATURE_COLUMNS


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def load_split(dataset_path, manifest_path, split):
    df=pd.read_csv(dataset_path)
    manifest=pd.read_csv(manifest_path)
    ids=set(manifest.loc[manifest['split']==split,'lost_item_id'].astype(str))
    part=df[df['lost_item_id'].astype(str).isin(ids)].copy()
    if part.empty: raise ValueError(f'No rows found for split={split}')
    part['label']=part['label'].astype(int)
    if part['text_similarity_e5_cosine'].isna().any():
        raise ValueError('E5 text scores are missing. Run prepare_e5_features.py before training.')
    if ((part['item_name_comparison_available'].fillna(0).astype(int)==1) & part['item_name_similarity_e5_cosine'].isna()).any():
        raise ValueError('Item-name comparison is marked available but its E5 score is missing.')
    return part.reset_index(drop=True)


def grouped_indices(df):
    return [g.index.to_numpy() for _,g in df.groupby('lost_item_id',sort=False)]


def sample_group_for_ratio(df, group_indices, target_ratio, epoch, group_number):
    """Keep every query's positive and sample negatives to achieve a real row ratio.

    25%: 1 positive + 3 negatives.
    40%: alternate 1 and 2 negatives across query groups (mean 1.5).
    50%: 1 positive + 1 negative.
    Hard/easy negatives are alternated or balanced when possible. All choices
    are training-only and resampled each epoch; validation/test remain intact.
    """
    group = np.asarray(group_indices, dtype=int)
    labels = df.loc[group, 'label'].to_numpy(dtype=int)
    positive = group[labels == 1]
    negative = group[labels == 0]
    if len(positive) != 1 or len(negative) == 0:
        raise ValueError('Each training query must have exactly one positive and at least one negative.')
    if abs(target_ratio - 0.25) < 1e-8:
        n_neg = 3
    elif abs(target_ratio - 0.40) < 1e-8:
        n_neg = 1 if (group_number + epoch) % 2 == 0 else 2
    elif abs(target_ratio - 0.50) < 1e-8:
        n_neg = 1
    else:
        raise ValueError('target-positive-ratio must be 0.25, 0.4, or 0.5')

    negative_types = df.loc[negative, 'pair_type'].astype(str).to_numpy()
    hard = negative[negative_types == 'hard_negative'].tolist()
    easy = negative[negative_types == 'easy_negative'].tolist()
    selected = []

    def take(pool, count):
        if count > 0 and pool:
            k = min(count, len(pool))
            selected.extend(random.sample(pool, k))

    if n_neg == 1:
        preferred = hard if (group_number + epoch) % 2 == 0 else easy
        fallback = easy if preferred is hard else hard
        take(preferred, 1)
        if len(selected) < 1:
            take(fallback, 1)
    elif n_neg == 2:
        take(hard, 1); take(easy, 1)
        if len(selected) < 2:
            remaining = [i for i in negative.tolist() if i not in selected]
            take(remaining, 2 - len(selected))
    else:  # 3 negatives: alternate 2 hard + 1 easy and 1 hard + 2 easy.
        if (group_number + epoch) % 2 == 0:
            take(hard, 2); take(easy, 1)
        else:
            take(hard, 1); take(easy, 2)
        if len(selected) < 3:
            remaining = [i for i in negative.tolist() if i not in selected]
            take(remaining, 3 - len(selected))
    if len(selected) != n_neg:
        raise ValueError(f'Could not sample {n_neg} negatives from query group.')
    chosen = [int(positive[0])] + [int(i) for i in selected]
    random.shuffle(chosen)
    return np.asarray(chosen, dtype=int)

def eval_metrics(model, x, df, device):
    model.eval()
    with torch.no_grad():
        logits=model(torch.tensor(x,dtype=torch.float32,device=device)).cpu().numpy()
    y=df['label'].to_numpy(dtype=int)
    ap=float(average_precision_score(y,logits))
    auc=float(roc_auc_score(y,logits)) if len(np.unique(y))>1 else None
    group_ranks=[]
    for _,g in df.assign(_logit=logits).groupby('lost_item_id',sort=False):
        g=g.sort_values('_logit',ascending=False)
        pos_rank=np.where(g['label'].to_numpy()==1)[0]
        if len(pos_rank): group_ranks.append(int(pos_rank[0])+1)
    r5=float(np.mean([r<=5 for r in group_ranks])) if group_ranks else 0.0
    mrr=float(np.mean([1.0/r for r in group_ranks])) if group_ranks else 0.0
    return {'pr_auc_average_precision':ap,'roc_auc':auc,'recall_at_5':r5,'mrr':mrr,'rows':len(df),'positive_rows':int(y.sum()),'queries':len(group_ranks)},logits


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset',required=True); ap.add_argument('--split-manifest',required=True)
    ap.add_argument('--output-dir',required=True); ap.add_argument('--experiment',choices=['E0','E1','E2'],default='E2')
    ap.add_argument('--target-positive-ratio',type=float,choices=[0.25,0.4,0.5],default=0.4, help='Actual per-epoch training sample ratio via within-query negative subsampling; validation/test are unchanged.')
    ap.add_argument('--include-view-availability',action='store_true')
    ap.add_argument('--seed',type=int,default=23); ap.add_argument('--epochs',type=int,default=40)
    ap.add_argument('--patience',type=int,default=7); ap.add_argument('--groups-per-batch',type=int,default=32)
    ap.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
    args=ap.parse_args()
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    set_seed(args.seed)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    train_df=load_split(args.dataset,args.split_manifest,'train')
    val_df=load_split(args.dataset,args.split_manifest,'validation')
    x_train=prepare_feature_matrix(train_df,args.experiment,args.include_view_availability)
    x_val=prepare_feature_matrix(val_df,args.experiment,args.include_view_availability)
    y_train=train_df['label'].to_numpy(dtype=np.float32)
    p=float(y_train.mean())
    if p<=0 or p>=1: raise ValueError('Training split must contain both classes')
    # Keep the complete candidate-pair CSV, but sample negatives per Lost query
    # during each epoch to achieve the selected effective Training row ratio.
    target=float(args.target_positive_ratio)
    groups=grouped_indices(train_df)
    for g in groups:
        if int(train_df.loc[g,'label'].sum())!=1: raise ValueError('Each lost_item_id query group must contain exactly one positive pair.')
    model=MIRANetV2().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.0005)
    best_key=(-1.0,-1.0,-1.0); best_epoch=0; stale=0; history=[]
    for epoch in range(1,args.epochs+1):
        model.train(); random.shuffle(groups); epoch_losses=[]
        selected_groups = [sample_group_for_ratio(train_df, g, target, epoch, i) for i, g in enumerate(groups)]
        epoch_indices = np.concatenate(selected_groups)
        epoch_labels = y_train[epoch_indices]
        epoch_positive_ratio = float(epoch_labels.mean())
        for start in range(0,len(selected_groups),args.groups_per_batch):
            batch_groups=selected_groups[start:start+args.groups_per_batch]
            batch_idx=np.concatenate(batch_groups)
            xb=torch.tensor(x_train[batch_idx],dtype=torch.float32,device=device)
            yb=torch.tensor(y_train[batch_idx],dtype=torch.float32,device=device)
            logits=model(xb)
            bce=F.binary_cross_entropy_with_logits(logits,yb)
            rank_terms=[]; cursor=0
            for g in batch_groups:
                n=len(g); gl=logits[cursor:cursor+n]; gy=yb[cursor:cursor+n]; cursor+=n
                pos=gl[gy>0.5]; neg=gl[gy<0.5]
                rank_terms.append(F.softplus(-(pos[:,None]-neg[None,:])).mean())
            rank_loss=torch.stack(rank_terms).mean() if rank_terms else torch.tensor(0.,device=device)
            loss=bce+0.25*rank_loss
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.0)
            optimizer.step(); epoch_losses.append(float(loss.detach().cpu()))
        val_metrics,val_logits=eval_metrics(model,x_val,val_df,device)
        history.append({'epoch':epoch,'train_loss':float(np.mean(epoch_losses)),'effective_train_rows':int(len(epoch_indices)),'effective_train_positive_rows':int(epoch_labels.sum()),'effective_train_positive_ratio':epoch_positive_ratio,**val_metrics})
        current=val_metrics['pr_auc_average_precision']
        # This is a retrieval/ranking model: select by Validation MRR first,
        # then Recall@5, then PR-AUC. Final Test is never accessed here.
        current_key=(val_metrics['mrr'],val_metrics['recall_at_5'],current)
        print(f"epoch={epoch:02d} loss={np.mean(epoch_losses):.4f} val_MRR={val_metrics['mrr']:.4f} Recall@5={val_metrics['recall_at_5']:.4f} PR_AUC={current:.4f}")
        if current_key>best_key:
            best_key=current_key; best_epoch=epoch; stale=0
            torch.save({'state_dict':model.state_dict(),'config':{
                'experiment':args.experiment,'target_positive_ratio':target,'seed':args.seed,
                'feature_columns':FEATURE_COLUMNS,'include_view_availability':args.include_view_availability,
                'architecture':'MIRANetV2 independent-sigmoid gated multimodal ranker','selection_metric_priority':['mrr','recall_at_5','pr_auc_average_precision'],'loss':'unweighted BCE on within-query sampled training pairs + 0.25 pairwise softplus ranking loss','training_sampling':'per-query negative subsampling to achieve the selected actual per-epoch row ratio; hard/easy negatives balanced or alternated'
            }},out/'model_state.pt')
        else:
            stale+=1
            if stale>=args.patience: break
    # Reload best validation checkpoint. Fit separate Platt calibrators for
    # image-present and no-image modes using Validation only.
    checkpoint=torch.load(out/'model_state.pt',map_location=device,weights_only=False)
    model.load_state_dict(checkpoint['state_dict'])
    val_metrics,val_logits=eval_metrics(model,x_val,val_df,device)
    val_y=val_df['label'].to_numpy(dtype=int)

    def fit_platt(scores, labels):
        if len(np.unique(labels)) < 2:
            return {'coefficient':1.0,'intercept':0.0,'fallback':'identity; validation slice had one class'}
        calibrator=LogisticRegression(C=1e6,solver='lbfgs',max_iter=1000)
        calibrator.fit(np.asarray(scores).reshape(-1,1),np.asarray(labels,dtype=int))
        return {'coefficient':float(calibrator.coef_[0,0]),'intercept':float(calibrator.intercept_[0])}

    global_cal=fit_platt(val_logits,val_y)
    image_mask=val_df['image_modality_available'].to_numpy(dtype=int)
    by_mode={}
    for mask_value,mode_name in ((1,'image_present'),(0,'no_image')):
        selected=image_mask==mask_value
        mode_cal=fit_platt(val_logits[selected],val_y[selected]) if selected.any() else dict(global_cal)
        mode_cal.update({
            'rows':int(selected.sum()),
            'positive_rows':int(val_y[selected].sum()),
            'validation_prevalence':float(val_y[selected].mean()) if selected.any() else None,
        })
        if not selected.any():
            mode_cal['fallback']='global; no validation rows in this mode'
        elif len(np.unique(val_y[selected])) < 2:
            mode_cal['fallback']='global; mode slice had one class'
            mode_cal['coefficient']=global_cal['coefficient']
            mode_cal['intercept']=global_cal['intercept']
        by_mode[mode_name]=mode_cal
    cal={
        'method':'Mode-specific Platt scaling fit on Validation only',
        'global_fallback':global_cal,
        'by_image_mode':by_mode,
        'ranking_uses':'raw model logits; calibration does not change ranking metrics',
    }
    (out/'calibration.json').write_text(json.dumps(cal,indent=2),encoding='utf-8')
    (out/'validation_metrics.json').write_text(json.dumps({'best_epoch':best_epoch,'best_validation':val_metrics,'validation_selection_key':['mrr','recall_at_5','pr_auc_average_precision'],'training_rows':len(train_df),
        'training_csv_positive_prevalence':p,'target_effective_positive_ratio':target,'sampling_strategy':'within-query negative subsampling; all positives retained; hard/easy negatives balanced or alternated',
        'history':history},indent=2),encoding='utf-8')
    (out/'training_config.json').write_text(json.dumps(vars(args),indent=2),encoding='utf-8')
    print(f'Best validation checkpoint saved: {out}; best_epoch={best_epoch}; device={device}')
    print('Final Test was not accessed by this training script.')

if __name__=='__main__': main()
