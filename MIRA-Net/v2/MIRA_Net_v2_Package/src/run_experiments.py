from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(description='Run the Validation-only MIRA-Net v2 experiment grid across fixed seeds.')
    ap.add_argument('--dataset',required=True); ap.add_argument('--split-manifest',required=True)
    ap.add_argument('--output-root',required=True); ap.add_argument('--device',default='auto')
    ap.add_argument('--epochs',type=int,default=40)
    ap.add_argument('--seeds',type=int,nargs='+',default=[11,23,37],help='Initial grid defaults to the three approved fixed seeds.')
    args=ap.parse_args()
    root=Path(args.output_root); root.mkdir(parents=True,exist_ok=True)
    here=Path(__file__).resolve().parent
    for seed in args.seeds:
        for ratio in ('0.25','0.4','0.5'):
            for exp in ('E0','E1','E2'):
                name=f'{exp}_R{ratio.replace(".","")}_S{seed}'
                cmd=[sys.executable,str(here/'train.py'),'--dataset',args.dataset,'--split-manifest',args.split_manifest,
                     '--output-dir',str(root/name),'--experiment',exp,'--target-positive-ratio',ratio,
                     '--seed',str(seed),'--device',args.device,'--epochs',str(args.epochs)]
                subprocess.run(cmd,check=True)
                val_report=root/name/'validation_metrics.json'
                subprocess.run([sys.executable,str(here/'evaluate.py'),'--dataset',args.dataset,'--split-manifest',args.split_manifest,
                                '--model-dir',str(root/name),'--split','validation','--output',str(root/name/'validation_evaluation.json'),
                                '--device',args.device,'--bootstrap-resamples','0'],check=True)
    print(f'Completed {len(args.seeds)*9} Validation-only runs. Compare mean/std across seeds; do not access Final Test during selection.')

if __name__=='__main__': main()
