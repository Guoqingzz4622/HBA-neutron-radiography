"""Matched stress pilot: old independent increments vs correlated increments.

Synthetic data ONLY. Default standard has the original 4 x (1500 + 8000)
configuration. A single new seed is a pilot, not a calibration study.
"""
import argparse
from pathlib import Path
import csv
import numpy as np
from threadpoolctl import threadpool_limits
from benchmark_settings import BENCHMARK
from benchmark_current import run
import common as io

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--profile',choices=['quick','standard'],default='standard')
    p.add_argument('--output-dir',default=str(Path(__import__('CONFIG').OUTPUT_ROOT)/'matched_candidate_validation'))
    args=p.parse_args();root=Path(args.output_dir).resolve();summaries=[];observations=[]
    for name,correlation in [('v58_control','independent'),('v59_candidate','exponential')]:
        cfg=dict(BENCHMARK,profile=args.profile,output_dir=str(root/name),seeds=[20261102],
            jobs=[['retreating_texture_stress','fit']],individual_increment_correlation=correlation)
        folder=run(cfg)
        job=folder/'retreating_texture_stress_fit_seed20261102'
        with np.load(job/'truth.npz',allow_pickle=False) as z:
            observations.append(z['observations'].copy())
        with (folder/'benchmark_summary.csv').open(encoding='utf-8',newline='') as f:
            rows=list(csv.DictReader(f))
        for row in rows:row['arm']=name;summaries.append(row)
    if not np.array_equal(observations[0],observations[1],equal_nan=True):
        raise RuntimeError('Control/candidate observations do not match.')
    io.write_csv(root/'matched_stress_comparison.csv',summaries)
    io.write_json(root/'comparison_scope.json',dict(same_observations=True,new_seed=20261102,
        calibration_file_used=False,old_posterior_reused=False,diagnostic_gates_unchanged=True,
        one_seed_pilot=True,formal_interval_calibration=False,
        control='V5.8 equations, priors and sampler via independent-increment mode; fresh MCMC.',
        candidate='Only individual increment correlation and its two role length scales are added.'))
    import zipfile
    with zipfile.ZipFile(root/'candidate_validation_review.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in root.rglob('*'):
            if f.is_file() and f.suffix in ('.csv','.json','.png') and f.name!='checkpoint.json':
                z.write(f,str(f.relative_to(root)))
    print('[CANDIDATE COMPARISON DONE]',root/'candidate_validation_review.zip',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
