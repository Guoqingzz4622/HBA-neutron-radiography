# -*- coding: utf-8 -*-
"""Same-data PPC comparison; explicitly not held-out or external validation."""
from pathlib import Path
import numpy as np
import common as io


def write(ss,out):
    if ss['input_mode']!='v56_cache':return
    old=io.read_json(Path(ss['v56_source_dir'])/'fit_review/PPC_scope.json');new=io.read_json(out/'fit_review/PPC_scope.json')
    if old['domains']!=new['domains'] or old['statistic_names']!=new['statistic_names']:raise ValueError('PPC comparison domain/statistic mismatch.')
    a=np.asarray(old['observed'],float);b=np.asarray(new['observed'],float)
    if not np.allclose(a,b,rtol=1e-5,atol=1e-7,equal_nan=True):raise ValueError('PPC source observations differ.')
    rows=[]
    for k,name in enumerate(new['domains']):
        for j,stat in enumerate(new['statistic_names']):
            observed=b[k,:,j];valid=np.isfinite(observed)
            if not valid.any():continue
            medold=np.asarray(old['replicate_median'],float)[k,:,j];mednew=np.asarray(new['replicate_median'],float)[k,:,j]
            lo=np.asarray(new['replicate_q025'],float)[k,:,j];hi=np.asarray(new['replicate_q975'],float)[k,:,j]
            rows.append(dict(domain=name,statistic=stat,valid_frames=int(valid.sum()),V56_statistic_RMSE=np.sqrt(np.mean((medold[valid]-observed[valid])**2)),
                current_statistic_RMSE=np.sqrt(np.mean((mednew[valid]-observed[valid])**2)),current_inside=int(np.sum(valid&(observed>=lo)&(observed<=hi))),
                scope='Same-data PPC statistic discrepancy, not recognition accuracy or independent prediction.'))
    io.write_csv(out/'fit_review/PPC_comparison_with_V56.csv',rows)
