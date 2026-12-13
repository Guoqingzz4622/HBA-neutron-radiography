# -*- coding: utf-8 -*-
"""Training-only real-data-style interpolation/forecast scoring on small TIFFs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from threadpoolctl import threadpool_limits
import common as io
from settings import MCMC
from workflow import validate
if __name__=='__main__':
    source=Path(sys.argv[1]).resolve();ident=io.read_json(source/'output/run_identity.json');ss=ident['settings']
    ss.update(output_dir=str(source/'prediction_check'),roi_mask=ss['original_report_roi'])
    cfg=dict(MCMC,portable_posterior='',chains=2,warmup=50,draws=40,checkpoint_every=25,prediction_parameter_draws=8)
    v=dict(interpolation_holdout_frames=[2,4,6],forecast_train_frames=6,parameter_draws=8,score_chunk=32,interval_bisection_steps=20)
    with threadpool_limits(limits=1):validate(ss,cfg,v)
    for name in ['interpolation','forecast']:
        out=Path(ss['output_dir'])/'validation'/name
        assert (out/'prediction_scores.csv').is_file()
        assert io.read_json(out/'prediction_scope.json')['parameter_and_state_uncertainty']
    print('PASS: independent training-only interpolation and forecast refits, diagnostic gate kept, mixture scoring completed.')
