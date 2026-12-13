"""Small matched-target pilot -> hybrid refit -> resume -> strict gate check."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from checks.check_standalone_pipeline import check as baseline
from threadpoolctl import threadpool_limits
import common as io

def check(root):
 root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
 baseline(root)
 old=root/'output';ident=io.read_json(old/'run_identity.json')
 ss=dict(ident['settings']);ss.update(roi_mask=str(root/'roi.tif'),output_dir=str(root/'hybrid'))
 cfg=dict(ident['model']);cfg.update(sampler_pilot_dir=str(old/'model'),sampler_initialization_posterior=str(old/'model/posterior_parameters.npz'),
     require_sampling_pass=False,sampler_jump_every=2,warmup=60,draws=60)
 from workflow import run
 run(ss,cfg)
 out=root/'hybrid';before=io.sha(out/'model/posterior_parameters.npz');report=io.read_json(out/'model/mcmc/pilot_proposal_report.json')
 assert report['verified_same_target']
 done=io.read_json(out/'model/mcmc/chain_1/completed.json');assert done['jump_proposed']==60
 assert max(done['refresh_iterations'])<cfg['warmup']
 run(ss,cfg);assert io.sha(out/'model/posterior_parameters.npz')==before
 # Reuse formal export's saved settings guard, without a costly third refit.
 from RUN_EXPORT_REFIT import run as export
 ti=out/'model/mcmc/target_identity.json';target=io.read_json(ti);target['settings']['require_sampling_pass']=True;io.write_json(ti,target)
 try:export(out)
 except RuntimeError as e:assert 'Sampling gate' in str(e)
 else:raise AssertionError('Strict export gate did not reject short-chain failure.')
 io.write_json(ti,dict(target,settings=dict(target['settings'],require_sampling_pass=False)))
 result=dict(tiff_pipeline=True,same_target_pilot_verified=True,new_hybrid_chains=True,resume_same_posterior_hash=True,
             metric_freezes_before_warmup_end=True,strict_export_gate=True,scientific_convergence_claim=False)
 print('REPAIR PIPELINE PASS',result);return result
if __name__=='__main__':
 with threadpool_limits(limits=1):check(sys.argv[1])
