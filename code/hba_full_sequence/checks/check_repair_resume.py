"""Injected interruption after checkpoint; compare resumed vs uninterrupted chains."""
from pathlib import Path
import sys,shutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import common as io
from layered_dataset import load
from layered_model import MarginalModel
from threadpoolctl import threadpool_limits
import stable_sampler

def check(source,destination):
 source=Path(source).resolve();destination=Path(destination).resolve()
 ss=io.read_json(source/'run_identity.json')['settings'];cfg=io.read_json(source/'model/mcmc/target_identity.json')['settings']
 with np.load(ss['cache_geometry_path']) as z:times=z['times'].copy()
 cfg=dict(cfg,sampler_pilot_dir=str(source/'model'),sampler_initialization_posterior=str(source/'model/posterior_parameters.npz'),
   chains=2,warmup=40,draws=40,checkpoint_every=20,sampler_jump_every=2)
 model=MarginalModel(load(source/'model/sufficient_statistics.npz'),times,io.read_json(source/'model/layer_layout.json'),cfg)
 for name in ['full','interrupted']:
  out=destination/name;out.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/'model/sufficient_statistics.npz',out/'sufficient_statistics.npz')
 full=stable_sampler.fit(model,cfg,destination/'full')
 original=stable_sampler.mala;calls=[0]
 def interrupted(*args,**kwargs):
  calls[0]+=1
  if calls[0]==28:raise InterruptedError('Injected checkpoint recovery test.')
  return original(*args,**kwargs)
 stable_sampler.mala=interrupted
 try:
  try:stable_sampler.fit(model,cfg,destination/'interrupted')
  except InterruptedError:pass
  else:raise AssertionError('Expected injected interruption.')
 finally:stable_sampler.mala=original
 resumed=stable_sampler.fit(model,cfg,destination/'interrupted')
 assert np.array_equal(full,resumed),float(np.max(np.abs(full-resumed)))
 print('PASS: injected interruption at update 28, checkpoint at 20; resumed 2-chain draws exactly equal uninterrupted hybrid run.')
if __name__=='__main__':
 with threadpool_limits(limits=1):check(sys.argv[1],sys.argv[2])
