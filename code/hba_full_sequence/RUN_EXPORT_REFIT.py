# -*- coding: utf-8 -*-
"""Verified current-release export only; no optimization, no new sampling."""
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
import common as io
from settings import SETTINGS
from release_meta import RELEASE,model_id,source_hashes
from layered_dataset import load
from layered_model import MarginalModel,diagnostics


def run(output=None):
    out=Path(output or SETTINGS['output_dir']).resolve();ident=io.read_json(out/'run_identity.json');ss=ident['settings']
    target=io.read_json(out/'model/mcmc/target_identity.json');cfg=target['settings']
    if target['version']!=model_id(cfg) or not all(ident['train']):raise ValueError('Completed full-frame current-release samples required.')
    sources=source_hashes()
    if sources!=ident['sources']:raise ValueError('Code changed; recover with the EXACT original current-release package.')
    from domain_geometry import verify_domains
    verify_domains(ss)
    stats=out/'model/sufficient_statistics.npz';marker=io.read_json(out/'segments/completed.json')
    if io.sha(stats)!=target['statistics'] or io.sha(stats)!=marker['statistics_sha256']:raise ValueError('Statistics changed.')
    for item in marker['shards']:
        if io.sha(Path(cfg['segment_source_dir'])/item['name'])!=item['sha256']:raise ValueError('Fixed-coordinate paths changed.')
    rp=Path(ss['cache_raw_path']);gp=Path(ss['cache_geometry_path'])
    if io.sha(rp)!=ss['raw_sha256'] or io.sha(gp)!=ss['geometry_sha256']:raise ValueError('Input cache changed.')
    with np.load(gp,allow_pickle=False) as z:yy=z['yy'];xx=z['xx'];gid=z['group'];times=z['times'];shape=tuple(map(int,z['shape']))
    raw=np.load(rp,mmap_mode='r');model=MarginalModel(load(stats),times,io.read_json(out/'model/layer_layout.json'),cfg)
    with np.load(out/'model/posterior_parameters.npz',allow_pickle=False) as z:samples=z['log_variances']
    digest=io.sha(out/'model/posterior_parameters.npz')
    for c in range(cfg['chains']):
        root=out/'model/mcmc'/('chain_%d'%(c+1));done=io.read_json(root/'completed.json');p=root/'log_variances.npy';gp=root/'global_parameters.npy'
        if io.sha(p)!=done['sha256'] or io.sha(gp)!=done['global_sha256']:raise ValueError('Completed chain changed.')
        local=np.load(p,mmap_mode='r');glob=np.load(gp,mmap_mode='r')
        if not np.array_equal(samples[c,:,:,:model.P],local) or not np.array_equal(samples[c,:,:,model.P:],np.broadcast_to(glob[:,None,:],samples[c,:,:,model.P:].shape)):raise ValueError('Combined archive differs from completed chains.')
        del local,glob
    with io.lock(out):
        start=time.perf_counter();print('[EXPORT ONLY] current-release fixed-coordinate field; NO MAP/MCMC',flush=True)
        from workflow import export_all
        diag=diagnostics(samples,cfg,out/'model',model)
        if cfg.get('require_sampling_pass',False) and not diag['passed']:
            raise RuntimeError('Sampling gate failed; formal export is blocked. Inspect sampler_diagnostic_review.zip.')
        export_all(model,samples,raw,yy,xx,gid,times,shape,cfg,ss,out,diag)
        if io.sha(out/'model/posterior_parameters.npz')!=digest:raise RuntimeError('Original posterior unexpectedly changed.')
        io.write_json(out/'recovery_report.json',dict(seconds_this_call=time.perf_counter()-start,new_mcmc=False,completed=True,posterior_sha256=digest))
        from workflow import packet
        packet(out,'review_packet.zip');print('[SEND]',out/'review_packet.zip',flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
