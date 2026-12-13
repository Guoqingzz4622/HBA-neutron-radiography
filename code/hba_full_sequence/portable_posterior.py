# -*- coding: utf-8 -*-
"""Import already-computed SAME scientific target after strict local cache checks."""
from pathlib import Path
import os,time
import numpy as np
import common as io

def import_verified(model,cfg,out,path):
    from stable_sampler import SCIENTIFIC_KEYS
    start=time.perf_counter();p=Path(path);meta=io.read_json(p.with_suffix('.json'))
    if io.sha(Path(__file__).with_name('layered_model.py'))!=meta['likelihood_code_sha256']:raise ValueError('Likelihood implementation changed; bundled posterior cannot be imported.')
    if io.sha(p)!=meta['posterior_sha256']:raise ValueError('Bundled posterior changed.')
    if io.sha(out/'sufficient_statistics.npz')!=meta['statistics_sha256']:raise ValueError('Bundled posterior is for different sufficient statistics. Set portable_posterior to empty for a NEW fit.')
    if io.clean(model.layout)!=meta['layout'] or not np.array_equal(model.times,np.array(meta['times'])):raise ValueError('Bundled posterior layout/time mismatch.')
    for key in SCIENTIFIC_KEYS:
        if io.clean(cfg.get(key))!=meta['scientific_settings'].get(key):raise ValueError('Bundled posterior model mismatch: '+key)
    if cfg['seed']!=meta['seed']:raise ValueError('Bundled sampling seed differs; clear portable_posterior for another experiment.')
    with np.load(p,allow_pickle=False) as z:
        a=z['log_variances']
        if not np.array_equal(z['active_parameters'],model.active) or not np.array_equal(z['layer_kind'],model.kind):raise ValueError('Bundled active parameter mask differs.')
    if a.shape!=(cfg['chains'],cfg['draws'],model.G,model.P+len(model.global_mean)) or not np.isfinite(a).all():raise ValueError('Bundled sample shape/finite check failed.')
    if not np.array_equal(a[:,:,:,model.P:],np.broadcast_to(a[:,:,0:1,model.P:],a[:,:,:,model.P:].shape)):raise ValueError('Bundled global parameters not shared.')
    for chain in range(cfg['chains']):
        root=out/'mcmc'/('chain_%d'%(chain+1));root.mkdir(exist_ok=True)
        for name,value in [('log_variances.npy',a[chain,:,:,:model.P]),('global_parameters.npy',a[chain,:,0,model.P:])]:
            target=root/name;tmp=target.with_suffix('.tmp')
            with tmp.open('wb') as f:np.save(f,np.ascontiguousarray(value))
            os.replace(tmp,target)
        d=dict(meta['chain_completion'][chain]);d.update(sha256=io.sha(root/'log_variances.npy'),global_sha256=io.sha(root/'global_parameters.npy'),imported_verified_same_target=True)
        io.write_json(root/'completed.json',d)
    io.write_json(out/'mcmc/initialization_report.json',meta['initialization'])
    io.write_json(out/'fit_report.json',dict(meta['fit_report'],seconds_this_call=time.perf_counter()-start,
        original_sampling_seconds=meta['fit_report']['seconds_this_call'],new_mcmc_this_call=False,verified_same_target_import=True))
    io.write_json(out/'verified_import_report.json',dict(statistics_sha256=meta['statistics_sha256'],posterior_sha256=meta['posterior_sha256'],
        new_mcmc=False,original_real_mcmc=True,original_diagnostics=meta['diagnostics'],scope='Same exact sufficient-statistic Gaussian target. No raw image values supplied to this sampler outside the statistics.'))
    print('[VERIFIED POSTERIOR IMPORT] same statistics/model/time design; NO new MCMC; recomputing diagnostics/PPC locally',flush=True)
    return a
