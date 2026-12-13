# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
from scipy.special import ndtr
import common as io

FIELDS=['mean','sd','segment_loss_mean','segment_loss_sd','P_segment_loss','P_segment_gain','P_low_A','reference_frame','track_length','integration_difference','track_rate_mean','track_rate_sd','layer_type']


def reconstruct(model,samples,raw,settings,out):
    F,N=raw.shape;root=out/'model'/'segment_posterior';root.mkdir(exist_ok=True)
    per=min(samples.shape[1],max(2,model.cfg['prediction_parameter_draws']//len(samples)))
    chosen=[(c,int(d)) for c in range(len(samples)) for d in np.linspace(0,samples.shape[1]-1,per,dtype=int)]
    identity=io.clean(dict(posterior_sha256=io.sha(out/'model/posterior_parameters.npz'),statistics_sha256=io.sha(out/'model/sufficient_statistics.npz'),chosen=chosen,source_sha256=io.sha(__file__),shape=[F,N]))
    manifest=root/'identity.json'
    if manifest.exists() and io.read_json(manifest)!=identity:raise ValueError('Posterior reconstruction target changed.')
    io.write_json(manifest,identity);done=root/'completed.json';progress=root/'progress.json'
    if done.exists():
        saved=io.read_json(done)
        if any(io.sha(root/(name+'.npy'))!=saved['hashes'][name] for name in FIELDS):raise ValueError('Completed posterior products changed.')
        return {name:np.load(root/(name+'.npy'),mmap_mode='r') for name in FIELDS}
    start=io.read_json(progress)['groups'] if progress.exists() else 0;maps={}
    for name in FIELDS:
        p=root/(name+'.npy')
        if start and not p.exists():raise ValueError('Missing map despite checkpoint.')
        a=np.load(p,mmap_mode='r+') if p.exists() else np.lib.format.open_memmap(p,mode='w+',dtype='float32',shape=(F,N))
        if a.shape!=(F,N):raise ValueError('Map shape mismatch.')
        if not start:a[:]=np.nan
        maps[name]=a
    delta=model.cfg['loss_threshold'];low=model.cfg['low_attenuation_threshold'];chunk=settings['pixel_chunk']
    for g in range(start,model.G):
        details=[model.group_likelihood(samples[c,d,g],g,True) for c,d in chosen];caches=[{} for _ in chosen]
        for p in sorted(Path(model.cfg.get('segment_source_dir',str(out/'segments'))).glob('end_*_g_%03d_*.npz'%g)):
            with np.load(p,allow_pickle=False) as z:
                values=z['values'];pixels=z['pixels'];first=int(z['start']);obs=z['observed_indices'];roles=z['noise_roles']
            L=values.shape[1];idx=np.arange(first,first+L);pattern=(tuple(idx),tuple(obs),tuple(roles));mask=np.isin(idx,obs)
            from conditioning import factors,affine
            for a in range(0,len(values),chunk):
                b=min(len(values),a+chunk);Y=np.asarray(values[a:b],dtype='float64');shape=Y.shape
                sums={k:np.zeros(shape) for k in ['a','a2','d','d2','pl','pg','pa','half','rate','rate2']}
                for j,cache in enumerate(caches):
                    if pattern not in cache:
                        gain,offset,P,J,cov,_=factors(model,samples[chosen[j][0],chosen[j][1],g],g,details[j],idx,obs,roles)
                        var=np.maximum(np.diag(cov),0);lv=np.maximum(var+var[0]-2*cov[0],0)
                        dt=np.diff(model.times[idx]);rv=np.r_[np.nan,np.maximum(var[1:]+var[:-1]-2*np.diag(cov,1),0)/(dt*dt)]
                        cache[pattern]=(gain,offset,var,lv,rv)
                    gain,offset,var,lv,rv=cache[pattern];m=affine(Y[:,mask],gain,offset,model.constant_reference(g));d=m[:,0,None]-m
                    sigma=np.sqrt(np.maximum(var,1e-30));lsigma=np.sqrt(np.maximum(lv,1e-30))
                    pl=ndtr((d-delta)/lsigma);pg=ndtr((-d-delta)/lsigma);pa=ndtr((low-m)/sigma)
                    rate=np.concatenate([np.full((len(m),1),np.nan),-np.diff(m,axis=1)/np.diff(model.times[idx])[None,:]],axis=1)
                    rate[:,1:]=np.where(np.isfinite(Y[:,:-1])&np.isfinite(Y[:,1:]),rate[:,1:],np.nan)
                    sums['rate']+=rate;sums['rate2']+=rate*rate+rv
                    sums['a']+=m;sums['a2']+=m*m+var;sums['d']+=d;sums['d2']+=d*d+lv
                    sums['pl']+=pl;sums['pg']+=pg;sums['pa']+=pa
                    if j<len(caches)//2:sums['half']+=pl
                n=len(caches);mean=sums['a']/n;loss=sums['d']/n;half=len(caches)//2
                data=dict(track_rate_mean=sums['rate']/n,track_rate_sd=np.sqrt(np.maximum(sums['rate2']/n-(sums['rate']/n)**2,0)),mean=mean,sd=np.sqrt(np.maximum(sums['a2']/n-mean*mean,0)),segment_loss_mean=loss,
                    segment_loss_sd=np.sqrt(np.maximum(sums['d2']/n-loss*loss,0)),P_segment_loss=sums['pl']/n,
                    P_segment_gain=sums['pg']/n,P_low_A=sums['pa']/n,reference_frame=np.full(shape,first+1),
                    track_length=np.full(shape,len(obs)),layer_type=np.full(shape,int(model.kind[g])),integration_difference=np.abs(sums['half']/half-(sums['pl']-sums['half'])/(n-half)))
                for k,v in data.items():
                    for j,t in enumerate(idx):
                        good=np.isfinite(Y[:,j]) if model.cfg['training_mask'][t] else np.ones(len(Y),bool)
                        maps[k][t,pixels[a:b,j][good]]=v[good,j]
        for v in maps.values():v.flush()
        io.write_json(progress,dict(groups=g+1));print('[TRACK POSTERIOR] group %d/%d'%(g+1,model.G),flush=True)
    for t in range(F):
        if np.any(np.isfinite(np.asarray(raw[t]))&~np.isfinite(np.asarray(maps['mean'][t]))):raise RuntimeError('Valid observation lost in posterior reconstruction.')
    io.write_json(done,dict(hashes={k:io.sha(root/(k+'.npy')) for k in FIELDS},parameter_draws_used=len(chosen)))
    return maps
