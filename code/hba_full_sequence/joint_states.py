# -*- coding: utf-8 -*-
"""Conditional joint state sampling: one shared path per group and parameter draw."""
import numpy as np
from pathlib import Path
import common as io


def root_psd(cov):
    cov=(cov+cov.T)*.5
    val,vec=np.linalg.eigh(cov)
    if val.min() < -1e-7*max(1.,np.max(np.abs(val))):raise ValueError('Non-positive state covariance.')
    return vec*np.sqrt(np.maximum(val,0))[None,:]


def selection(samples,count):
    per=min(samples.shape[1],max(1,int(count)//len(samples)))
    return [(c,int(d)) for c in range(len(samples)) for d in np.linspace(0,samples.shape[1]-1,per,dtype=int)]


def conditional(model,K,idx,observed,r):
    """u | observed y,h. Full calendar prior, selected track times."""
    ki=K[np.ix_(idx,idx)]
    if len(observed):
        C=K[np.ix_(observed,observed)]+r*np.eye(len(observed))
        gain=np.linalg.solve(C,K[np.ix_(observed,idx)]).T
        cov=ki-gain@K[np.ix_(observed,idx)]
    else:gain=np.zeros((len(idx),0));cov=ki
    return gain,root_psd(cov)


def draw(model,eta,folder,raw_shape,out,seed):
    from conditioning import factors,affine
    rng=np.random.default_rng(seed);F,N=raw_shape
    state=np.lib.format.open_memmap(out/'temporary_state.npy',mode='w+',dtype='float32',shape=(F,N));state[:]=np.nan
    replicate=np.lib.format.open_memmap(out/'temporary_replicate.npy',mode='w+',dtype='float32',shape=(F,N));replicate[:]=np.nan
    for g in range(model.G):
        details=model.group_likelihood(eta[g],g,True);_,K,mh,Sh,_=details
        h=mh+root_psd(Sh)@rng.normal(size=len(mh));cache={}
        for path in sorted(folder.glob('end_*_g_%03d_*.npz'%g)):
            with np.load(path,allow_pickle=False) as z:
                Y=z['values'].astype(float);pixels=z['pixels'];first=int(z['start']);idx=np.arange(first,first+Y.shape[1]);obs=z['observed_indices'];roles=z['noise_roles']
            key=(tuple(idx),tuple(obs),tuple(roles));mask=np.isin(idx,obs)
            if key not in cache:
                gain,offset,P,J,cov,noise=factors(model,eta[g],g,details,idx,obs,roles)
                cache[key]=(gain,P,J,noise,None if model.constant_reference(g) else root_psd(P))
            gain,P,J,noise,L=cache[key]
            offset=model.level_mean(g)*(1-gain.sum(1))+J@h
            mu=affine(Y[:,mask],gain,offset,model.constant_reference(g))
            values=mu+(rng.normal(size=(len(Y),1))*np.sqrt(P[0,0]) if model.constant_reference(g) else rng.normal(size=mu.shape)@L.T)
            rep=values+rng.normal(size=values.shape)*np.sqrt(noise)[None,:]
            for j,t in enumerate(idx):
                good=np.isfinite(Y[:,j]) if model.cfg['training_mask'][t] else np.ones(len(Y),bool)
                state[t,pixels[good,j]]=values[good,j];replicate[t,pixels[good,j]]=rep[good,j]
    state.flush();replicate.flush();return state,replicate
