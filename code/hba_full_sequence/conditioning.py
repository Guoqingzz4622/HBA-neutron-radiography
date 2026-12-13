# -*- coding: utf-8 -*-
import numpy as np

def factors(model,eta,g,details,idx,obs,roles):
    _,K,mh,Sh,_=details;K=model.covariance_for_roles(details,roles);noise=model.noise(eta,g,roles)
    pos=np.searchsorted(idx,obs);L=len(idx)
    if model.constant_reference(g):
        v=1/(1/model.cfg['reference_level_sd']**2+np.sum(1/noise[pos]))
        w=v/noise[pos];gain=np.broadcast_to(w,(L,len(obs))).copy();P=np.full((L,L),v)
    else:
        C=K[np.ix_(obs,obs)]+np.diag(noise[pos])
        gain=np.linalg.solve(C,K[np.ix_(obs,idx)]).T if len(obs) else np.zeros((L,0))
        P=K[np.ix_(idx,idx)]-gain@K[np.ix_(obs,idx)];P=(P+P.T)*.5
    J=model.B[idx]-gain@model.B[obs]
    offset=model.level_mean(g)*(1-gain.sum(1))+J@mh
    cov=P+J@Sh@J.T;cov=(cov+cov.T)*.5
    if np.min(np.diag(cov)) < -1e-7:raise RuntimeError('Negative conditional covariance.')
    return gain,offset,P,J,cov,noise

def affine(Y,gain,offset,is_reference):
    if is_reference:
        return (Y@gain[0])[:,None]+offset[None,:]
    return Y@gain.T+offset
