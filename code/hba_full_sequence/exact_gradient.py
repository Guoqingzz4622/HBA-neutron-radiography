# -*- coding: utf-8 -*-
"""Analytic marginal score via conditional Gaussian covariance identities.
V5.9 candidate role-specific covariance. Scores include the marginalized shared h path.
"""
import numpy as np
from scipy.linalg import cho_factor,cho_solve

def value_gradient(model,eta,g):
    details=model.group_likelihood(eta,g,details=True)
    value,K,mh,Vh,_=details;grad=np.zeros(model.P+len(model.global_mean));F=model.F
    kh=np.exp(eta[2])*model.rw[1:,1:]
    hi=cho_solve(cho_factor(kh,lower=True,check_finite=False),np.eye(F-1),check_finite=False)
    grad[2]=.5*(np.sum(hi*Vh.T)+mh@hi@mh-(F-1))
    hm=np.r_[0.,mh];hv=np.zeros((F,F));hv[1:,1:]=Vh
    derivatives={}
    for role in ([0] if model.kind[g] else [0,1]):
        if model.kind[g]:
            DK=[(0,np.exp(eta[0])*model.rw)] if not model.constant_reference(g) else []
        else:
            glob=model.global_values(eta);column=5 if role else 0
            DK=[(column,np.exp(eta[column])*model.process_rw(eta,role)),(3,np.exp(eta[3])*model.vcov),
                (model.P,2*np.exp(2*glob[0])*np.outer(model.tau,model.tau))]
            for j,d in model.process_derivatives(eta,role):
                DK.append((j,np.exp(eta[column])*d))
        derivatives[role]=DK
    for idx,n,mean,scatter,roles in model.batches[g]:
        for role in np.unique(roles[:,0]):
            select=roles[:,0]==role;ii=idx[select];nn=n[select];rr=roles[select];L=ii.shape[1]
            K=details[4]['role_covariances'].get(int(role),details[1])
            noise=np.array([model.noise(eta,g,v) for v in rr]);C=K[ii[:,:,None],ii[:,None,:]]+np.eye(L)[None]*noise[:,None,:]
            inv=np.linalg.solve(C,np.broadcast_to(np.eye(L),C.shape));dev=mean[select]-model.level_mean(g)-hm[ii]
            E=scatter[select]+nn[:,None,None]*(dev[:,:,None]*dev[:,None,:]+hv[ii[:,:,None],ii[:,None,:]])
            score=.5*(inv@E@inv-nn[:,None,None]*inv)
            for j,d in derivatives[0 if model.kind[g] else int(role)]:grad[j]+=np.sum(score*d[ii[:,:,None],ii[:,None,:]])
            diagonal=np.diagonal(score,axis1=-2,axis2=-1)
            if model.kind[g]:grad[1]+=np.sum(diagonal*noise)
            else:
                grad[1]+=np.sum(diagonal*noise*(rr==0));grad[4]+=np.sum(diagonal*noise*(rr==1))
    from noise_calibration import score
    score(model.calibration[g],eta,grad)
    return value,grad

class Target:
    def __init__(self,model):
        self.model=model;self.ids=model.flat_active;self.n=len(self.ids);self.d=self.n+len(model.global_mean)
        self.mean=np.r_[model.mu.ravel()[self.ids],model.global_mean]
    def unpack(self,v):
        x=self.model.mu.copy();flat=x.ravel();flat[self.ids]=v[:self.n]
        return x,np.asarray(v[self.n:])
    def evaluate(self,v):
        m=self.model;x,glob=self.unpack(v);delta=(x-m.mu).ravel()
        value=-.5*delta@m.prior_precision@delta-.5*np.sum(((glob-m.global_mean)/m.global_sd)**2)
        grad=np.r_[-(m.prior_precision@delta)[self.ids],-(glob-m.global_mean)/m.global_sd**2]
        try:
            for g in range(m.G):
                ll,d=value_gradient(m,np.r_[x[g],glob],g);value+=ll
                local=np.zeros(m.G*m.P);local[g*m.P:g*m.P+m.P]=d[:m.P]
                grad[:self.n]+=local[self.ids];grad[self.n:]+=d[m.P:]
            if not np.isfinite(value) or not np.isfinite(grad).all():raise FloatingPointError()
            return float(value),grad
        except (ValueError,FloatingPointError,np.linalg.LinAlgError,OverflowError):
            return -np.inf,np.zeros(self.d)
