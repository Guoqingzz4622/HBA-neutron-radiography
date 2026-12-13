# -*- coding: utf-8 -*-
"""Gaussian conditional PPC from exact cohort means/scatter, without pixel subsampling.
Matrix-normal sample mean and noncentral-Wishart scatter decomposition. This checks
same-data statistics; it does not reconstruct images or perform independent validation.
"""
import numpy as np
import common as io
from conditioning import factors
from joint_states import root_psd,selection
from fit_review import stats

def draw_cohort(mean,centered_scatter,covariance,n,rng):
    F=len(mean);L=root_psd(covariance)
    eig,U=np.linalg.eigh((centered_scatter+centered_scatter.T)*.5)
    if eig.min() < -max(1e-7,float(eig.max())*1e-8):raise ValueError('Non-PSD transformed cohort scatter.')
    ids=np.flatnonzero(eig>max(1e-12,float(eig.max())*1e-12))
    ids=ids[-min(n-1,F):] if n>1 else np.array([],int)
    A=np.sqrt(np.maximum(eig[ids],0))[:,None]*U[:,ids].T
    Z=A+rng.normal(size=A.shape)@L.T
    scatter=Z.T@Z;df=n-1-len(ids)
    if df>=F:
        B=np.tril(rng.normal(size=(F,F)),-1);B[np.diag_indices(F)]=np.sqrt(rng.chisquare(df-np.arange(F)))
        C=L@B;scatter+=C@C.T
    elif df>0:
        C=rng.normal(size=(df,F))@L.T;scatter+=C.T@C
    return mean+L@rng.normal(size=F)/np.sqrt(n),scatter

def accumulate(target,mean,scatter,n,observed,domains):
    F=len(mean);valid=np.zeros(F,bool);valid[observed]=True
    for d in domains:
        target[d,valid,0]+=n;target[d,valid,1]+=n*mean[valid]
        target[d,valid,2]+=np.diag(scatter)[valid]+n*mean[valid]**2
        for t in range(1,F):
            if valid[t] and valid[t-1]:
                dm=mean[t]-mean[t-1];sv=scatter[t,t]+scatter[t-1,t-1]-2*scatter[t,t-1]
                target[d,t,3]+=n;target[d,t,4]+=n*dm;target[d,t,5]+=sv+n*dm*dm

def calculate(model,samples,draws=128,seed=8261):
    chosen=selection(samples,draws);F=model.F;observed=np.zeros((4,F,6));rep=np.zeros((len(chosen),4,F,6));allidx=np.arange(F)
    for g in range(model.G):
        for row in model.records[g]:
            role=int(row.get('role', row['noise'][row['idx'][0]] if len(row['idx']) else 0));domains=[0,3 if model.kind[g] else (2 if role else 1)]
            accumulate(observed,row['mean'],row['scatter'],int(row['n']),row['idx'],domains)
    for j,(chain,draw) in enumerate(chosen):
        rng=np.random.default_rng(seed+1009*j)
        for g in range(model.G):
            eta=samples[chain,draw,g];detail=model.group_likelihood(eta,g,True);h=detail[2]+root_psd(detail[3])@rng.normal(size=F-1)
            for row in model.records[g]:
                obs=row['idx'];role=int(row.get('role', row['noise'][obs[0]] if len(obs) else 0));roles=np.full(F,role,'uint8');n=int(row['n'])
                gain,offset,P,J,cv,noise=factors(model,eta,g,detail,allidx,obs,roles)
                mean=gain@row['mean'][obs]+model.level_mean(g)*(1-gain.sum(1))+J@h
                scatter=gain@row['scatter'][np.ix_(obs,obs)]@gain.T
                mean,scatter=draw_cohort(mean,scatter,P+np.diag(noise),n,rng)
                domains=[0,3 if model.kind[g] else (2 if role else 1)]
                accumulate(rep[j],mean,scatter,n,obs,domains)
    return stats(observed),stats(rep)

def write(model,samples,out,draws=128):
    observed,rep=calculate(model,samples,draws);names=['expanded_model_domain','original_report_roi','added_analysis','reference_band'];stat=['mean_attenuation','spatial_sd','adjacent_fixed_coordinate_difference_sd']
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);q=np.nanquantile(rep,[.025,.5,.975],axis=0)
    rows=[]
    for g,name in enumerate(names):
        for t in range(model.F):
            for k,s in enumerate(stat):
                y=observed[g,t,k];rows.append(dict(domain=name,frame=t+1,statistic=s,observed=y,replicate_q025=q[0,g,t,k],replicate_median=q[1,g,t,k],replicate_q975=q[2,g,t,k],inside_95=bool(q[0,g,t,k]<=y<=q[2,g,t,k]) if np.isfinite(y) else ''))
    io.write_csv(out/'statistics_PPC.csv',rows)
    io.write_json(out/'statistics_PPC_scope.json',dict(method='Conditional Gaussian matrix-normal/noncentral-Wishart decomposition using all exact cohort means/scatter',draws=len(rep),pixel_subsampling=False,independent_prediction=False,
        numerical='PSD eigendecomposition with roundoff-level rank tolerance; not a spatial correlation model. Image-space PPC remains an independent software cross-check.'))
    return rows
