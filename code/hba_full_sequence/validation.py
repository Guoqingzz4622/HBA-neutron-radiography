# -*- coding: utf-8 -*-
"""Training-only fixed-coordinate refits; proper Gaussian-mixture scoring."""
import numpy as np
from scipy.special import logsumexp,ndtr
import common as io
from joint_states import selection
from conditioning import factors


def mixture_quantiles(means,variance,steps=20):
    sigma=np.sqrt(variance)[:,None,:];a=np.min(means-8*sigma,axis=0);b=np.max(means+8*sigma,axis=0);result=[]
    for p in [.025,.975]:
        lo=a.copy();hi=b.copy()
        for _ in range(steps):
            mid=(lo+hi)*.5;cdf=np.mean(ndtr((mid[None]-means)/sigma),axis=0);left=cdf<p
            lo=np.where(left,mid,lo);hi=np.where(left,hi,mid)
        result.append((lo+hi)*.5)
    return result


def score(model,samples,raw,train,cfg,out,yy,xx,settings):
    import tifffile
    chosen=selection(samples,cfg['parameter_draws']);target=np.flatnonzero(~train);F,N=raw.shape
    report=tifffile.imread(settings['report_roi_mask'])>0;band=tifffile.imread(settings['surface_background_band_path'])>0
    original=report[yy,xx];reference=band[yy,xx]
    domains=[np.ones(N,bool),original,(~original)&(~reference),reference];names=['expanded_model_domain','original_report_roi','added_analysis','reference_band']
    total=np.zeros((4,F,7));idx=np.arange(F)
    for g in range(model.G):
        cache=[{} for _ in chosen];details=[model.group_likelihood(samples[c,d,g],g,True) for c,d in chosen]
        for path in sorted((out/'segments').glob('end_*_g_%03d_*.npz'%g)):
            with np.load(path,allow_pickle=False) as z:Y=z['values'].astype(float);ids=z['pixels'][:,0];obs=z['observed_indices'];roles=z['noise_roles']
            if np.isfinite(Y[:,~train]).any():raise RuntimeError('Hidden values in training shards.')
            key=(tuple(obs),tuple(roles));factors_=[]
            for (c,d),detail,cc in zip(chosen,details,cache):
                if key not in cc:
                    gain,offset,P,J,cov,noise=factors(model,samples[c,d,g],g,detail,idx,obs,roles)
                    cc[key]=(gain[target],offset[target],np.diag(cov)[target]+noise[target])
                factors_.append(cc[key])
            gain=np.array([v[0] for v in factors_]);offset=np.array([v[1] for v in factors_]);variance=np.array([v[2] for v in factors_])
            if (variance<=0).any():raise ValueError('Invalid predictive variance.')
            for a in range(0,len(ids),cfg['score_chunk']):
                b=min(a+cfg['score_chunk'],len(ids));pixels=ids[a:b]
                means=np.einsum('nl,dhl->dnh',Y[a:b][:,obs],gain)+offset[:,None,:]
                predicted=means.mean(0);lo,hi=mixture_quantiles(means,variance,cfg.get('interval_bisection_steps',20))
                # First numerical use of hidden values and finite masks, AFTER training-only MCMC.
                actual=np.array([raw[t,pixels] for t in target],float).T;valid=np.isfinite(actual)
                lp=-.5*((actual[None]-means)**2/variance[:,None,:]+np.log(2*np.pi*variance[:,None,:]))
                density=logsumexp(lp,axis=0)-np.log(len(chosen));error=predicted-actual
                for k,domain in enumerate(domains):
                    for j,t in enumerate(target):
                        take=valid[:,j]&domain[pixels];n=int(take.sum())
                        if n:
                            total[k,t]+=[n,np.abs(error[take,j]).sum(),(error[take,j]**2).sum(),
                                np.sum((actual[take,j]>=lo[take,j])&(actual[take,j]<=hi[take,j])),
                                (hi[take,j]-lo[take,j]).sum(),density[take,j].sum(),len(obs)*n]
        print('[TRAIN-ONLY PREDICTION] group %d/%d'%(g+1,model.G),flush=True)
    rows=[]
    for k,name in enumerate(names):
        for t in target:
            n,sa,s2,covered,width,lpd,nt=total[k,t]
            rows.append(dict(domain=name,frame=int(t+1),observations=int(n),MAE=sa/n if n else None,
                RMSE=np.sqrt(s2/n) if n else None,predictive_interval_coverage=covered/n if n else None,
                mean_predictive_interval_width=width/n if n else None,mean_log_predictive_density=lpd/n if n else None,
                mean_training_observations_at_fixed_coordinate=nt/n if n else None))
    io.write_csv(out/'prediction_scores.csv',rows)
    io.write_json(out/'prediction_scope.json',dict(training_frames=(np.flatnonzero(train)+1).tolist(),hidden_frames=(target+1).tolist(),
        parameter_draws=len(chosen),interval_method='Numerical finite Gaussian-mixture CDF inversion',
        likelihood='New training-only parameter posterior; hidden values and finite masks excluded from cohorts/statistics/fitting; no motion used.',
        temporal_assumption='Fixed-coordinate continuous stochastic field. Future occupancy/motion is not forecast separately.',
        design_conditioning='Given existing fixed ROI/search/reference masks and time schedule; experimental sequence previously explored.',
        parameter_and_state_uncertainty=True,external_validation=False,physical_ice_validation=False))
