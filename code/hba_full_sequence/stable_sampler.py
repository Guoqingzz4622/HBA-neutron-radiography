# -*- coding: utf-8 -*-
"""V5.7.1 numerical correction. Same marginal posterior; exact-MH MALA.
Full parameter metric includes observation noise and all global coordinates.
Only warmup adapts. MAP/curvature are initialization/proposals, never posterior.
"""
from pathlib import Path
import json,time
import numpy as np
from scipy.optimize import minimize
import common as io
from release_meta import model_id,description
from exact_gradient import Target
from sampler_primitives import backend

SCIENTIFIC_KEYS=['initial_level_mean','initial_level_sd','prior_individual_step_sd','prior_initial_velocity_sd',
 'initial_velocity_log_sd_prior_sd','prior_velocity_step_sd','prior_observation_sd','prior_shared_step_sd',
 'log_variance_prior_sd','spatial_prior_strength','prior_added_observation_sd','prior_reference_observation_sd',
 'prior_reference_shared_sd','reference_level_mean','reference_level_sd','noise_role_log_variance_sd',
 'prior_reference_individual_step_sd','reference_model','trajectory_design','process_time_knots','process_log_increment_sd','training_mask',
 'individual_increment_correlation','prior_increment_correlation_length','increment_log_length_prior_sd','noise_calibration_file','noise_calibration_sha256']

def metric(target,point):
    n=len(point);H=np.empty((n,n));h=1e-3
    for j in range(n):
        a=point.copy();b=point.copy();a[j]+=h;b[j]-=h
        H[:,j]=-(target.evaluate(a)[1]-target.evaluate(b)[1])/(2*h)
    H=(H+H.T)*.5;v,U=np.linalg.eigh(H)
    # Proposal regularization, not prior modification or parameter bounds.
    cov=(U/np.maximum(v,.1))@U.T;cov=(cov+cov.T)*.5
    return np.linalg.cholesky(cov),dict(min_raw_precision=float(v.min()),max_raw_precision=float(v.max()))

def mala(target,v,lp,grad,L,step,rng):
    gz=L.T@grad
    noise=rng.normal(size=len(v));dz=.5*step**2*gz+step*noise
    proposal=v+L@dz;newlp,newgrad=target.evaluate(proposal)
    if not np.isfinite(newlp):return v,lp,grad,False
    reverse=-dz-.5*step**2*(L.T@newgrad)
    logratio=newlp-lp-.5*(reverse@reverse/step**2-noise@noise)
    if np.log(rng.uniform())<min(0.,logratio):return proposal,newlp,newgrad,True
    return v,lp,grad,False

def initialize(target,cfg,out):
    model=target.model;v=target.mean.copy();source=cfg.get('sampler_initialization_posterior','')
    if source:
        p=Path(source);ident=io.read_json(p.parent/'mcmc/target_identity.json')
        if ident['statistics']!=io.sha(out/'sufficient_statistics.npz') or ident['layout']!=io.clean(model.layout):
            raise ValueError('Initialization statistics/layout do not match this posterior.')
        for key in SCIENTIFIC_KEYS:
            if ident['settings'].get(key)!=io.clean(cfg.get(key)):raise ValueError('Initialization model differs: '+key)
        if not np.allclose(ident['profile_anchors'],model.profile_anchors,rtol=0,atol=1e-12):raise ValueError('Initialization time design differs.')
        with np.load(p,allow_pickle=False) as z:a=z['log_variances']
        if a.shape[2:]!=(model.G,model.P+len(model.global_mean)):raise ValueError('Initialization sample dimensions differ.')
        # One existing SAME-TARGET draw, initialization only; no draw reuse/concatenation.
        x=a[0,-1];v=np.r_[x[:,:model.P].ravel()[target.ids],x[0,model.P:]]
    print('[INITIALIZATION] same posterior; unbounded joint optimization + standardized-score check',flush=True)
    baseline=target.evaluate(v)[0];history=[]
    def fun(a):
        value,gradient=target.evaluate(a)
        return -(value-baseline),-gradient
    # Unbounded analytic-gradient optimization. Relative tolerance uses centered log density.
    result=minimize(fun,v,jac=True,method='L-BFGS-B',options=dict(maxiter=2000,maxfun=20000,ftol=1e-13,gtol=1e-4,maxls=40,maxcor=30))
    v=result.x;L,details=metric(target,v);lp,gradient=target.evaluate(v)
    standardized=float(np.max(np.abs(L.T@gradient)))
    # A second curvature-scaled optimization resolves disparate variance scales.
    for attempt in range(4):
        if standardized<.15:break
        center=v.copy();base=lp
        def whitened(z):
            value,gg=target.evaluate(center+L@z);return -(value-base),-(L.T@gg)
        r=minimize(whitened,np.zeros(target.d),jac=True,method='BFGS',options=dict(maxiter=400,gtol=1e-5))
        candidate=center+L@r.x;value,gg=target.evaluate(candidate)
        if value>=lp:v=candidate;lp=value;gradient=gg
        L,details=metric(target,v);standardized=float(np.max(np.abs(L.T@gradient)))
        history.append(dict(attempt=attempt+1,success=bool(r.success),message=str(r.message),standardized_score=standardized))
    report=dict(role='Initialization and proposal geometry only; no posterior samples',source_same_target_initialization=str(source),
        bounds=None,success=bool(result.success),message=str(result.message),iterations=int(result.nit),
        log_posterior_gain=float(lp-baseline),standardized_score=standardized,refinements=history,**details)
    io.write_json(out/'mcmc/initialization_report.json',report)
    print('[INITIALIZATION SCORE]',standardized,'(optimizer flag recorded separately)',flush=True)
    if not np.isfinite(lp) or standardized>.5:
        raise RuntimeError('Initialization has not stabilized; see initialization_report.json. No MCMC run or false convergence claim.')
    return v,L

def fit(model,cfg,out):
    from noise_calibration import resolve
    cfg=resolve(cfg)
    backend();start=time.perf_counter();out=Path(out);folder=out/'mcmc';folder.mkdir(parents=True,exist_ok=True)
    target=Target(model)
    identity=io.clean(dict(version=model_id(cfg),scientific_model=description(cfg),settings=cfg,
        layout=model.layout,statistics=io.sha(out/'sufficient_statistics.npz'),code=io.sha(__file__),
        gradient_code=io.sha(Path(__file__).with_name('exact_gradient.py')),likelihood_code=io.sha(Path(__file__).with_name('layered_model.py')),
        profile_anchors=model.profile_anchors,profile_training_end_frame=model.profile_training_end+1,
        pilot_sha256=io.sha(Path(cfg['sampler_pilot_dir'])/'posterior_parameters.npz') if cfg.get('sampler_pilot_dir') else None))
    ip=folder/'target_identity.json'
    if ip.exists() and io.read_json(ip)!=identity:raise ValueError('Sampler/settings changed; use a new output directory.')
    io.write_json(ip,identity)
    if cfg.get('portable_posterior'):
        from portable_posterior import import_verified
        return import_verified(model,cfg,out,cfg['portable_posterior'])
    init=folder/'numerical_initialization.npz'
    if init.exists():
        with np.load(init,allow_pickle=False) as z:v0=z['point'].copy();L0=z['metric_cholesky'].copy()
    else:
        v0,L0=initialize(target,cfg,out);io.atomic_npz(init,point=v0,metric_cholesky=L0)
    from pilot_proposal import verified_pilot,independence_step
    pilot=verified_pilot(target,cfg,out)
    local=[];globaldraw=[]
    warmup=int(cfg['warmup'])
    # Freeze metric before the terminal step-size tuning stage.
    metric_end=max(1,int(.75*warmup))
    metric_schedule=sorted(set([min(100,metric_end),max(1,warmup//4),max(1,warmup//2),metric_end]))
    jump_every=int(cfg.get('sampler_jump_every',5))
    if jump_every<1:raise ValueError('sampler_jump_every must be positive.')
    for chain in range(cfg['chains']):
        root=folder/('chain_%d'%(chain+1));root.mkdir(exist_ok=True);dp=root/'log_variances.npy';gp=root/'global_parameters.npy';cp=root/'checkpoint.npz';done=root/'completed.json'
        if done.exists():
            d=io.read_json(done)
            if io.sha(dp)!=d['sha256'] or io.sha(gp)!=d['global_sha256']:raise ValueError('Completed draws changed.')
            local.append(np.load(dp));globaldraw.append(np.load(gp));continue
        rng=np.random.default_rng(cfg['seed']+10007*(chain+1));L=L0.copy();v=v0+L@rng.normal(size=target.d)*(.5+.25*chain)
        if pilot is not None:
            v=pilot.initial(chain,rng);L,_=metric(target,v)
        lp,grad=target.evaluate(v);step=.3;accepted=0;proposed=0;begin=0;refresh=[];jump_accepted=0;jump_proposed=0
        draws=np.load(dp,mmap_mode='r+') if dp.exists() else np.lib.format.open_memmap(dp,mode='w+',dtype='float64',shape=(cfg['draws'],model.G,model.P))
        gd=np.load(gp,mmap_mode='r+') if gp.exists() else np.lib.format.open_memmap(gp,mode='w+',dtype='float64',shape=(cfg['draws'],len(model.global_mean)))
        if cp.exists():
            with np.load(cp,allow_pickle=False) as z:
                v=z['point'].copy();L=z['metric_cholesky'].copy();step=float(z['step']);accepted=int(z['accepted']);proposed=int(z['proposed']);begin=int(z['iteration']);refresh=z['refresh'].tolist();rng.bit_generator.state=json.loads(str(z['rng_state'].item()))
                jump_accepted=int(z['jump_accepted']);jump_proposed=int(z['jump_proposed'])
            lp,grad=target.evaluate(v)
        for it in range(begin,cfg['warmup']+cfg['draws']):
            v,lp,grad,ok=mala(target,v,lp,grad,L,step,rng);accepted+=int(ok);proposed+=1
            if it<cfg['warmup']:
                step=float(np.clip(step*np.exp((it+20.)**(-.6)*(int(ok)-.574)),.005,2.))
                if it+1 in metric_schedule:
                    L,_=metric(target,v);refresh.append(it+1)
            if pilot is not None and (it+1)%jump_every==0:
                v,lp,grad,jok=independence_step(target,v,lp,grad,pilot,rng)
                jump_proposed+=1;jump_accepted+=int(jok)
            if it>=cfg['warmup']:
                x,glob=target.unpack(v);draws[it-cfg['warmup']]=x;gd[it-cfg['warmup']]=glob
            if (it+1)%cfg['checkpoint_every']==0 or it+1==cfg['warmup']+cfg['draws']:
                draws.flush();gd.flush();io.atomic_npz(cp,point=v,metric_cholesky=L,step=step,accepted=accepted,proposed=proposed,
                    iteration=it+1,refresh=np.array(refresh,int),jump_accepted=jump_accepted,jump_proposed=jump_proposed,rng_state=json.dumps(rng.bit_generator.state))
                print('[HYBRID SAMPLER] chain %d/%d iteration %d/%d; MALA=%d/%d; jumps=%d/%d'%(chain+1,cfg['chains'],it+1,cfg['warmup']+cfg['draws'],accepted,proposed,jump_accepted,jump_proposed),flush=True)
        draws.flush();gd.flush();io.write_json(done,dict(sha256=io.sha(dp),global_sha256=io.sha(gp),accepted=accepted,proposed=proposed,
            adaptation_frozen_after_warmup=True,refresh_iterations=refresh,metric_frozen_at=metric_end,step=step,
            jump_accepted=jump_accepted,jump_proposed=jump_proposed,proposal_frozen=True))
        local.append(np.array(draws));globaldraw.append(np.array(gd));draws._mmap.close();gd._mmap.close()
    a=np.stack(local);b=np.stack(globaldraw);samples=np.concatenate([a,np.broadcast_to(b[:,:,None,:],(*a.shape[:3],b.shape[-1]))],axis=-1)
    io.write_json(out/'fit_report.json',dict(seconds_this_call=time.perf_counter()-start,parameter_groups=model.G,analysis_groups=model.A,
        reference_groups=model.G-model.A,active_parameters=target.d,model=description(cfg),
        sampler='Full-metric MALA + frozen Student-t independence MH when same-target pilot supplied',scientific_model_changed=cfg.get('individual_increment_correlation')!='independent',reference_model=model.reference_model,profile_parameters=2*model.process_knots,profile_knots_per_role=model.process_knots))
    return samples
