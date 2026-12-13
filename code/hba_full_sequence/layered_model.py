# -*- coding: utf-8 -*-
"""V5.7 exact Gaussian collapse with role-specific noise and reference repeats."""
from pathlib import Path
import time,json
import numpy as np
from scipy.linalg import cho_factor,cho_solve,block_diag
from scipy.optimize import minimize
import common as io
from sampler_primitives import backend,scalar_slice,numeric_hessian,regularize_covariance,elliptical_direction

NAMES=['individual_process_base_variance','original_domain_noise_variance','shared_process_variance','velocity_process_variance','added_domain_noise_variance','added_individual_process_base_variance']

class MarginalModel:
    def __init__(self,records,times,layout,cfg):
        self.P=6;self.cfg=cfg;self.times=np.asarray(times,float);self.F=len(times);self.layout=layout
        self.reference_model=cfg.get('reference_model','constant')
        if self.reference_model not in ('constant','random_walk'):
            raise ValueError('reference_model must be constant or random_walk.')
        self.kind=np.array(layout['kind'],int);self.G=len(self.kind);self.A=int(layout['analysis_groups'])
        self.log_initial_sd=np.log(cfg['prior_initial_velocity_sd']);self.clock_unit=float(np.median(np.diff(times)))
        self.tau=(self.times-self.times[0])/self.clock_unit;self.rw=np.minimum(self.tau[:,None],self.tau[None,:]);self.B=np.eye(self.F)[:,1:]
        Z=np.maximum(self.tau[:,None]-self.tau[1:][None,:],0)*np.sqrt(np.diff(self.tau))[None,:];self.vcov=Z@Z.T
        self.process_knots=int(cfg.get('process_time_knots',3))
        self.process_increment_sd=float(cfg.get('process_log_increment_sd',.7))
        if self.process_knots<1 or self.process_knots>6 or self.process_increment_sd<=0:
            raise ValueError('Use 1..6 process knots and positive log-increment prior SD.')
        train=np.asarray(cfg.get('training_mask',np.ones(self.F,bool)),bool)
        if train.shape!=(self.F,) or train.sum()<4:raise ValueError('Invalid training time design.')
        self.profile_training_end=int(np.flatnonzero(train)[-1])
        end=self.tau[self.profile_training_end]
        if not end>0:raise ValueError('Need positive training time extent.')
        midpoint=.5*(self.tau[:-1]+self.tau[1:])
        self.profile_anchors=np.linspace(0,end,self.process_knots+1)
        u=np.clip(midpoint,0,end)
        self.profile_H=np.column_stack([np.interp(u,self.profile_anchors,np.eye(self.process_knots+1)[j]) for j in range(1,self.process_knots+1)])
        self.process_loading=np.tri(self.F,self.F-1,k=-1)
        self.increment_correlation=cfg.get('individual_increment_correlation','exponential')
        if self.increment_correlation not in ('independent','exponential'):
            raise ValueError('Unknown individual increment correlation.')
        self.midpoint_distance=np.abs(midpoint[:,None]-midpoint[None,:])
        self.length_offset=1+2*self.process_knots
        self.global_mean=np.r_[np.log(cfg['prior_initial_velocity_sd']),np.zeros(2*self.process_knots)]
        self.global_sd=np.r_[cfg.get('initial_velocity_log_sd_prior_sd',1.5),np.full(2*self.process_knots,self.process_increment_sd)]
        if self.increment_correlation=='exponential':
            ell=cfg.get('prior_increment_correlation_length',2.)
            ell_sd=cfg.get('increment_log_length_prior_sd',1.5)
            if not np.isfinite([ell,ell_sd]).all() or min(ell,ell_sd)<=0:
                raise ValueError('Positive correlation length and log prior SD required.')
            self.global_mean=np.r_[self.global_mean,np.full(2,np.log(ell))]
            self.global_sd=np.r_[self.global_sd,np.full(2,ell_sd)]
        self.set_globals(self.global_mean)
        self._profile_cache_key=None;self._profile_cache_cov=None
        self.records=[[] for _ in range(self.G)];self.active=np.zeros((self.G,self.P),bool)
        powers=np.left_shift(np.uint64(1),np.arange(self.F,dtype='uint64'))
        for row in records:
            r=dict(row);r['idx']=np.flatnonzero((np.uint64(r['pattern'])&powers)!=0);g=int(r['group']);self.records[g].append(r)
        self.mu=np.tile(np.log(np.array([cfg['prior_individual_step_sd'],cfg['prior_observation_sd'],cfg['prior_shared_step_sd'],cfg['prior_velocity_step_sd'],cfg['prior_added_observation_sd'],cfg['prior_individual_step_sd']])**2),(self.G,1))
        for g in range(self.G):
            if not self.records[g]:continue
            if self.kind[g]:
                self.active[g,[1,2]]=True;self.mu[g,1]=np.log(cfg['prior_reference_observation_sd']**2);self.mu[g,2]=np.log(cfg['prior_reference_shared_sd']**2)
                if self.reference_model=='random_walk':
                    scale=cfg['prior_reference_individual_step_sd']
                    if not np.isfinite(scale) or scale<=0:raise ValueError('Positive reference individual step SD required.')
                    self.active[g,0]=True;self.mu[g,0]=np.log(scale**2)
            else:
                self.active[g,[0,2,3]]=True
                if 'role_support' in layout:
                    self.active[g,1]=bool(layout['role_support'][g][0]);self.active[g,4]=bool(layout['role_support'][g][1]);self.active[g,5]=self.active[g,4]
                for row in self.records[g]:
                    if len(row['idx']):
                        nr=row['noise'][row['idx']];self.active[g,1]|=bool((nr==0).any());self.active[g,4]|=bool((nr==1).any());self.active[g,5]|=bool((nr==1).any())
                # A prior-only group still requires uncertainty in its potential prediction noise.
                if not self.active[g,[1,4]].any():self.active[g,1]=True
        # Proper graph Gaussian fields, with weak same-tile role contrasts.
        P=np.zeros((self.G*self.P,self.G*self.P));adj=np.asarray(layout['adjacency'],float);sd=cfg['log_variance_prior_sd']
        for j in range(self.P):
            ids=np.flatnonzero(self.active[:,j]);a=adj[np.ix_(ids,ids)];Q=np.eye(len(ids))+cfg['spatial_prior_strength']*(np.diag(a.sum(1))-a)
            inds=ids*self.P+j;P[np.ix_(inds,inds)]+=Q/(sd*sd)
        contrast=1/cfg['noise_role_log_variance_sd']**2
        edges=[]
        for g in range(self.A):
            if self.active[g,1] and self.active[g,4]:edges.append((g*self.P+1,g*self.P+4))
        for k,parent in enumerate(layout['reference_parent_groups']):
            g=self.A+k
            if self.active[parent,1] and self.active[g,1]:edges.append((parent*self.P+1,g*self.P+1))
        for a,b in edges:P[a,a]+=contrast;P[b,b]+=contrast;P[a,b]-=contrast;P[b,a]-=contrast
        self.prior_precision=P;self.flat_active=np.flatnonzero(self.active.ravel());self.local=[]
        for g in range(self.G):
            ids=np.flatnonzero(self.active[g]);flat=g*self.P+ids
            cov=np.linalg.inv(P[np.ix_(flat,flat)]) if len(ids) else np.zeros((0,0))
            self.local.append((ids,flat,cov,np.linalg.cholesky(cov) if len(ids) else cov))
        from noise_calibration import load
        self.calibration=load(cfg,self.active,self.kind)
        self.batches=[]
        for rows in self.records:
            bins={}
            for r in rows:
                if len(r['idx']):bins.setdefault(len(r['idx']),[]).append(r)
            batch=[]
            for L,rr in bins.items():
                idx=np.array([r['idx'] for r in rr]);n=np.array([r['n'] for r in rr],float)
                m=np.array([r['mean'][i] for r,i in zip(rr,idx)])
                S=np.array([r['scatter'][np.ix_(i,i)] for r,i in zip(rr,idx)])
                noise=np.array([r['noise'][i] for r,i in zip(rr,idx)])
                batch.append((idx,n,m,S,noise))
            self.batches.append(batch)

    def set_globals(self,value):
        value=np.asarray(value,float)
        if value.shape!=self.global_mean.shape or not np.isfinite(value).all():raise ValueError('Invalid role-process global vector.')
        self.log_initial_sd=float(value[0]);self.process_increments=value[1:].copy()
    def global_values(self,eta=None):
        if eta is not None and len(eta)>=self.P+len(self.global_mean):return np.asarray(eta[self.P:],float)
        return np.r_[self.log_initial_sd,self.process_increments]
    def global_names(self):
        names=['log_initial_velocity_sd']+[role+'_process_log_variance_increment_'+str(j+1) for role in ['original','added'] for j in range(self.process_knots)]
        if self.increment_correlation=='exponential':names += [role+'_log_increment_correlation_length' for role in ['original','added']]
        return names
    def process_log_multiplier(self,eta=None,role=0):
        increment=self.global_values(eta)[1+role*self.process_knots:1+(role+1)*self.process_knots]
        return self.profile_H@np.cumsum(increment)
    def process_rw(self,eta=None,role=0):
        glob=self.global_values(eta);increment=glob[1+role*self.process_knots:1+(role+1)*self.process_knots]
        key=(role,*increment,*glob[self.length_offset:])
        if self._profile_cache_key!=key:
            increment_cov=self.increment_covariance(eta,role)
            self._profile_cache_cov=self.process_loading@increment_cov@self.process_loading.T;self._profile_cache_key=key
        return self._profile_cache_cov
    def increment_covariance(self,eta=None,role=0):
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            w=np.diff(self.tau)*np.exp(self.process_log_multiplier(eta,role))
            if self.increment_correlation=='independent':return np.diag(w)
            ell=np.exp(self.global_values(eta)[self.length_offset+role])
            return np.sqrt(w[:,None]*w[None,:])*np.exp(-self.midpoint_distance/ell)
    def process_derivatives(self,eta,role):
        W=self.increment_covariance(eta,role);L=self.process_loading
        df=self.profile_H@np.tril(np.ones((self.process_knots,self.process_knots)))
        result=[]
        for j in range(self.process_knots):
            dW=.5*W*(df[:,j,None]+df[None,:,j])
            result.append((self.P+1+role*self.process_knots+j,L@dW@L.T))
        if self.increment_correlation=='exponential':
            ell=np.exp(self.global_values(eta)[self.length_offset+role])
            result.append((self.P+self.length_offset+role,L@(W*self.midpoint_distance/ell)@L.T))
        return result
    def individual_covariance(self,eta,g,role=0):
        if self.kind[g]:
            K=np.full((self.F,self.F),self.cfg['reference_level_sd']**2)
            if not self.constant_reference(g):K+=np.exp(eta[0])*self.rw
            return K
        velocity=self.global_values(eta)[0]
        return (self.cfg['initial_level_sd']**2*np.ones((self.F,self.F))+np.exp(eta[5] if role else eta[0])*self.process_rw(eta,role)
            +np.exp(2*velocity)*np.outer(self.tau,self.tau)+np.exp(eta[3])*self.vcov)
    def covariance_for_roles(self,details,roles):
        roles=np.asarray(roles)
        if roles.size and np.any(roles!=roles.flat[0]):raise ValueError('Fixed-coordinate role changed within a path; rebuild geometry.')
        return details[4]['role_covariances'].get(int(roles.flat[0]) if roles.size else 0,details[1])

    def level_mean(self,g):return self.cfg['reference_level_mean'] if self.kind[g] else self.cfg['initial_level_mean']
    def constant_reference(self,g):return bool(self.kind[g]) and self.reference_model=='constant'
    def parameter_name(self,g,j):
        if self.kind[g]:
            return {0:'reference_individual_process_variance',1:'reference_noise_variance',2:'reference_shared_variance'}[j]
        return NAMES[j]
    def noise(self,eta,g,roles):
        return np.full(len(roles),np.exp(eta[1])) if self.kind[g] else np.exp(np.where(np.asarray(roles)==1,eta[4],eta[1]))
    def conditional_prior(self,x,g):
        ids,flat,cov,L=self.local[g];delta=(x-self.mu).ravel().copy();delta[flat]=0.
        m=self.mu[g,ids]-cov@(self.prior_precision[flat]@delta)
        return m,cov,L
    def local_log_prior(self,value,x,g):
        ids,flat,cov,L=self.local[g];m,_,_=self.conditional_prior(x,g);z=np.linalg.solve(L,value[ids]-m)
        return -.5*float(z@z)
    def group_likelihood(self,eta,g,details=False):
        try:
            active=eta[np.flatnonzero(self.active[g])]
            if not np.isfinite(active).all() or np.max(np.abs(active),initial=0)>700:return -np.inf
            covs={role:self.individual_covariance(eta,g,role) for role in ([0] if self.kind[g] else [0,1])};K=covs[0]
            Kh=np.exp(eta[2])*self.rw[1:,1:];ch=cho_factor(Kh,lower=True,check_finite=False)
            precision=cho_solve(ch,np.eye(self.F-1),check_finite=False);b=np.zeros(self.F-1);total=0.
            for idx,n,mean,scatter,roles in self.batches[g]:
                L=idx.shape[1];noise=np.exp(eta[1])*np.ones(idx.shape) if self.kind[g] else np.exp(np.where(roles==1,eta[4],eta[1]))
                if np.any(roles!=roles[:,0,None]):raise ValueError('Roles must remain fixed within each coordinate path.')
                ks=np.stack([covs.get(int(role),K) for role in roles[:,0]])
                C=ks[np.arange(len(idx))[:,None,None],idx[:,:,None],idx[:,None,:]]+np.eye(L)[None]*noise[:,None,:]
                chol=np.linalg.cholesky(C);inv=np.linalg.solve(C,np.broadcast_to(np.eye(L),C.shape));mu=mean-self.level_mean(g)
                v=np.einsum('bij,bj->bi',inv,mu)
                total+=np.sum(n*(2*np.log(np.diagonal(chol,axis1=-2,axis2=-1)).sum(1)+np.sum(mu*v,1)+L*np.log(2*np.pi)))+np.sum(inv*np.swapaxes(scatter,-1,-2))
                ri=np.broadcast_to(idx[:,:,None]-1,inv.shape);ci=np.broadcast_to(idx[:,None,:]-1,inv.shape);valid=(ri>=0)&(ci>=0)
                np.add.at(precision,(ri[valid],ci[valid]),(n[:,None,None]*inv)[valid]);valid=idx>0;np.add.at(b,idx[valid]-1,(n[:,None]*v)[valid])
            hp=cho_factor(precision,lower=True,check_finite=False);mh=cho_solve(hp,b,check_finite=False)
            total+=2*np.log(np.diag(ch[0])).sum()+2*np.log(np.diag(hp[0])).sum()-b@mh
            from noise_calibration import log_likelihood
            value=-.5*float(total)+log_likelihood(self.calibration[g],eta)
            if details:return value,K,mh,cho_solve(hp,np.eye(self.F-1),check_finite=False),{'role_covariances':covs}
            return value
        except (np.linalg.LinAlgError,ValueError,FloatingPointError):
            if details:raise
            return -np.inf

def _hessian(fun,x):
    """Raw finite Hessian for proposal geometry only; no prior/model modification."""
    n=len(x);H=np.empty((n,n));step=.001;f=fun(x)
    for i in range(n):
        a=np.zeros(n);a[i]=step
        H[i,i]=(fun(x+a)-2*f+fun(x-a))/(step*step)
        for j in range(i):
            b=np.zeros(n);b[j]=step
            H[i,j]=H[j,i]=(fun(x+a+b)-fun(x+a-b)-fun(x-a+b)+fun(x-a-b))/(4*step*step)
    return (H+H.T)*.5


def diagnostics(samples,cfg,out,model):
    az=backend();rows=[]
    def check(group,name,a):
        for scope,z in [('full',a),('last_half',a[:,a.shape[1]//2:])]:
            rh=float(az.rhat(z,method='rank'));b=float(az.ess(z,method='bulk'));t=float(az.ess(z,method='tail'))
            rows.append(dict(group=group,parameter=name,scope=scope,rhat=rh,ess_bulk=b,ess_tail=t,
                passed=bool(np.isfinite([rh,b,t]).all() and rh<=cfg['max_rhat'] and min(b,t)>=cfg['min_ess'])))
    for g,j in zip(*np.where(model.active)):check(int(g),model.parameter_name(g,j),samples[:,:,g,j])
    globals_=samples[:,:,0,model.P:]
    if not np.array_equal(samples[:,:,:,model.P:],np.broadcast_to(globals_[:,:,None,:],samples[:,:,:,model.P:].shape)):raise ValueError('Global parameters not shared.')
    names=model.global_names()
    for j,name in enumerate(names):check('global',name,globals_[:,:,j])
    for role,column in [(0,0),(1,5)]:
        increments=globals_[:,:,1+role*model.process_knots:1+(role+1)*model.process_knots]
        logprofile=np.einsum('fj,cdj->cdf',model.profile_H,np.cumsum(increments,axis=-1))
        for g in range(model.A):
            if not model.active[g,column]:continue
            for t in range(model.F-1):check(int(g),('original' if role==0 else 'added')+'_derived_interval_%02d_log_individual_variance'%(t+1),samples[:,:,g,column]+logprofile[:,:,t])
    io.write_csv(out/'diagnostic_parameters.csv',rows)
    d=dict(passed=all(r['passed'] for r in rows),max_rhat=max(r['rhat'] for r in rows),min_ess_bulk=min(r['ess_bulk'] for r in rows),
        min_ess_tail=min(r['ess_tail'] for r in rows),failed_checks=sum(not r['passed'] for r in rows),
        limits=dict(max_rhat=cfg['max_rhat'],min_ess=cfg['min_ess']),primitive_parameters=int(model.active.sum())+len(model.global_mean),
        scope='All primitive parameters AND every analysis group/time derived individual process variance; full and last-half.',
        note='Neighboring derived checks are dependent. PASS does not establish model adequacy or physical ice identity.')
    io.write_json(out/'mcmc_diagnostics.json',d);return d


def fit(model,cfg,out):
    from stable_sampler import fit as full_metric_fit
    return full_metric_fit(model,cfg,out)
