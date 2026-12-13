# -*- coding: utf-8 -*-
"""Reproducible truth-based benchmark of ONE model: current V5.9 candidate Gaussian collapse.

No baseline classifier, alternate model, threshold tuning, chain deletion, or SBC
claim. Stress data are deliberately outside the stochastic model. Exact Gaussian
mixture marginal intervals, latent vs observation metrics kept separate. Geometry
uses shared-path joint draws and exactly the same operational extraction routine.
"""
from pathlib import Path
import time, warnings, zipfile, csv, json
import numpy as np
from scipy.special import logsumexp, expit
from scipy.ndimage import gaussian_filter
import tifffile
import common as io
from release_meta import description,source_hashes
from base_defaults import SETTINGS as BASE
from settings import SETTINGS, MCMC
from workflow import NEW_DEFAULTS
from layered_dataset import build
from layered_model import MarginalModel, diagnostics
from stable_sampler import fit
from conditioning import factors
from joint_states import root_psd, selection, draw
from validation import mixture_quantiles

KERNELS=['layered_model.py','exact_gradient.py','stable_sampler.py','conditioning.py','fronts.py']
SCENARIOS={'model_consistent','missing_observations','retreating_texture_stress'}
TASKS={'fit','interpolation','forecast'}

def resolved(settings):
    b=dict(settings)
    if b['profile']=='quick':
        b.update(frames=12,height=24,width=20,chains=4,warmup=500,draws=1000,parameter_draws=64,pixel_chunk=64)
    elif b['profile']!='standard':raise ValueError('Unknown benchmark profile.')
    if b['frames']<8 or b['frames']>63 or b['height']<24 or b['width']<12:raise ValueError('Benchmark size out of bounds.')
    if b['chains']<4 or b['draws']<1000 or b['warmup']<500:raise ValueError('Use 4 chains and adequate software-check length; gates stay unchanged.')
    if b['max_rhat']>1.01 or b['min_ess']<100:raise ValueError('Do not relax the existing diagnostic gates.')
    if len(set(b['seeds']))!=len(b['seeds']) or not b['seeds']:raise ValueError('Seeds must be nonempty and unique.')
    if len({tuple(j) for j in b['jobs']})!=len(b['jobs']):raise ValueError('Duplicate benchmark jobs.')
    for scenario,task in b['jobs']:
        if scenario not in SCENARIOS or task not in TASKS:raise ValueError('Unknown scenario/task.')
    return b

def model_cfg(b,train,seed):
    cfg=dict(BASE);cfg.update(NEW_DEFAULTS);cfg.update(MCMC)
    cfg.update(portable_posterior='',sampler_initialization_posterior='',warm_start_posterior='',
        noise_calibration_file='',noise_calibration_sha256='',sampler_pilot_dir='',require_sampling_pass=False,
        individual_increment_correlation=b.get('individual_increment_correlation',MCMC['individual_increment_correlation']),
        training_mask=train.tolist(),trajectory_design='fixed_coordinate_full_calendar',
        chains=b['chains'],warmup=b['warmup'],draws=b['draws'],seed=seed+101,
        max_rhat=b['max_rhat'],min_ess=b['min_ess'],checkpoint_every=250)
    return cfg

def training_mask(F,task):
    a=np.ones(F,bool)
    if task=='forecast':a[max(4,int(F*.75)):]=False
    elif task=='interpolation':a[np.unique(np.clip(np.rint(np.array([.25,.5,.75])*(F-1)).astype(int),1,F-2))]=False
    return a

def geometry(b,out):
    H,W=b['height'],b['width'];yy,xx=np.indices((H,W));yy=yy.ravel();xx=xx.ravel()
    report=np.zeros((H,W),bool);report[H//3:]=True
    band=np.zeros((H,W),bool);band[:max(4,H//10)]=True
    search=np.ones((H,W),bool);gid=(xx>=W//2).astype(int);adj=np.array([[0,1],[1,0]],float)
    for name,mask in [('report',report),('band',band),('search',search)]:tifffile.imwrite(out/(name+'.tif'),mask.astype('uint8'))
    ss=dict(SETTINGS,report_roi_mask=str(out/'report.tif'),surface_background_band_path=str(out/'band.tif'),
        surface_search_roi_path=str(out/'search.tif'),front_smoothing_sigma_pixels=.6,
        front_min_material_run_pixels=2,surface_exclusion_pixels=1,
        surface_background_x_sigma_pixels=1.,surface_background_max_mad=.08,
        normal_ray_radius_pixels=8,normal_ray_step_pixels=.25,front_max_step_pixels=8.,
        min_valid_front_draws=32,min_front_existence_probability=.9)
    return yy,xx,gid,adj,report,band,ss

def truth_data(b,scenario,out,seed,task):
    """Fixed-parameter model recovery (not prior SBC), or explicit misspecification."""
    rng=np.random.default_rng(seed);F=b['frames'];H,W=b['height'],b['width']
    yy,xx,gid,adj,report,band,ss=geometry(b,out);N=len(yy)
    times=np.r_[0,np.cumsum(np.where(np.arange(F-1)%2,38.,37.))]
    parent=np.unique(gid[band[yy,xx]]);A=len(adj);G=A+len(parent)
    groups=gid.copy()
    for k,p in enumerate(parent):groups[(gid==p)&band[yy,xx]]=A+k
    roles=(~report[yy,xx]).astype('uint8');roles[band[yy,xx]]=0
    layout=dict(kind=[0]*A+[1]*len(parent),analysis_groups=A,reference_parent_groups=parent.tolist(),
        adjacency=np.block([[adj,np.zeros((A,len(parent)))],[np.zeros((len(parent),A)),adj[np.ix_(parent,parent)]]]).tolist(),
        role_support=[[True,True]]*A+[[True,False]]*len(parent))
    generation_train=training_mask(F,task);cfg=model_cfg(b,generation_train,seed)
    generator=MarginalModel([],times,layout,cfg)
    eta=np.c_[generator.mu,np.tile(generator.global_mean,(G,1))]
    # Truth values fixed BEFORE simulation; profile anchors use the declared training schedule.
    eta[:,generator.P]=np.log(.015)
    eta[:,generator.P+1:generator.P+1+2*generator.process_knots]=np.tile([.2,-.15,.1,-.1,.25,-.1],(G,1))
    state=np.empty((F,N));noise=np.empty((F,N))
    for g in range(G):
        h=root_psd(np.exp(eta[g,2])*generator.rw)@rng.normal(size=F)
        for role in [0,1]:
            ids=np.flatnonzero((groups==g)&(roles==role))
            if not len(ids):continue
            K=generator.individual_covariance(eta[g],g,role)
            state[:,ids]=generator.level_mean(g)+root_psd(K)@rng.normal(size=(F,len(ids)))+h[:,None]
            noise[:,ids]=np.sqrt(generator.noise(eta[g],g,np.full(F,role)))[:,None]
    if scenario=='retreating_texture_stress':
        # Smooth retreated support + advected texture; no physical composition label.
        texture=gaussian_filter(rng.normal(size=(H,W)),1.)
        texture=texture/max(float(texture.std()),1e-8)
        for t in range(F):
            front=H*.34+H*.18*t/(F-1)+.6*np.sin(xx*.3)
            shifted=np.roll(texture,t//3,axis=0).ravel()
            state[t]=.04+.006*np.sin(t*.4)+expit((yy-front)/.8)*(.75+.07*shifted)
        noise[:]=.02
    observed=state+noise*rng.normal(size=state.shape)
    if scenario=='missing_observations':
        observed[rng.uniform(size=observed.shape)<.12]=np.nan
        observed[0,roles==1]=np.nan  # formerly exposed role/hidden-index bug
        observed[:,np.flatnonzero((groups==0)&(roles==1))[0]]=np.nan
    io.atomic_npz(out/'truth.npz',state=state,observations=observed,eta=eta,times=times,yy=yy,xx=xx,groups=groups,roles=roles)
    io.write_json(out/'truth_scope.json',dict(scenario=scenario,seed=seed,spatial_shape=[H,W],frames=F,
        parameter_truth_defined=scenario!='retreating_texture_stress',prior_rank_SBC=False,
        truth='Fixed-parameter sample from current likelihood, including one shared h per group' if scenario!='retreating_texture_stress' else 'Deliberately out-of-model retreat + moving texture; no variance-parameter ground truth',
        geometry='The same fixed search/reference masks and operational thresholds apply to truth and estimates; no ice or 3D interface truth.'))
    return observed,state,eta,times,yy,xx,gid,adj,report,band,ss

def evaluate(model,samples,raw,truth,train,out,b,roles,reference):
    """Exact pointwise posterior mixture intervals; not simultaneous field bands."""
    F,N=truth.shape;chosen=selection(samples,b['parameter_draws']);idx=np.arange(F)
    result={key:np.full((F,N),np.nan,'float32') for key in ['mean','state_lo','state_hi','observation_lo','observation_hi','lpd']}
    for g in range(model.G):
        print('[BENCHMARK INTERVALS] group %d/%d'%(g+1,model.G),flush=True)
        details=[model.group_likelihood(samples[c,d,g],g,True) for c,d in chosen]
        for path in sorted((out/'segments').glob('end_*_g_%03d_*.npz'%g)):
            with np.load(path,allow_pickle=False) as z:Y=z['values'].astype(float);ids=z['pixels'][:,0];obs=z['observed_indices'];nr=z['noise_roles']
            ff=[factors(model,samples[c,d,g],g,detail,idx,obs,nr) for (c,d),detail in zip(chosen,details)]
            gain=np.array([v[0] for v in ff]);offset=np.array([v[1] for v in ff])
            latent=np.maximum(np.array([np.diag(v[4]) for v in ff]),1e-15)
            predictive=latent+np.array([v[5] for v in ff])
            for a in range(0,len(ids),b['pixel_chunk']):
                pixels=ids[a:a+b['pixel_chunk']]
                means=np.einsum('nl,dfl->dnf',Y[a:a+len(pixels)][:,obs],gain)+offset[:,None,:]
                lo,hi=mixture_quantiles(means,latent);ol,oh=mixture_quantiles(means,predictive)
                actual=raw[:,pixels].T
                lp=logsumexp(-.5*((actual[None]-means)**2/predictive[:,None,:]+np.log(2*np.pi*predictive[:,None,:])),axis=0)-np.log(len(chosen))
                for key,val in [('mean',means.mean(0)),('state_lo',lo),('state_hi',hi),('observation_lo',ol),('observation_hi',oh),('lpd',lp)]:result[key][:,pixels]=val.T
            print('[BENCHMARK INTERVALS] group %d segment %s done'%(g+1,path.name),flush=True)
    io.atomic_npz(out/'posterior_fields.npz',**result)
    rows=[]
    for name,domain in [('analysis_original',(roles==0)&~reference),('analysis_added',(roles==1)&~reference),('reference',reference)]:
        for t in range(F):
            mu=result['mean'][t,domain];target=truth[t,domain];lo=result['state_lo'][t,domain];hi=result['state_hi'][t,domain]
            actual=raw[t,domain];ok=np.isfinite(actual);ol=result['observation_lo'][t,domain];oh=result['observation_hi'][t,domain]
            rows.append(dict(domain=name,frame=t+1,split='training' if train[t] else 'hidden',pixels=int(domain.sum()),
                latent_MAE=np.mean(np.abs(mu-target)),latent_RMSE=np.sqrt(np.mean((mu-target)**2)),
                latent_pointwise_95_coverage=np.mean((target>=lo)&(target<=hi)),latent_mean_interval_width=np.mean(hi-lo),
                observed_pixels=int(ok.sum()),observation_RMSE=np.sqrt(np.mean((mu[ok]-actual[ok])**2)) if ok.any() else None,
                observation_95_coverage=np.mean((actual[ok]>=ol[ok])&(actual[ok]<=oh[ok])) if ok.any() else None,
                observation_mean_interval_width=np.mean(oh[ok]-ol[ok]) if ok.any() else None,
                observation_mean_log_predictive_density=np.mean(result['lpd'][t,domain][ok]) if ok.any() else None))
    io.write_csv(out/'state_and_prediction_metrics.csv',rows)
    return result,rows

def parameter_recovery(model,samples,eta,out,defined):
    if not defined:
        io.write_json(out/'parameter_truth_scope.json',dict(defined=False,reason='Stress generator is not the fitted stochastic model.'))
        return
    rows=[]
    for g,j in zip(*np.where(model.active)):
        a=samples[:,:,g,j];q=np.quantile(a,[.025,.5,.975]);v=eta[g,j]
        rows.append(dict(group=int(g),name=model.parameter_name(g,j),truth=v,q025=q[0],median=q[1],q975=q[2],covered=bool(q[0]<=v<=q[2]),scale='natural log variance'))
    for j,name in enumerate(model.global_names()):
        q=np.quantile(samples[:,:,0,model.P+j],[.025,.5,.975]);v=eta[0,model.P+j]
        rows.append(dict(group='global',name=name,truth=v,q025=q[0],median=q[1],q975=q[2],covered=bool(q[0]<=v<=q[2]),scale='log SD or log variance increment; see name'))
    io.write_csv(out/'parameter_truth_intervals.csv',rows)

def noise_recovery(model,samples,eta,out,scenario):
    rows=[]
    for g in range(model.G):
        for role,j in [('reference',1)] if model.kind[g] else [('original',1),('added',4)]:
            if not model.active[g,j]:continue
            q=np.quantile(np.exp(.5*samples[:,:,g,j]),[.025,.5,.975])
            actual=.02 if scenario=='retreating_texture_stress' else np.exp(.5*eta[g,j])
            rows.append(dict(group=g,role=role,known_noise_sd=actual,q025=q[0],median=q[1],q975=q[2],
                covered=bool(q[0]<=actual<=q[2]),relative_median_bias=q[1]/actual-1,
                scope='Known simulator noise used ONLY for scoring; never passed as calibration.'))
    io.write_csv(out/'noise_recovery.csv',rows)

def geometry_metrics(model,samples,truth,yy,xx,shape,times,ss,out,b):
    from fronts import analyze
    gt=analyze(truth,yy,xx,shape,times,ss)
    folder=out/'geometry_joint';folder.mkdir(exist_ok=True);values={}
    names=['surface','internal','width','surface_speed','internal_speed']
    for j,(c,d) in enumerate(selection(samples,b['parameter_draws'])):
        state,replicate=draw(model,samples[c,d],out/'segments',truth.shape,folder,7931+j)
        v=analyze(state,yy,xx,shape,times,ss)
        for name in names:values.setdefault(name,[]).append(v[name])
        state._mmap.close();replicate._mmap.close()
        if (j+1)%16==0:print('[BENCHMARK GEOMETRY] joint draw %d/%d'%(j+1,len(selection(samples,b['parameter_draws']))),flush=True)
    for name in ['temporary_state.npy','temporary_replicate.npy']:(folder/name).unlink(missing_ok=True)
    rows=[];save={}
    for name in names:
        a=np.asarray(values[name]);valid=np.isfinite(a);exist=valid.mean(0);n=valid.sum(0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);q=np.nanquantile(a,[.025,.5,.975],axis=0)
        defined=(exist>=ss['min_front_existence_probability'])&(n>=ss['min_valid_front_draws'])
        truth_valid=np.isfinite(gt[name]);good=defined&truth_valid
        save[name+'_truth']=gt[name];save[name+'_q025']=q[0];save[name+'_median']=q[1];save[name+'_q975']=q[2];save[name+'_existence']=exist
        diff=q[1][good]-gt[name][good]
        rows.append(dict(quantity=name,unit='pixels' if name in ['surface','internal'] else 'mm/s' if 'speed' in name else 'mm',
            truth_defined_locations=int(truth_valid.sum()),posterior_reportable_locations=int(defined.sum()),
            jointly_defined_locations=int(good.sum()),definition_recall_on_truth=float(good.sum()/truth_valid.sum()) if truth_valid.any() else None,
            defined_where_truth_undefined=int((defined&~truth_valid).sum()),
            MAE=np.mean(np.abs(diff)) if len(diff) else None,RMSE=np.sqrt(np.mean(diff**2)) if len(diff) else None,
            conditional_95_coverage=np.mean((gt[name][good]>=q[0][good])&(gt[name][good]<=q[2][good])) if good.any() else None,
            scope='Conditional on both operational definitions; missing locations remain missing. No physical interface identity.'))
    io.write_csv(out/'geometry_metrics.csv',rows);io.atomic_npz(out/'geometry_truth_and_posterior.npz',**save)
    # Show how much definition is actually supported; never silently hide failures.
    return rows

def plot_job(out,truth,result,rows,train,shape,diag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    F=len(truth);take=[r for r in rows if r['domain']=='analysis_original'];frames=np.arange(1,F+1)
    fig,ax=plt.subplots(1,2,figsize=(10,3.8),constrained_layout=True)
    ax[0].plot(frames,[r['latent_RMSE'] for r in take],'o-',label='Latent-state RMSE')
    ax[1].plot(frames,[r['latent_pointwise_95_coverage'] for r in take],'o-',label='Latent-state interval')
    ax[1].plot(frames,[r['observation_95_coverage'] for r in take],'.-',label='Observation interval')
    ax[1].axhline(.95,color='gray',ls='--');ax[1].set_ylim(0,1.05)
    for a in ax:
        for t in np.flatnonzero(~train):a.axvspan(t+.6,t+1.4,color='orange',alpha=.12)
        a.set_xlabel('Frame; orange = hidden');a.legend(fontsize=8)
    ax[0].set_ylabel('Attenuation');ax[1].set_ylabel('Pointwise coverage')
    fig.suptitle('Same-model benchmark | sampling '+('PASS' if diag['passed'] else 'FAIL: exploratory'))
    io.save_figure(fig,out/'benchmark_scores.png',dpi=150);plt.close(fig)
    t=F-1;fig,ax=plt.subplots(1,3,figsize=(10,4),constrained_layout=True)
    for a,v,title in zip(ax,[truth[t],result['mean'][t],result['mean'][t]-truth[t]],['Known latent truth','Posterior mean','Signed error']):
        im=a.imshow(v.reshape(shape),cmap='RdBu_r' if title=='Signed error' else 'viridis');a.set_title(title);a.axis('off');fig.colorbar(im,ax=a,shrink=.75)
    io.save_figure(fig,out/'truth_reconstruction.png',dpi=140);plt.close(fig)

def run(settings):
    b=resolved(settings);root=Path(b['output_dir']).resolve()/b['profile'];root.mkdir(parents=True,exist_ok=True)
    code=source_hashes();code['benchmark_current.py']=io.sha(__file__)
    code.update({n:io.sha(Path(__file__).with_name(n)) for n in KERNELS})
    identity=io.clean(dict(config=b,source_hashes=code));ip=root/'benchmark_identity.json'
    with io.lock(root):
        if ip.exists() and io.read_json(ip)!=identity:raise ValueError('Benchmark code/settings changed; choose a new benchmark output folder.')
        io.write_json(ip,identity);start=time.perf_counter();summary=[]
        for seed in b['seeds']:
            for scenario,task in b['jobs']:
                name='%s_%s_seed%d'%(scenario,task,seed);out=root/name;out.mkdir(exist_ok=True)
                print('[BENCHMARK JOB]',name,'|',description(b),flush=True)
                observed,truth,eta,times,yy,xx,gid,adj,report,band,ss=truth_data(b,scenario,out,seed,task)
                train=training_mask(len(times),task);cfg=model_cfg(b,train,seed);cfg.update(output_dir=str(out),segment_source_dir=str(out/'segments'))
                path=out/'observations.npy'
                if path.exists():
                    old=np.load(path,mmap_mode='r');same=np.array_equal(old,observed.astype('float32'),equal_nan=True);old._mmap.close()
                    if not same:raise ValueError('Saved simulation differs.')
                else:np.save(path,observed.astype('float32'))
                raw=np.load(path,mmap_mode='r');records,layout=build(raw,yy,xx,gid,adj,report,band,out,train,b['pixel_chunk'])
                count=0
                for p in (out/'segments').glob('end_*.npz'):
                    with np.load(p,allow_pickle=False) as z:
                        if np.isfinite(z['values'][:,~train]).any():raise RuntimeError('Hidden-data leakage.')
                        count+=int(np.isfinite(z['values']).sum())
                if count!=sum(int(np.isfinite(raw[t]).sum()) for t in np.flatnonzero(train)):raise RuntimeError('Observation count mismatch.')
                io.write_json(out/'training_audit.json',dict(every_training_observation_once=True,hidden_values_in_shards=False,
                    training_observations=count,training_frames=(np.flatnonzero(train)+1).tolist(),hidden_frames=(np.flatnonzero(~train)+1).tolist(),
                    geometry='Independent predeclared synthetic masks; no truth-based threshold optimization.'))
                model=MarginalModel(records,times,layout,cfg);samples=fit(model,cfg,out/'model')
                io.atomic_npz(out/'model/posterior_parameters.npz',log_variances=samples,active_parameters=model.active,layer_kind=model.kind)
                diag=diagnostics(samples,cfg,out/'model',model)
                from increment_check import write_check
                write_check(model,samples,out/'model')
                print('[BENCHMARK PPC] starting',flush=True)
                from statistics_ppc import write as ppc
                ppc(model,samples,out/'model',b['parameter_draws'])
                print('[BENCHMARK PPC] done; starting state intervals',flush=True)
                result,rows=evaluate(model,samples,raw,truth,train,out,b,(~report[yy,xx]).astype('uint8'),band[yy,xx])
                parameter_recovery(model,samples,eta,out,scenario!='retreating_texture_stress')
                noise_recovery(model,samples,eta,out,scenario)
                if b['run_geometry'] and scenario=='retreating_texture_stress':geometry_metrics(model,samples,truth,yy,xx,(b['height'],b['width']),times,ss,out,b)
                plot_job(out,truth,result,rows,train,(b['height'],b['width']),diag)
                main=[r for r in rows if r['domain']=='analysis_original' and (r['split']=='hidden' or task=='fit')]
                item=dict(job=name,scenario=scenario,task=task,seed=seed,sampling_passed=diag['passed'],max_rhat=diag['max_rhat'],
                    min_ess_bulk=diag['min_ess_bulk'],min_ess_tail=diag['min_ess_tail'],
                    mean_frame_latent_RMSE=np.mean([r['latent_RMSE'] for r in main]),
                    mean_frame_latent_95_coverage=np.mean([r['latent_pointwise_95_coverage'] for r in main]),
                    mean_frame_observation_95_coverage=np.mean([r['observation_95_coverage'] for r in main]),
                    score_domain='Original analysis role; hidden frames only for prediction tasks',exploratory=not diag['passed'])
                io.write_json(out/'completed.json',item);summary.append(item);io.write_csv(root/'benchmark_summary.csv',summary)
                raw._mmap.close()
        io.write_json(root/'benchmark_report.json',dict(completed=True,profile=b['profile'],software_check=b['profile']=='quick',
            seconds_this_call=time.perf_counter()-start,jobs=len(summary),seeds=b['seeds'],model=description(b),
            kernels={n:code[n] for n in KERNELS},scientific_gates_unchanged=True,
            all_jobs_sampling_passed=all(v['sampling_passed'] for v in summary),
            actual_real_data_refit=False,formal_prior_SBC=False,
            limitations=['One/few fixed-truth seeds do not establish interval calibration.',
                'Parameter intervals are reported, not required to cover every fixed truth.',
                'Stress data may be poorly represented; retain bad results and undefined geometry.',
                'Synthetic success does not resolve existing real-data PPC mismatch or identify ice.',
                'State and observation coverage are pointwise; geometry intervals condition on definition.']))
        with zipfile.ZipFile(root/'benchmark_review.zip','w',zipfile.ZIP_DEFLATED) as z:
            for p in root.rglob('*'):
                if p.is_file() and p.suffix in ['.csv','.json','.png'] and p.name!='checkpoint.json':z.write(p,str(p.relative_to(root)))
        print('[BENCHMARK DONE]',root/'benchmark_review.zip',flush=True)
        return root
