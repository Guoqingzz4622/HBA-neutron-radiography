# -*- coding: utf-8 -*-
"""Full-domain streamed conditional PPC and selected-frame marginal field moments."""
from pathlib import Path
import numpy as np
import tifffile
import common as io
from conditioning import factors
from joint_states import root_psd,selection


def add_stat(target,a,mask):
    for t in range(a.shape[1]):
        valid=mask&np.isfinite(a[:,t]);v=a[valid,t]
        target[t,0]+=len(v);target[t,1]+=v.sum();target[t,2]+=v@v
        if t:
            both=valid&np.isfinite(a[:,t-1]);d=a[both,t]-a[both,t-1]
            target[t,3]+=len(d);target[t,4]+=d.sum();target[t,5]+=d@d


def stats(s):
    out=np.full((*s.shape[:-1],3),np.nan)
    with np.errstate(divide='ignore',invalid='ignore'):
        m=s[...,1]/s[...,0];out[...,0]=m;out[...,1]=np.sqrt(np.maximum(s[...,2]/s[...,0]-m*m,0))
        d=s[...,4]/s[...,3];out[...,2]=np.sqrt(np.maximum(s[...,5]/s[...,3]-d*d,0))
    return out


def run(model,samples,raw,yy,xx,gid,times,shape,ss,out,diag):
    root=out/'fit_review';root.mkdir(exist_ok=True)
    chosen=selection(samples,ss['review_parameter_draws']);D=len(chosen);F,N=raw.shape
    frames=sorted(set(int(t)-1 for t in ss['review_frames'] if 1<=int(t)<=F))
    if not frames:raise ValueError('No valid review frames.')
    identity=io.clean(dict(posterior_sha256=io.sha(out/'model/posterior_parameters.npz'),chosen=chosen,frames=frames,code=io.sha(__file__),
        conditioning_sha256=io.sha(Path(__file__).with_name('conditioning.py')),seed=ss['joint_seed']))
    marker=root/'identity.json'
    if marker.exists() and io.read_json(marker)!=identity:raise ValueError('Review target changed.')
    io.write_json(marker,identity)
    done=root/'completed.json'
    if done.exists():
        for name,h in io.read_json(done)['hashes'].items():
            if io.sha(root/name)!=h:raise ValueError('Completed review product changed.')
        print('[REVIEW REUSE] completed same-target review; no new sampling',flush=True);return
    report=tifffile.imread(ss['report_roi_mask'])>0;band=tifffile.imread(ss['surface_background_band_path'])>0
    original=report[yy,xx];reference=band[yy,xx]
    names=['expanded_model_domain','original_report_roi','added_analysis','reference_band']
    domains=[np.ones(N,bool),original,(~original)&(~reference),reference]
    observed=np.zeros((4,F,6));repstats=np.zeros((D,4,F,6))
    for a in range(0,N,ss['pixel_chunk']):
        b=min(a+ss['pixel_chunk'],N);Y=np.asarray(raw[:,a:b],float).T
        for k,domain in enumerate(domains):add_stat(observed[k],Y,domain[a:b])
    mean=np.lib.format.open_memmap(root/'review_mean.npy',mode='w+',dtype='float32',shape=(len(frames),N));mean[:]=np.nan
    sd=np.lib.format.open_memmap(root/'review_sd.npy',mode='w+',dtype='float32',shape=mean.shape);sd[:]=np.nan
    shards=Path(model.cfg['segment_source_dir']);Fidx=np.arange(F)
    for g in range(model.G):
        # One marginal mean/variance set per group/draw/pattern; one shared path per group/draw.
        details=[model.group_likelihood(samples[c,d,g],g,True) for c,d in chosen]
        rngs=[np.random.default_rng(ss['joint_seed']+1009*j+1000003*g) for j in range(D)]
        hs=[detail[2]+root_psd(detail[3])@rng.normal(size=F-1) for detail,rng in zip(details,rngs)]
        caches=[{} for _ in chosen]
        for path in sorted(shards.glob('end_*_g_%03d_*.npz'%g)):
            with np.load(path,allow_pickle=False) as z:Y=z['values'].astype(float);pos=z['pixels'][:,0];obs=z['observed_indices'];roles=z['noise_roles']
            key=(tuple(obs),tuple(roles));valid=np.isfinite(Y);m1=np.zeros((len(pos),len(frames)));m2=np.zeros_like(m1)
            for j,((c,d),detail,h,rng,cache) in enumerate(zip(chosen,details,hs,rngs,caches)):
                if key not in cache:
                    gain,offset,P,J,cov,noise=factors(model,samples[c,d,g],g,detail,Fidx,obs,roles)
                    cache[key]=(gain,offset,root_psd(P),J,np.diag(cov),noise)
                gain,offset,L,J,var,noise=cache[key]
                linear=Y[:,obs]@gain.T
                marginal=linear+offset
                m1+=marginal[:,frames];m2+=marginal[:,frames]**2+var[frames]
                offset_h=model.level_mean(g)*(1-gain.sum(1))+J@h
                state=linear+offset_h+rng.normal(size=linear.shape)@L.T
                repeat=state+rng.normal(size=state.shape)*np.sqrt(noise)[None,:];repeat[~valid]=np.nan
                for k,domain in enumerate(domains):add_stat(repstats[j,k],repeat,domain[pos])
            mu=m1/D;variance=np.maximum(m2/D-mu*mu,0)
            for j,t in enumerate(frames):
                good=valid[:,t];mean[j,pos[good]]=mu[good,j];sd[j,pos[good]]=np.sqrt(variance[good,j])
        mean.flush();sd.flush();print('[REVIEW ALL PIXELS] group %d/%d; %d joint PPC draws; no geometry extraction'%(g+1,model.G,D),flush=True)
    observed_stats=stats(observed);replicate=stats(repstats)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);q=np.nanquantile(replicate,[.025,.5,.975],axis=0)
    rows=[]
    for k,domain in enumerate(names):
        for t in range(F):
            for j,name in enumerate(['mean_attenuation','spatial_sd','adjacent_fixed_coordinate_difference_sd']):
                finite=np.isfinite(observed_stats[k,t,j])
                rows.append(dict(domain=domain,frame=t+1,statistic=name,observed=observed_stats[k,t,j],replicate_q025=q[0,k,t,j],
                    replicate_median=q[1,k,t,j],replicate_q975=q[2,k,t,j],inside_95=bool(q[0,k,t,j]<=observed_stats[k,t,j]<=q[2,k,t,j]) if finite else ''))
    io.write_csv(root/'full_domain_PPC.csv',rows)
    io.write_json(root/'PPC_scope.json',dict(domains=names,parameter_and_state_draws=D,all_pixels_used=True,
        statistic_names=['mean_attenuation','spatial_sd','adjacent_fixed_coordinate_difference_sd'],
        observed=observed_stats,replicate_q025=q[0],replicate_median=q[1],replicate_q975=q[2],
        conditional_same_data=True,independent_validation=False,spatial_conditional_independence=True,
        note='Finite joint Monte Carlo intervals with review_draws only; full export uses joint_draws. Parameters and one shared path/group/draw are propagated.'))
    native=root/'native_selected_frames';native.mkdir(exist_ok=True)
    for j,t in enumerate(frames):
        io.write_native(native/('mean_%04d.tif'%(t+1)),mean[j],yy,xx,shape)
        io.write_native(native/('sd_%04d.tif'%(t+1)),sd[j],yy,xx,shape)
    plot(mean,sd,frames,yy,xx,shape,times,ss,root,observed_stats,q,diag['passed'])
    io.write_json(root/'field_scope.json',dict(frames=[t+1 for t in frames],parameter_draws=D,
        fields='Marginal conditional means/variances integrated over selected parameter draws; one state per individual fixed coordinate, no block mean painting.',
        main_reference='Fixed image coordinate, full calendar; NOT tracked material.',
        monte_carlo='Selected balanced parameter subset; full export uses prediction_parameter_draws. Same balanced parameter selection as full export when configured counts agree.',
        surfaces_exported=False,diagnostics=diag))
    mean.flush();sd.flush();mean._mmap.close();sd._mmap.close()
    hashes={str(p.relative_to(root)):io.sha(p) for p in root.rglob('*') if p.is_file() and p.name not in ['completed.json','identity.json']}
    io.write_json(done,dict(completed=True,hashes=hashes))


def plot(mean,sd,frames,yy,xx,shape,times,ss,root,observed,q,passed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'axes.labelsize':16,'lines.linewidth':2})
    lookup=np.full(shape,-1,'int32');lookup[yy,xx]=np.arange(len(yy));step=max(1,int(np.ceil(max(shape)/1200)))
    index=lookup[::step,::step];good=index>=0;ids=index[good];dx=ss.get('pixel_size_x_mm') or 1.;dy=ss.get('pixel_size_y_mm') or 1.;unit='mm' if ss.get('pixel_size_y_mm') else 'pixel'
    for j,t in enumerate(frames):
        fig,axes=plt.subplots(1,2,figsize=(10,9),constrained_layout=True)
        for ax,a,title,cmap,limits in zip(axes,[mean[j],sd[j]],['Fixed-coordinate posterior mean','Posterior state SD'],['viridis','magma'],[ss['display_attenuation_range'],ss['display_sd_range']]):
            little=np.full(index.shape,np.nan,'float32');little[good]=a[ids]
            im=ax.imshow(little,interpolation='nearest',cmap=cmap,vmin=limits[0],vmax=limits[1],extent=[0,shape[1]*dx,shape[0]*dy,0]);fig.colorbar(im,ax=ax,orientation='horizontal',pad=.05)
            ax.set(title=title,xlabel='X (%s)'%unit,ylabel='Y (%s; down positive)'%unit)
        fig.suptitle('Frame %d | %.1f s | MCMC %s\nContinuous attenuation, not physical ice classes'%(t+1,times[t],'PASS' if passed else 'FAIL: EXPLORATORY'),fontsize=12)
        io.save_figure(fig,root/('field_%04d.png'%(t+1)),dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(14,10),constrained_layout=True)
    for k,label in enumerate(['Original report ROI','Added analysis','Reference band']):
        domain=k+1
        for j,title in enumerate(['Mean attenuation','Spatial SD','Adjacent difference SD']):
            ax=axes[j,k];ax.fill_between(times,q[0,domain,:,j],q[2,domain,:,j],color='#EFAE1E',alpha=.3)
            ax.plot(times,q[1,domain,:,j],color='#EFAE1E',label='PPC median / interval');ax.plot(times,observed[domain,:,j],color='#0B3289',label='Observed')
            ax.set(xlabel='Time (s)',ylabel=title,title=label if j==0 else '')
    axes[0,0].legend(frameon=False,fontsize=9);fig.suptitle('All-pixel same-data PPC | MCMC '+('PASS' if passed else 'FAIL: EXPLORATORY')+'\nNot independent prediction',fontsize=12)
    io.save_figure(fig,root/'full_domain_PPC.png',dpi=160);plt.close(fig)
