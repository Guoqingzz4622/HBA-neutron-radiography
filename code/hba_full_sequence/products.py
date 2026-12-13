# -*- coding: utf-8 -*-
from pathlib import Path
import warnings,csv
import numpy as np
import common as io
import joint_states,fronts


def signal_summary(a,gid,common,report_mask=None):
    G=int(gid.max())+1;F=len(a);result=np.full((F,G+1,5),np.nan)
    for t in range(F):
        v=np.asarray(a[t]);good=np.isfinite(v)
        if report_mask is not None:good&=report_mask
        ids=gid[good];count=np.bincount(ids,minlength=G);s=np.bincount(ids,weights=v[good],minlength=G);ss=np.bincount(ids,weights=v[good]**2,minlength=G)
        ids=gid[common];cs=np.bincount(ids,weights=v[common],minlength=G);cc=np.bincount(ids,minlength=G)
        with np.errstate(invalid='ignore',divide='ignore'):
            result[t,1:,0]=s/count;result[t,1:,1]=np.sqrt(np.maximum(ss/count-(s/count)**2,0));result[t,1:,2]=count;result[t,1:,3]=cs/cc;result[t,1:,4]=cc
        if good.any():result[t,0,:3]=[v[good].mean(),v[good].std(),good.sum()]
        if common.any():result[t,0,3:]=[v[common].mean(),common.sum()]
    return result


def joint_products(model,samples,raw,yy,xx,gid,shape,times,cfg,out):
    from domain_geometry import verify_domains
    verify_domains(cfg)
    root=out/'joint_products';root.mkdir(exist_ok=True);chosen=joint_states.selection(samples,cfg['joint_draws'])
    identity=io.clean(dict(chosen=chosen,seed=cfg['joint_seed'],settings=cfg,posterior_sha256=io.sha(out/'model/posterior_parameters.npz'),sources={n:io.sha(Path(__file__).with_name(n)) for n in ['joint_states.py','fronts.py','products.py']}))
    p=root/'identity.json'
    if p.exists() and io.read_json(p)!=identity:raise ValueError('Joint products changed; use a new output directory.')
    io.write_json(p,identity);common=np.ones(raw.shape[1],bool)
    for row in raw:common&=np.isfinite(row)
    import tifffile
    report_image=tifffile.imread(cfg['report_roi_mask'])>0
    report_mask=report_image[yy,xx]
    added_mask=~report_mask
    band_image=tifffile.imread(cfg['surface_background_band_path'])>0;band_mask=band_image[yy,xx]
    added_mask=(~report_mask)&(~band_mask)
    io.atomic_npz(root/'reference_observed_statistics.npz',statistics=reference_statistics(raw,band_mask))
    common&=report_mask
    observed=signal_summary(raw,gid,common,report_mask);io.atomic_npz(root/'observed_statistics.npz',statistics=observed)
    added_common=added_mask.copy()
    for row in raw:added_common&=np.isfinite(row)
    io.atomic_npz(root/'added_domain_observed_statistics.npz',statistics=signal_summary(raw,gid,added_common,added_mask))
    for j,(c,d) in enumerate(chosen):
        dest=root/('draw_%04d.npz'%j);marker=dest.with_suffix('.json')
        if dest.exists() and marker.exists():
            if io.sha(dest)!=io.read_json(marker)['sha256']:raise ValueError('Joint product changed.')
            continue
        state,rep=joint_states.draw(model,samples[c,d],Path(model.cfg.get('segment_source_dir',str(out/'segments'))),raw.shape,root,cfg['joint_seed']+1009*j)
        geo=fronts.analyze(state,yy,xx,shape,times,cfg)
        from motion_supplement import statistics as motion_statistics
        supported=motion_statistics(state,yy,xx,report_image,band_image,times,out)
        signal=signal_summary(state,gid,common,report_mask);ppc=signal_summary(rep,gid,common,report_mask)
        io.atomic_npz(dest,**geo,signal=signal,ppc=ppc,motion_supported_statistics=supported,
            added_signal=signal_summary(state,gid,added_common,added_mask),
            added_ppc=signal_summary(rep,gid,added_common,added_mask),reference_ppc=reference_statistics(rep,band_mask))
        io.write_json(marker,dict(sha256=io.sha(dest),chain=c,draw=d))
        state._mmap.close();rep._mmap.close();del state,rep
        print('[JOINT STATES / FRONTS / PPC] %d/%d'%(j+1,len(chosen)),flush=True)
    for name in ['temporary_state.npy','temporary_replicate.npy']:
        (root/name).unlink(missing_ok=True)
    summarize(root,times,cfg,int(gid.max())+1,len(chosen))
    return root


def quantiles(a):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nanquantile(a,[.025,.5,.975],axis=0)


def summarize(root,times,cfg,G,M):
    paths=sorted(root.glob('draw_*.npz'));signals=[];ppcs=[]
    for p in paths:
        with np.load(p,allow_pickle=False) as z:signals.append(z['signal']);ppcs.append(z['ppc'])
    signals=np.asarray(signals);ppcs=np.asarray(ppcs);rows=[];dt=np.diff(times)
    loss=signals[:,0:1,:,3]-signals[:,:,:,3];rates=-np.diff(signals[:,:,:,3],axis=1)/dt[None,:,None]
    for g in range(G+1):
        for t in range(len(times)):
            row=dict(frame=t+1,time_seconds=float(times[t]),region='all_ROI' if g==0 else g-1)
            for name,v in [('mean_attenuation',signals[:,t,g,0]),('spatial_sd',signals[:,t,g,1]),('fixed_support_change_from_first',loss[:,t,g]),('apparent_change_rate',rates[:,t-1,g] if t else np.full(M,np.nan))]:
                q=quantiles(v);row.update({name+'_'+k:float(x) for k,x in zip(['q025','median','q975'],q)})
            row['common_support_pixels']=int(signals[0,t,g,4]);row['current_pixels']=int(signals[0,t,g,2]);rows.append(row)
    io.write_csv(root/'global_local_metrics.csv',rows)
    with np.load(root/'observed_statistics.npz') as z:observed=z['statistics']
    q=quantiles(ppcs[:,:,:,:2]);io.write_json(root/'posterior_predictive_check.json',dict(statistic_names=['mean_attenuation','spatial_sd'],observed=observed[:,:,:2],replicate_q025=q[0],replicate_median=q[1],replicate_q975=q[2],scope='Conditional posterior predictive checks, all ROI and fixed groups; no independent physical validation.'))
    added_ppc=[]
    for p in paths:
        with np.load(p,allow_pickle=False) as z:added_ppc.append(z['added_ppc'][:,:,:2])
    with np.load(root/'added_domain_observed_statistics.npz',allow_pickle=False) as z:added_observed=z['statistics'][:,:,:2]
    qa=quantiles(np.asarray(added_ppc))
    io.write_json(root/'added_domain_posterior_predictive_check.json',dict(
        statistic_names=['mean_attenuation','spatial_sd'],observed=added_observed,
        replicate_q025=qa[0],replicate_median=qa[1],replicate_q975=qa[2],
        scope='ADDED ANALYSIS pixels only, excluding reference band and original reporting ROI; empty groups are missing. Same-data conditional PPC, NOT independent validation.'))
    reference=[]
    for p in paths:
        with np.load(p,allow_pickle=False) as z:reference.append(z['reference_ppc'])
    with np.load(root/'reference_observed_statistics.npz') as z:ro=z['statistics']
    rq=quantiles(np.asarray(reference))
    io.write_json(root/'reference_layer_posterior_predictive_check.json',dict(statistic_names=['mean_attenuation','spatial_sd','fixed_coordinate_difference_sd'],observed=ro,replicate_q025=rq[0],replicate_median=rq[1],replicate_q975=rq[2],scope='Fixed reference band; check stable spatial intercept/shared response assumption; NOT identified instrument drift or independent validation.'))
    # Stream one frame and one product at a time, never stack all pixel fields.
    for key in ['surface','internal','width','surface_speed','internal_speed','surface_recession','internal_displacement']:
        path=root/(key+'_summary.csv');fields=['frame','time_seconds','level','column','valid_fraction','n_valid','q025','median','q975','status','unit']
        with path.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for t in range(len(times)):
                vals=[]
                for p in paths:
                    with np.load(p) as z:vals.append(z[key][t])
                a=np.asarray(vals);a=a[:,None,:] if a.ndim==2 else a
                fraction=np.mean(np.isfinite(a),axis=0);count=np.sum(np.isfinite(a),axis=0);q=quantiles(a)
                levels=cfg['surface_levels'] if key.startswith('surface') else cfg['internal_levels'] if key.startswith('internal') else ['normal_ray']
                unit='mm' if cfg.get('pixel_size_y_mm') else 'pixel'
                if key.endswith('speed'):unit+='/s'
                elif key in ('surface','internal') and cfg.get('pixel_size_y_mm'):q*=cfg['pixel_size_y_mm']
                for k in range(a.shape[1]):
                    for x in range(a.shape[2]):
                        ok=fraction[k,x]>=cfg['min_front_existence_probability'] and count[k,x]>=cfg['min_valid_front_draws']
                        writer.writerow(dict(frame=t+1,time_seconds=times[t],level=levels[k],column=x,valid_fraction=fraction[k,x],n_valid=count[k,x],q025=q[0,k,x] if ok else '',median=q[1,k,x] if ok else '',q975=q[2,k,x] if ok else '',status='conditional_on_defined_front' if ok else 'insufficient_defined_draws',unit=unit))
    io.write_json(root/'definitions.json',dict(draws=M,threshold_status=cfg['threshold_status'],
        reporting_domain='ORIGINAL fixed report ROI; all_ROI label in CSV means this domain, not expanded model domain.',
        fitting_domain='Original ROI union surface-search ROI; all finite observations used in likelihood.',
        surface='Within fixed search domain: top-connected (A - b_draw(x)) below offset / sustained crossing above offset. b_draw from SAME joint state draw and fixed top reference band. Unsupported background and top censoring retained.',
        surface_level_unit='Attenuation OFFSET above local reference, NOT absolute attenuation.',
        internal='Unique ABSOLUTE attenuation upcrossing within search domain, below defined/censored surface exclusion; multiple crossings undefined.',
        speed='Height-graph normal velocity; adjacent-time unique column correspondence assumption, not motion-validated physical particle/front tracking; y-down positive; no gap interpolation.',
        width='Distance between lower/upper ABSOLUTE internal thresholds along local gradient normal; conditional unique ordered crossings.',
        uncertainty='One shared group path per draw; whole fixed-coordinate paths correlated. Local reference derived from same state draw; geometry, reference-band choice, smoothing and thresholds fixed, not jointly inferred.',
        physical_mass_flux='Not estimated: no calibrated ice mass, flux, or true 3D effective area.'))
    area_rows=[]
    for key,levels in [('surface_low_area',cfg['surface_levels']),('internal_above_area',cfg['internal_levels'])]:
        values=[]
        for p in paths:
            with np.load(p) as z:values.append(z[key])
        q=quantiles(np.asarray(values))
        for t in range(len(times)):
            for k,level in enumerate(levels):area_rows.append(dict(frame=t+1,time_seconds=times[t],quantity=key,level=level,q025=q[0,t,k],median=q[1,t,k],q975=q[2,t,k],unit='mm2_projected' if cfg.get('pixel_size_y_mm') else 'pixel_count',interpretation='operational projected support, not physical ice area or effective sublimation surface'))
    io.write_csv(root/'area_summary.csv',area_rows)
    # Background summaries are state-derived references, not pure drift estimates.
    bgrows=[]
    for t in range(len(times)):
        vals=[]
        for p in paths:
            with np.load(p,allow_pickle=False) as z:vals.append(z['background_reference'][t])
        values=np.asarray(vals);count=np.isfinite(values).sum(axis=0);q=quantiles(values)
        for x in np.flatnonzero(count):
            bgrows.append(dict(frame=t+1,time_seconds=times[t],column=x,n_valid=int(count[x]),
                valid_fraction=float(count[x]/M),q025=float(q[0,x]),median=float(q[1,x]),q975=float(q[2,x]),
                interpretation='local reference response; conditional on fixed band; NOT identified instrument drift'))
    io.write_csv(root/'background_reference_summary.csv',bgrows)
    plot_curves(root,times,signals,loss)


def plot_curves(root,times,signals,loss):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'axes.labelsize':20,'legend.fontsize':18,'lines.linewidth':2})
    for name,a,ylabel in [('attenuation',signals[:,:,0,0],'Mean attenuation'),('fixed_coordinate_change',loss[:,:,0],'Apparent attenuation change')]:
        q=quantiles(a);fig,ax=plt.subplots(figsize=(8,5));ax.plot(times,q[1],color='#0B3289');ax.fill_between(times,q[0],q[2],color='#0B3289',alpha=.2);ax.set(xlabel='Time (s)',ylabel=ylabel);fig.tight_layout();io.save_figure(fig,root/(name+'.png'),dpi=180);plt.close(fig)


def reference_statistics(a,mask):
    result=np.full((len(a),3),np.nan)
    for t in range(len(a)):
        v=np.asarray(a[t]);good=mask&np.isfinite(v)
        if good.any():result[t,:2]=[v[good].mean(),v[good].std()]
        if t:
            old=np.asarray(a[t-1]);good&=np.isfinite(old)
            if good.sum()>1:result[t,2]=np.std(v[good]-old[good])
    return result
