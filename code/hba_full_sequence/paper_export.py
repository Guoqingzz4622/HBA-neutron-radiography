"""Reusable numerical figure inputs, support masks and consistent summary tables.

Large native fields remain local. review_data.zip contains explicitly decimated
previews plus tables, never substitutes downsampled pixels in statistical totals.
"""
from pathlib import Path
import csv,json,shutil,zipfile
import numpy as np
import tifffile
import common as io
from release_meta import RELEASE

def evidence(probability,pair,reference):
    """0 unassessable; 1 strong decrease; 2 below threshold; 3 uncertain; 4 reference."""
    a=np.zeros(len(probability),'uint8');good=pair&np.isfinite(probability)&~reference
    a[good]=3;a[good&(probability>=.95)]=1;a[good&(probability<=.05)]=2;a[reference]=4
    return a

def raster(values,yy,xx,bounds,fill=np.nan):
    x0,y0,x1,y1=bounds
    out=np.full((y1-y0,x1-x0),fill,dtype='float32' if np.isnan(fill) else np.asarray(values).dtype)
    out[yy-y0,xx-x0]=values
    return out

def geometric_inputs(out,root,F,W,ss,times):
    arrays={};quant=['q025','median','q975','valid_fraction']
    for name,levels in [('surface',ss['surface_levels']),('internal',ss['internal_levels']),('surface_recession',ss['surface_levels'])]:
        p=out/'joint_products'/(name+'_summary.csv')
        if not p.exists():continue
        a={k:np.full((F,len(levels),W),np.nan,'float32') for k in quant}
        with p.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                t=int(row['frame'])-1;x=int(row['column']);j=int(np.argmin(np.abs(np.array(levels)-float(row['level']))))
                for k in quant:
                    if row.get(k) not in ('',None):a[k][t,j,x]=float(row[k])
        for k,v in a.items():arrays[name+'_'+k]=v
    if not arrays:return
    arrays.update(times=times,surface_levels=np.array(ss['surface_levels']),isovalue_levels=np.array(ss['internal_levels']))
    surf=arrays['surface_median'];inter=arrays['internal_median'];mi=len(ss['surface_levels'])//2;mj=len(ss['internal_levels'])//2
    support=np.isfinite(surf[:,mi]).astype('uint8')+2*np.isfinite(inter[:,mj]).astype('uint8')
    arrays['position_support']=support
    common=np.isfinite(surf).all(axis=(0,1));paired=(np.isfinite(surf[:,mi])&np.isfinite(inter[:,mj])).all(axis=0)
    arrays['surface_common_all_levels_columns']=np.flatnonzero(common)
    arrays['paired_common_columns']=np.flatnonzero(paired)
    summaries=[]
    def summarize(values,columns,t,quantity,level):
        v=values[columns];v=v[np.isfinite(v)]
        q=np.quantile(v,[.25,.5,.75]) if len(v) else [np.nan]*3
        summaries.append(dict(frame=t+1,time_seconds=float(times[t]),quantity=quantity,level=level,
             common_columns=int(len(columns)),finite_columns=len(v),spatial_q25=q[0],spatial_median=q[1],spatial_q75=q[2],
             uncertainty_type='Spatial distribution of column posterior medians, not posterior interval of aggregate'))
    for t in range(F):
        for j,lev in enumerate(ss['surface_levels']):
            r=arrays.get('surface_recession_median')
            if r is not None:summarize(r[t,j],np.flatnonzero(common),t,'surface_recession_mm',lev)
        summarize(surf[t,mi],np.flatnonzero(paired),t,'surface_position_mm',ss['surface_levels'][mi])
        summarize(inter[t,mj],np.flatnonzero(paired),t,'isovalue_position_mm',ss['internal_levels'][mj])
        summarize(inter[t,mj]-surf[t,mi],np.flatnonzero(paired),t,'difference_of_position_medians_mm',ss['internal_levels'][mj])
    io.write_csv(root/'geometry_spatial_summary.csv',summaries)
    io.atomic_npz(root/'geometry_positions.npz',**arrays)

def export(output):
    out=Path(output).resolve();ident=io.read_json(out/'run_identity.json');ss=ident['settings']
    root=out/'figure_inputs';root.mkdir(exist_ok=True);native=root/'native_selected';native.mkdir(exist_ok=True)
    compact=root/'review_previews';compact.mkdir(exist_ok=True)
    with np.load(ss['cache_geometry_path'],allow_pickle=False) as z:
        yy=z['yy'];xx=z['xx'];gid=z['group'];times=z['times'];shape=tuple(map(int,z['shape']))
    raw=np.load(ss['cache_raw_path'],mmap_mode='r');F,N=raw.shape
    names=dict(mean='mean',sd='sd',decrease='segment_loss_mean',decrease_sd='segment_loss_sd',probability='P_segment_loss')
    maps={k:np.load(out/'model/segment_posterior'/(v+'.npy'),mmap_mode='r') for k,v in names.items()}
    report=tifffile.imread(ss['report_roi_mask'])>0;band=tifffile.imread(ss['surface_background_band_path'])>0
    original=report[yy,xx];reference=band[yy,xx];analysis=~reference;base=np.isfinite(raw[0]);den=int(analysis.sum())
    bounds=(int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1)
    frames=sorted({int(v)-1 for v in ss['review_frames'] if 1<=int(v)<=F}|{0,F-1})
    cols=[]
    for t in range(F):
        p=np.asarray(maps['probability'][t]);d=np.asarray(maps['decrease'][t]);m=np.asarray(maps['mean'][t]);sd=np.asarray(maps['sd'][t])
        pair=base&np.isfinite(raw[t])&(t>0);classes=evidence(p,pair,reference)
        for label,domain in [('original_report_roi',original),('expanded_nonreference',analysis)]:
            mask=domain&~reference;n=int(mask.sum());valid=mask&pair&np.isfinite(p)
            counts=[int(np.sum(mask&(classes==i))) for i in [0,1,2,3]]
            v=d[valid];pv=p[valid]
            cols.append(dict(frame=t+1,time_seconds=float(times[t]),domain=label,domain_pixels=n,
                assessable_pixels=int(valid.sum()),unassessable=counts[0],strong_decrease=counts[1],
                strong_below_threshold=counts[2],uncertain=counts[3],
                strong_decrease_fraction=counts[1]/n if n else np.nan,
                below_threshold_fraction=counts[2]/n if n else np.nan,
                uncertain_fraction=counts[3]/n if n else np.nan,
                unassessable_fraction=counts[0]/n if n else np.nan,
                decrease_mean=float(np.mean(v)) if len(v) else np.nan,
                decrease_median=float(np.median(v)) if len(v) else np.nan,
                posterior_mean_above_threshold_fraction=float(np.mean(v>ident['model']['loss_threshold'])) if len(v) else np.nan,
                probability_mean=float(np.mean(pv)) if len(pv) else np.nan))
        if t in frames:
            fields={k:raster(np.asarray(v[t]),yy,xx,bounds) for k,v in maps.items()}
            fields['probability'][~raster(pair,yy,xx,bounds,fill=False)|raster(reference,yy,xx,bounds,fill=False)]=np.nan
            fields.update(observed_attenuation=raster(np.asarray(raw[t]),yy,xx,bounds),
                pair_support=raster(pair,yy,xx,bounds,fill=False),
                evidence_class=raster(classes,yy,xx,bounds,fill=np.uint8(255)),
                original_mask=raster(original,yy,xx,bounds,fill=False),
                reference_mask=raster(reference,yy,xx,bounds,fill=False))
            geom=dict(bounds_xy_exclusive=np.array(bounds),pixel_size_mm=np.array([ss['pixel_size_x_mm'],ss['pixel_size_y_mm']]),
                frame=np.array(t+1),time_seconds=np.array(times[t]))
            io.atomic_npz(root/('frame_%04d.npz'%(t+1)),**fields,**geom)
            step=max(1,int(np.ceil(max(fields['mean'].shape)/800)))
            io.atomic_npz(compact/('frame_%04d_preview.npz'%(t+1)),**{k:v[::step,::step] for k,v in fields.items()},
                **geom,preview_step=np.array(step),decimation_only=np.array(True))
            for k in ['mean','sd','decrease','decrease_sd','probability']:
                vals=np.asarray(maps[k][t]).copy()
                if k=='probability':vals[~pair|reference]=np.nan
                io.write_native(native/('%s_%04d.tif'%(k,t+1)),vals,yy,xx,shape)
            print('[FIGURE INPUTS] native frame',t+1,flush=True)
    io.write_csv(root/'pixel_evidence_summary.csv',cols)
    spatial=dict(bounds_xy_exclusive=np.array(bounds),pixel_size_mm=np.array([ss['pixel_size_x_mm'],ss['pixel_size_y_mm']]),
        original_mask=raster(original,yy,xx,bounds,fill=False),reference_mask=raster(reference,yy,xx,bounds,fill=False),
        parameter_group=raster(gid,yy,xx,bounds,fill=np.int32(-1)),model_shape=np.array(shape))
    io.atomic_npz(root/'analysis_domains.npz',**spatial)
    geometric_inputs(out,root,F,shape[1],ss,times)
    for src,dest in [('joint_products/global_local_metrics.csv','global_local_metrics.csv'),
        ('fit_review/full_domain_PPC.csv','posterior_predictive_checks.csv'),
        ('model/diagnostic_parameters.csv','sampling_diagnostics.csv')]:
        if (out/src).exists():shutil.copy2(out/src,root/dest)
    io.write_csv(root/'frame_times.csv',[dict(frame=i+1,time_seconds=float(t)) for i,t in enumerate(times)])
    io.write_json(root/'data_dictionary.json',dict(release=RELEASE,exporter_sha256=io.sha(__file__),posterior_sha256=io.sha(out/'model/posterior_parameters.npz'),
        model_mode=ident['model'].get('individual_increment_correlation'),
        selected_frames=[t+1 for t in frames],posterior_parameter_draws=ss['joint_draws'],
        mean='Marginal latent projected attenuation mean',sd='Latent posterior SD; observation noise excluded',
        decrease='First minus current latent state; positive = decrease',
        probability='Pr(decrease > 0.05 | Y); requires observed first/current support for display',
        class_codes={'0':'unassessable','1':'strong decrease evidence P>=0.95','2':'strong evidence decrease<=0.05 P<=0.05',
                     '3':'uncertain threshold class','4':'reference excluded','255':'outside model domain'},
        proportion_denominator='Fixed non-reference domain; unassessable positions retained in denominator',
        geometry='Operational surface and attenuation isovalue; mm positions use pixel-index origin; add half pixel for raster-center overlays',
        geometry_spatial_summary='Spatial IQR across column medians, not a posterior credible interval',
        preview='Explicit decimation for review only; statistical tables use native coordinates',
        scope='No calibrated ice mass or sublimation event probability'))
    for a in maps.values():a._mmap.close()
    raw._mmap.close()
    return root

def review_packet(real_output,benchmark_root=None):
    real=Path(real_output);dest=real.parent/'review_data.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        fi=real/'figure_inputs'
        if fi.exists():
            for p in fi.rglob('*'):
                if p.is_file() and (p.suffix in ['.csv','.json'] or p.parent.name=='review_previews' or p.name=='geometry_positions.npz'):
                    z.write(p,'real/figure_inputs/'+str(p.relative_to(fi)))
        for rel in ['preflight_report.json','processing_report.json','run_identity.json','model/mcmc_diagnostics.json','fit_review/field_scope.json']:
            p=real/rel
            if p.is_file():z.write(p,'real/'+rel)
        for p in (real/'validation').rglob('*') if (real/'validation').exists() else []:
            if p.is_file() and (p.name in ['prediction_scores.csv','prediction_scope.json','validation_status.json','mcmc_diagnostics.json']):
                z.write(p,'real/validation/'+str(p.relative_to(real/'validation')))
        if benchmark_root:
            b=Path(benchmark_root)
            for p in b.rglob('*') if b.exists() else []:
                if p.is_file() and p.name in ['benchmark_summary.csv','benchmark_report.json','state_and_prediction_metrics.csv','geometry_metrics.csv','mcmc_diagnostics.json','statistics_PPC.csv']:
                    z.write(p,'benchmark/'+str(p.relative_to(b)))
    print('[SEND THIS FILE]',dest,'; MiB',round(dest.stat().st_size/1024**2,2),flush=True)
    return dest
