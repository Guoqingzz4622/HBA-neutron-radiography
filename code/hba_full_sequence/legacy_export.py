# -*- coding: utf-8 -*-
"""Memory-bounded continuous-field export. No material/ice class coloring."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import common as io

def _sample_index(lookup,max_side):
    h,w=lookup.shape;ratio=min(1.,max_side/max(h,w));nh=max(1,round(h*ratio));nw=max(1,round(w*ratio))
    y=np.minimum(((np.arange(nh)+.5)*h/nh).astype(int),h-1);x=np.minimum(((np.arange(nw)+.5)*w/nw).astype(int),w-1)
    return lookup[np.ix_(y,x)]

def _gray(v,index,lo,hi):
    out=np.full((*index.shape,3),255,'uint8');good=index>=0;ids=index[good]
    a=np.nan_to_num((v[ids]-lo)/max(hi-lo,1e-9),nan=0.)
    a=((1-np.clip(a,0,1))*220).astype('uint8');out[good]=a[:,None];return out

def _words(text,width):
    draw=ImageDraw.Draw(Image.new('RGB',(1,1)));lines=[];line=''
    for word in text.split():
        proposed=(line+' '+word).strip()
        if line and draw.textbbox((0,0),proposed)[2]>max(20,width):lines.append(line);line=word
        else:line=proposed
    if line:lines.append(line)
    return lines

def preview(path,raw,mean,prob,ref,length,sd,index,t,passed,settings):
    from matplotlib import colormaps
    lo,hi=settings['display_attenuation_range'];slo,shi=settings['display_sd_range']
    a=_gray(raw,index,lo,hi);b=_gray(mean,index,lo,hi)
    c=np.full_like(a,255);d=np.full_like(a,255);valid=index>=0;ids=index[valid]
    table=(colormaps['viridis'](np.linspace(0,1,256))[:,:3]*255).astype('uint8')
    colors=np.full((len(ids),3),175,'uint8')
    temporal=(ref[ids]<t+1)&(length[ids]>=2)&np.isfinite(prob[ids])
    colors[temporal]=table[np.clip(prob[ids][temporal]*255,0,255).astype(int)];c[valid]=colors
    vals=sd[ids];finite=np.isfinite(vals);colors=np.full((len(ids),3),175,'uint8')
    colors[finite]=table[np.clip((vals[finite]-slo)/max(shi-slo,1e-9)*255,0,255).astype(int)];d[valid]=colors
    h,w=index.shape
    if w<220:
        ratio=220/w;h=max(1,round(h*ratio));w=220
        a,b,c,d=[np.asarray(Image.fromarray(v).resize((w,h),Image.Resampling.NEAREST)) for v in [a,b,c,d]]
    labels=['Raw A: fixed scale [%g,%g]'%(lo,hi),'Posterior mean: same A scale',
            'P(change > delta): FIRST frame, same coordinate','Posterior SD: fixed scale [%g,%g]'%(slo,shi)]
    titles=[_words(v,w-10) for v in labels]
    headline=_words('Frame %d | Fixed-coordinate MODEL domain | MCMC %s'%(t+1,'PASS' if passed else 'FAIL: EXPLORATORY'),4*w-10)
    header=12+13*(len(headline)+max(map(len,titles)))
    foot=_words('Not physical ice classes. Gray probability = no observed first/current coordinate comparison. Global/local metrics use original report ROI; surface previews use a separate search domain. SD scale clipping is display-only; numerical TIF values are retained.',4*w-10)
    canvas=Image.new('RGB',(4*w,h+header+13*len(foot)+12),'white');draw=ImageDraw.Draw(canvas)
    for j,line in enumerate(headline):draw.text((5,3+j*13),line,fill='black')
    for k,array in enumerate([a,b,c,d]):
        for j,line in enumerate(titles[k]):draw.text((k*w+5,7+13*len(headline)+13*j),line,fill='black')
        canvas.paste(Image.fromarray(array),(k*w,header))
    for j,line in enumerate(foot):draw.text((5,header+h+5+13*j),line,fill='black')
    canvas.save(path);canvas.close()

def export(raw,maps,yy,xx,shape,times,cfg,settings,diag,out):
    F,N=raw.shape;folder=out/'native_maps';folder.mkdir(exist_ok=True);pre=out/'previews';pre.mkdir(exist_ok=True)
    lookup=np.full(shape,-1,'int32');lookup[yy,xx]=np.arange(N,dtype='int32');index=_sample_index(lookup,settings['preview_max_side'])
    rows=[];refrows=[];state=out/'export_progress.json';start=0
    if state.exists():
        saved=io.read_json(state);start=saved['next_frame'];rows=saved['rows'];refrows=saved['refrows']
    aliases=dict(segment_loss_mean='fixed_coordinate_change_mean',segment_loss_sd='fixed_coordinate_change_sd',P_segment_loss='P_fixed_coordinate_decrease',track_length='valid_observation_count',track_rate_mean='fixed_coordinate_rate_mean',track_rate_sd='fixed_coordinate_rate_sd')
    native=['mean','sd','segment_loss_mean','segment_loss_sd','P_segment_loss','reference_frame','track_length','track_rate_mean','track_rate_sd','layer_type']
    for t in range(start,F):
        v=np.asarray(raw[t]);valid=np.isfinite(v)
        if settings['export_native_tif']:
            for name in native:io.write_native(folder/('%s_%04d.tif'%(aliases.get(name,name),t+1)),np.asarray(maps[name][t]),yy,xx,shape)
        ref=np.asarray(maps['reference_frame'][t]);length=np.asarray(maps['track_length'][t]);mean=np.asarray(maps['mean'][t]);pl=np.asarray(maps['P_segment_loss'][t])
        display_pl=pl.copy();display_pl[(np.asarray(maps['layer_type'][t])==1)|~np.isfinite(maps['mean'][0])]=np.nan
        preview(pre/('frame_%04d.png'%(t+1)),v,mean,display_pl,ref,length,np.asarray(maps['sd'][t]),index,t,diag['passed'],settings)
        layer=np.asarray(maps['layer_type'][t]);usable=valid&(layer==0)&(ref<t+1)&(length>=2)&np.isfinite(maps['mean'][0])
        pl=pl.copy();pl[layer==1]=np.nan
        rows.append(dict(frame=t+1,time_seconds=float(times[t]),scope='expanded_model_domain',valid_observations=int(valid.sum()),pixels_with_posterior=int(np.isfinite(mean[valid]).sum()),fixed_coordinate_first_current_pixels=int(usable.sum()),single_observation_coordinates=int((valid&(layer==0)&(length==1)).sum()),reference_repeated_measurement_pixels=int((valid&(layer==1)).sum()),analysis_pixels=int((valid&(layer==0)).sum()),mean_observed_attenuation=float(np.mean(v[valid])),mean_fitted_attenuation=float(np.mean(mean[valid])),posterior_mean_residual_RMSE=float(np.sqrt(np.mean((v[valid]-mean[valid])**2))),max_integration_subset_difference=float(np.max(np.asarray(maps['integration_difference'][t])[valid])),mcmc_pass=diag['passed']))
        for r in np.unique(ref[usable]):
            mask=usable&(ref==r);refrows.append(dict(frame=t+1,reference_frame=int(r),pixels=int(mask.sum()),mean_fixed_coordinate_change=float(np.mean(np.asarray(maps['segment_loss_mean'][t])[mask])),mean_P_loss=float(np.mean(pl[mask]))))
        io.write_json(state,dict(next_frame=t+1,rows=rows,refrows=refrows))
        print('[EXPORT] %d/%d; fixed display scales; no physical class labels; MCMC %s'%(t+1,F,'PASS' if diag['passed'] else 'FAIL'),flush=True)
    io.write_csv(out/'frame_metrics.csv',rows);io.write_csv(out/'reference_metrics.csv',refrows)
