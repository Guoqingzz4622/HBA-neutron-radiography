# -*- coding: utf-8 -*-
"""Accepted historical motion links used only to summarize the NEW joint field."""
from pathlib import Path
import numpy as np
import common as io


def prepare(raw,yy,xx,gid,shape,ss,out):
    root=out/'motion_supplement';root.mkdir(exist_ok=True)
    if not ss.get('motion_supplement',True):
        io.write_json(root/'design.json',dict(enabled=False,likelihood_used=False,reason='Explicitly disabled in settings.'));return
    source=Path(ss['motion_supplement_source'])
    if ss['input_mode']=='images':
        import track_dataset
        from multiscale_motion import DEFAULTS
        base=out/'motion_tracks';base.mkdir(exist_ok=True)
        settings=dict(ss,max_track_observations=ss['supplement_max_track_observations'])
        track_dataset.build(raw,yy,xx,gid,shape,settings,dict(DEFAULTS),None,base,np.ones(len(raw),bool))
    if not (source/'completed.json').is_file():raise FileNotFoundError('Accepted motion segments missing; no synthetic support is substituted: '+str(source))
    if ss.get('motion_source_manifest_sha256') and io.sha(source/'completed.json')!=ss['motion_source_manifest_sha256']:raise ValueError('Motion manifest differs from original V5.5 source.')
    marker=io.read_json(source/'completed.json')
    if not marker.get('partition_verified'):raise ValueError('Motion source has no verified partition.')
    items=[]
    for item in marker['shards']:
        path=source/item['name']
        if io.sha(path)!=item['sha256']:raise ValueError('Accepted motion shard changed.')
        with np.load(path,allow_pickle=False) as z:
            layer=int(z['layer_type']) if 'layer_type' in z.files else 0
            Y=z['values'];pixels=z['pixels'];first=int(z['start'])
        if layer or Y.shape[1]<2:continue
        for j in range(Y.shape[1]):
            valid=np.isfinite(Y[:,j]);t=first+j
            if not np.array_equal(np.asarray(Y[valid,j],float),np.asarray(raw[t,pixels[valid,j]],float)):
                raise ValueError('Motion source values differ from new field input.')
        items.append(item)
    design=dict(enabled=True,source=str(source),manifest_sha256=io.sha(source/'completed.json'),shards=items,
        raw_sha256=ss['raw_sha256'],geometry_sha256=ss['geometry_sha256'],likelihood_used=False,
        scope='Postprocess the new jointly sampled fixed-coordinate state along old quality-gated short links. No second likelihood and no old state posterior.',
        interpretation='Conditional on fixed associations; not material identity proof; each short-path start is its own reference.')
    p=root/'design.json'
    if p.exists() and io.read_json(p)!=io.clean(design):raise ValueError('Motion supplement source changed.')
    io.write_json(p,design)


def statistics(state,yy,xx,report,band,times,out):
    design=io.read_json(out/'motion_supplement/design.json')
    F=len(times);s=np.zeros((F,2,5))
    if not design['enabled']:return s
    original=report[yy,xx];reference_band=band[yy,xx]
    for item in design['shards']:
        with np.load(Path(design['source'])/item['name'],allow_pickle=False) as z:pos=z['pixels'];first=int(z['start']);Y=z['values']
        reference=np.asarray(state[first,pos[:,0]],float)
        for j in range(1,pos.shape[1]):
            t=first+j;cur=np.asarray(state[t,pos[:,j]],float);prev=np.asarray(state[t-1,pos[:,j-1]],float)
            valid=(~reference_band[pos[:,0]])&(~reference_band[pos[:,j-1]])&(~reference_band[pos[:,j]])&np.isfinite(Y[:,0])&np.isfinite(Y[:,j-1])&np.isfinite(Y[:,j])&np.isfinite(reference)&np.isfinite(cur)&np.isfinite(prev)
            delta=reference-cur;rate=(prev-cur)/(times[t]-times[t-1])
            for domain,mask in enumerate([original[pos[:,j]],~original[pos[:,j]]]):
                good=valid&mask;d=delta[good];r=rate[good]
                s[t,domain]+=[len(d),d.sum(),d@d,r.sum(),r@r]
    return s


def summarize(out,times,ss):
    design=io.read_json(out/'motion_supplement/design.json')
    if not design['enabled']:return
    values=[]
    for path in sorted((out/'joint_products').glob('draw_*.npz')):
        with np.load(path,allow_pickle=False) as z:values.append(z['motion_supported_statistics'])
    a=np.asarray(values);rows=[]
    for t in range(len(times)):
        for d,name in enumerate(['original_report_roi','added_analysis']):
            count=a[:,t,d,0];good=count>0
            if not good.any():continue
            if not np.all(count[good]==count[good][0]):raise RuntimeError('Motion support changed between field draws.')
            loss=a[good,t,d,1]/count[good];rate=a[good,t,d,3]/count[good]
            row=dict(frame=t+1,time_seconds=times[t],domain=name,supported_current_observations=int(count[good][0]))
            for n,v in [('mean_change_from_own_short_start',loss),('mean_adjacent_change_rate',rate)]:
                q=np.quantile(v,[.025,.5,.975]);row.update({n+'_'+k:float(x) for k,x in zip(['q025','median','q975'],q)})
            rows.append(row)
    io.write_csv(out/'motion_supplement/supported_changes.csv',rows)
    io.write_json(out/'motion_supplement/interpretation.json',dict(
        posterior='Same V5.7 joint state draws as primary field; shared paths and parameter uncertainty retained.',
        likelihood_used=False,short_reference='Different segment starts; do NOT sum to full-experiment ice loss.',
        variable_support='Reported current-position populations vary by frame; this is not a common particle population.',
        motion_uncertainty='Associations fixed, not jointly sampled; no unsupported motion is invented.'))
