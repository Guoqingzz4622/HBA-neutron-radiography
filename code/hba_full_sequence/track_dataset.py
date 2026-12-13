# -*- coding: utf-8 -*-
"""Observation-preserving tracks; training-only construction for held-out checks."""
from pathlib import Path
import json
import numpy as np
import common as io
from track_support import supported_motion,unique_previous
from multiscale_motion import estimate_grid


def update(stats,g,idx,values,F):
    pattern=sum(1<<int(i) for i in idx);key=(int(g),pattern)
    if key not in stats:stats[key]=[0,np.zeros(len(idx)),np.zeros((len(idx),len(idx)))]
    n0,m0,s0=stats[key];n=len(values)
    if len(idx):
        y=np.asarray(values,float);mean=y.mean(0);d=y-mean;delta=mean-m0
        s0+=d.T@d+np.outer(delta,delta)*n0*n/(n0+n);m0+=delta*n/(n0+n)
    stats[key]=[n0+n,m0,s0]


def finish(folder,pred,raw,length,group,ids,end,train,stats,chunk):
    if not len(ids):return
    F,N=raw.shape;key=group[ids].astype('int64')*(F+1)+length[ids]
    for k in np.unique(key):
        select=ids[key==k];g=int(k//(F+1));L=int(k%(F+1));first=end-L+1
        idx=np.arange(first,end+1);observed=idx[train[idx]]
        for part,a in enumerate(range(0,len(select),chunk)):
            current=select[a:a+chunk];pixels=np.empty((len(current),L),'int32');values=np.full((len(current),L),np.nan,'float32')
            for j in range(L-1,-1,-1):
                t=first+j;pixels[:,j]=current
                if train[t]:values[:,j]=raw[t,current]
                if j:current=np.asarray(pred[t,current])
                if j and np.any(current<0):raise RuntimeError('Broken predecessor chain.')
            if not np.isfinite(values[:,train[idx]]).all():raise RuntimeError('Invalid training observation in track.')
            path=folder/('end_%03d_g_%03d_l_%02d_part_%05d.npz'%(end,g,L,part))
            io.atomic_npz(path,values=values,pixels=pixels,group=g,start=first,end=end,observed_indices=observed)
            update(stats,g,observed,values[:,train[idx]],F)


def build(raw,yy,xx,gid,shape,settings,motion,pairs,out,train):
    F,N=raw.shape;train=np.asarray(train,bool);chunk=int(settings['pixel_chunk']);cap=int(settings['max_track_observations'])
    if train.shape!=(F,) or train.sum()<4 or not 2<=cap<=12:raise ValueError('Invalid training mask or short-track cap.')
    folder=out/'segments';folder.mkdir(exist_ok=True);target=out/'model';target.mkdir(exist_ok=True)
    identity=dict(raw_sha256=settings['raw_sha256'],geometry_sha256=settings['geometry_sha256'],train=train,
        cap=cap,chunk=chunk,motion=motion,source_sha256=io.sha(__file__),support_sha256=io.sha(Path(__file__).with_name('track_support.py')),
        missing_link_rule='identity only when either adjacent frame hidden; explicit predictive assumption, no hidden image access')
    if pairs:identity['pair_hashes']={str(t):io.sha(pairs/('pair_%04d.npz'%t)) for t in range(1,F) if train[t] and train[t-1]}
    identity=io.clean(identity);ident=folder/'identity.json';done=folder/'completed.json'
    if ident.exists() and io.read_json(ident)!=identity:raise ValueError('Track target changed; use a new directory.')
    io.write_json(ident,identity)
    if done.exists():
        d=io.read_json(done)
        if io.sha(target/'sufficient_statistics.npz')!=d['statistics_sha256']:raise ValueError('Statistics changed.')
        for item in d['shards']:
            if io.sha(folder/item['name'])!=item['sha256']:raise ValueError('Track shard changed.')
        return load_records(target/'sufficient_statistics.npz')
    pp=folder/'predecessor.npy';pred=np.load(pp,mmap_mode='r+') if pp.exists() else np.lib.format.open_memmap(pp,mode='w+',dtype='int32',shape=(F,N))
    if pred.shape!=(F,N):raise ValueError('Predecessor shape mismatch.')
    lookup=np.full(shape,-1,'int32');lookup[yy,xx]=np.arange(N,dtype='int32')
    length=np.zeros(N,'uint8');observed_count=np.zeros(N,'uint8');groups=gid.astype('int16');rows=[];start=0
    state=folder/'state.npz'
    if state.exists():
        with np.load(state,allow_pickle=False) as z:
            start=int(z['next_frame']);length=z['length'].copy();observed_count=z['observed_count'].copy();groups=z['group'].copy();rows=json.loads(str(z['rows'].item()))
    stats={}
    for path in sorted(folder.glob('end_*.npz')):
        with np.load(path,allow_pickle=False) as z:
            if int(z['end'])<start-1:
                idx=z['observed_indices'];I=np.arange(int(z['start']),int(z['end'])+1)
                update(stats,int(z['group']),idx,z['values'][:,train[I]],F)
    for t in range(start,F):
        # No access to a hidden frame's values or finite mask here.
        present=np.isfinite(np.asarray(raw[t])) if train[t] else np.ones(N,bool)
        q=np.full(N,-1,'int32');mode=np.zeros(N,'uint8');cost=np.full(N,np.inf,'float32');pred[t]=-1
        if t:
            if train[t] and train[t-1]:
                path=pairs/('pair_%04d.npz'%t) if pairs else out/'motion_pairs'/('pair_%04d.npz'%t)
                if not path.exists():
                    if pairs:raise FileNotFoundError(str(path))
                    path.parent.mkdir(exist_ok=True);grid=estimate_grid(np.asarray(raw[t]),np.asarray(raw[t-1]),lookup,motion);io.atomic_npz(path,**grid);io.write_json(path.with_suffix('.json'),dict(sha256=io.sha(path)))
                marker=path.with_suffix('.json')
                if marker.exists() and io.read_json(marker)['sha256']!=io.sha(path):raise ValueError('Motion checksum mismatch.')
                with np.load(path,allow_pickle=False) as z:grid={k:z[k].copy() for k in z.files}
                for a in range(0,N,chunk):
                    b=min(N,a+chunk);d,md=supported_motion(grid,yy[a:b],xx[a:b],motion)
                    fy=yy[a:b]+np.nan_to_num(d[:,0]);fx=xx[a:b]+np.nan_to_num(d[:,1]);py=np.rint(fy).astype(int);px=np.rint(fx).astype(int)
                    old=lookup[np.clip(py,0,shape[0]-1),np.clip(px,0,shape[1]-1)];safe=np.maximum(old,0)
                    ok=(md>0)&present[a:b]&(py>=0)&(px>=0)&(py<shape[0])&(px<shape[1])&(old>=0)&(length[safe]>0)
                    q[a:b][ok]=old[ok];mode[a:b][ok]=md[ok];cost[a:b][ok]=(fy[ok]-py[ok])**2+(fx[ok]-px[ok])**2
            else:
                ok=present&(length>0);q[ok]=np.flatnonzero(ok);mode[ok]=3;cost[ok]=0.
            safe=np.maximum(q,0);eligible=(q>=0)&(length[safe]>0)
            if train[t]:eligible&=observed_count[safe]<cap
            linked=unique_previous(q,eligible,cost);continued=np.zeros(N,bool);continued[q[linked]]=True
            finish(folder,pred,raw,length,groups,np.flatnonzero((length>0)&~continued),t-1,train,stats,chunk)
            pred[t,linked]=q[linked]
        else:linked=np.array([],int);eligible=np.zeros(N,bool)
        newlen=present.astype('uint8');newcount=present.astype('uint8')*int(train[t]);newgroup=gid.astype('int16')
        if len(linked):
            old=q[linked];newlen[linked]=length[old]+1;newcount[linked]=observed_count[old]+int(train[t]);newgroup[linked]=groups[old]
        pred.flush();rows.append(dict(frame=t+1,observed_frame=bool(train[t]),present_pixels=int(present.sum()),coherent_cell_pixels=int((mode==1).sum()),local_core_pixels=int((mode==2).sum()),predicted_identity_links=int((mode==3).sum()),linked_pixels=len(linked),new_segments=int(present.sum()-len(linked)),conflicts=int(eligible.sum()-len(linked))))
        io.atomic_npz(state,next_frame=t+1,length=newlen,observed_count=newcount,group=newgroup,rows=json.dumps(rows));length=newlen;observed_count=newcount;groups=newgroup
        print('[TRACKS] %d/%d; observed=%s; linked=%d; predictive_identity=%d'%(t+1,F,train[t],len(linked),(mode==3).sum()),flush=True)
    finish(folder,pred,raw,length,groups,np.flatnonzero(length>0),F-1,train,stats,chunk)
    records=[]
    for (g,pattern),(n,mean,scatter) in sorted(stats.items()):
        idx=np.flatnonzero([(pattern>>t)&1 for t in range(F)]);m=np.zeros(F);S=np.zeros((F,F));m[idx]=mean;S[np.ix_(idx,idx)]=scatter
        records.append(dict(group=g,pattern=np.uint64(pattern),n=n,mean=m,scatter=S))
    # Exact observation/latent-position partition; disk backed to limit RAM.
    vp=folder/'visits.npy';visit=np.lib.format.open_memmap(vp,mode='w+',dtype='uint8',shape=(F,N));visit[:]=0;shards=[]
    for path in sorted(folder.glob('end_*.npz')):
        with np.load(path,allow_pickle=False) as z:
            pos=z['pixels'];val=z['values'];first=int(z['start'])
        for j in range(pos.shape[1]):
            t=first+j;ids=pos[:,j]
            if len(np.unique(ids))!=len(ids) or np.any(visit[t,ids]):raise RuntimeError('Duplicate observation/latent position.')
            if train[t] and not np.array_equal(val[:,j],np.asarray(raw[t,ids])):raise RuntimeError('Training values altered.')
            if not train[t] and not np.isnan(val[:,j]).all():raise RuntimeError('Hidden data leaked into tracks.')
            visit[t,ids]=1
        shards.append(dict(name=path.name,sha256=io.sha(path)))
    total=0
    for t in range(F):
        expected=np.isfinite(np.asarray(raw[t])) if train[t] else np.ones(N,bool)
        if not np.array_equal(visit[t],expected.astype('uint8')):raise RuntimeError('Missing or extra positions.')
        if train[t]:total+=int(expected.sum())
    visit.flush();del visit;vp.unlink()
    counted=sum(int(r['n'])*bin(int(r['pattern'])).count('1') for r in records)
    if counted!=total:raise RuntimeError('Training observation count mismatch.')
    io.atomic_npz(target/'sufficient_statistics.npz',**{k:np.array([r[k] for r in records]) for k in ['group','pattern','n','mean','scatter']})
    io.write_csv(out/'track_coverage.csv',rows);io.write_json(done,dict(statistics_sha256=io.sha(target/'sufficient_statistics.npz'),shards=shards,training_observations=total,segments=sum(int(r['n']) for r in records),partition_verified=True))
    return records


def load_records(path):
    with np.load(path,allow_pickle=False) as z:
        arrays={k:z[k] for k in ['group','pattern','n','mean','scatter']}
    return [{k:a[i] for k,a in arrays.items()} for i in range(len(arrays['n']))]
