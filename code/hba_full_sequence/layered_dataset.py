# -*- coding: utf-8 -*-
"""Exact all-pixel Gaussian statistics for fixed-coordinate FULL calendar paths."""
from pathlib import Path
import numpy as np
import common as io


def load(path):
    with np.load(path,allow_pickle=False) as z:a={k:z[k] for k in z.files}
    return [{k:v[i] for k,v in a.items()} for i in range(len(a['n']))]


def build(raw,yy,xx,gid,adjacency,report,band,out,train,chunk):
    F,N=raw.shape;train=np.asarray(train,bool)
    if F>63 or train.shape!=(F,) or train.sum()<4:raise ValueError('Need 4+ training frames, max 63 calendar frames.')
    A=len(adjacency);ref=band[yy,xx];roles=(~report[yy,xx]).astype('uint8')
    parents=np.unique(gid[ref]);kind=np.r_[np.zeros(A,'uint8'),np.ones(len(parents),'uint8')]
    if not len(parents):raise ValueError('Need fixed reference band.')
    adj=np.zeros((len(kind),len(kind)));adj[:A,:A]=adjacency;adj[A:,A:]=adjacency[np.ix_(parents,parents)]
    layout=dict(kind=kind.tolist(),analysis_groups=A,reference_parent_groups=parents.tolist(),adjacency=adj.tolist())
    folder=out/'segments';folder.mkdir(parents=True,exist_ok=True);target=out/'model';target.mkdir(exist_ok=True)
    ident=io.clean(dict(version='FIXED-COORDINATE-ALL-TIMES-5.7',code=io.sha(__file__),raw=io.sha(Path(raw.filename)),layout=layout,train=train,chunk=chunk,
        report_coordinates=io.digest(roles.tolist()),reference_coordinates=io.digest(np.flatnonzero(ref).tolist())))
    ip=folder/'identity.json';done=folder/'completed.json'
    if ip.exists() and io.read_json(ip)!=ident:raise ValueError('Fixed-coordinate target changed: new output required.')
    io.write_json(ip,ident)
    if done.exists():
        saved=io.read_json(done)
        if io.sha(target/'sufficient_statistics.npz')!=saved['statistics_sha256']:raise ValueError('Statistics changed.')
        for item in saved['shards']:
            if io.sha(folder/item['name'])!=item['sha256']:raise ValueError('Fixed-path shard changed.')
        return load(target/'sufficient_statistics.npz'),io.read_json(target/'layer_layout.json')
    for p in folder.glob('end_*.npz'):p.unlink()
    aggregates={};shards=[];role_support=np.zeros((len(kind),2),bool);serial=0;total=0
    # Each coordinate has precisely one path, including missing/hidden calendar times.
    assigned=np.zeros(N,np.uint8)
    for g in range(len(kind)):
        parent=g if g<A else int(parents[g-A]);take=(gid==parent)&((~ref) if g<A else ref)
        ids=np.flatnonzero(take)
        if np.any(assigned[ids]):raise RuntimeError('Pixel assigned twice.')
        assigned[ids]=1
        for role in [0,1]:
            selected=ids if g>=A and role==0 else ids[roles[ids]==role] if g<A else np.zeros(0,int)
            if not len(selected):continue
            role_support[g,role]=True
            for a in range(0,len(selected),chunk):
                pixel=selected[a:a+chunk]
                Y=np.full((len(pixel),F),np.nan,'float32')
                # Read ONLY training rows. Hidden values/missing masks never determine cohorts.
                for t in np.flatnonzero(train):Y[:,t]=raw[t,pixel]
                patterns,inverse=np.unique(np.isfinite(Y[:,train]),axis=0,return_inverse=True)
                for j,valid in enumerate(patterns):
                    vv=Y[inverse==j];pp=pixel[inverse==j];obs=np.flatnonzero(train)[valid]
                    pixels=np.broadcast_to(pp[:,None],vv.shape)
                    nr=np.full(F,role,'uint8');pat=sum(1<<int(t) for t in obs);rpat=pat if role else 0
                    key=(g,pat,rpat,role);n=len(vv);data=vv[:,obs].astype(float);m=data.mean(0) if len(obs) else np.zeros(0);dev=data-m;S=dev.T@dev
                    if key not in aggregates:aggregates[key]=[n,m,S]
                    else:
                        n0,m0,S0=aggregates[key];delta=m-m0;nt=n0+n
                        S0+=S+np.outer(delta,delta)*n0*n/nt;m0+=delta*n/nt;aggregates[key][0]=nt
                    path=folder/('end_%03d_g_%03d_l_%02d_part_%08d.npz'%(F-1,g,F,serial));serial+=1
                    io.atomic_npz(path,values=vv,pixels=pixels,group=g,start=0,end=F-1,observed_indices=obs,noise_roles=nr,layer_type=kind[g])
                    shards.append(dict(name=path.name,sha256=io.sha(path)));total+=n*len(obs)
        print('[FIXED COORDINATES] group %d/%d; %d individual full-calendar paths'%(g+1,len(kind),len(ids)),flush=True)
    if not assigned.all():raise RuntimeError('Pixel omitted from likelihood partition.')
    rows=[]
    for (g,pat,rpat,role),(n,m,S) in sorted(aggregates.items()):
        idx=np.flatnonzero([(pat>>t)&1 for t in range(F)]);mean=np.zeros(F);scatter=np.zeros((F,F));noise=np.zeros(F,'uint8')
        mean[idx]=m;scatter[np.ix_(idx,idx)]=S
        for t in range(F):noise[t]=(rpat>>t)&1
        rows.append(dict(role=role,group=g,pattern=np.uint64(pat),role_pattern=np.uint64(rpat),n=n,mean=mean,scatter=scatter,noise=noise))
    expected=sum(int(np.isfinite(raw[t]).sum()) for t in np.flatnonzero(train))
    counted=sum(int(r['n'])*bin(int(r['pattern'])).count('1') for r in rows)
    if not total==expected==counted:raise RuntimeError('Training observation count mismatch.')
    io.atomic_npz(target/'sufficient_statistics.npz',**{k:np.array([r[k] for r in rows]) for k in rows[0]})
    layout['role_support']=role_support.tolist();io.write_json(target/'layer_layout.json',layout)
    io.write_json(done,dict(partition_verified=True,training_observations=total,statistics_sha256=io.sha(target/'sufficient_statistics.npz'),
        shards=shards,reference_pixels=int(ref.sum()),analysis_pixels=int((~ref).sum()),fixed_coordinate_paths=N,
        reference_rule='Dynamic reference intercept plus individual/shared random walks; not calibrated dry reference.',
        temporal_design='Every pixel has one full-calendar fixed-coordinate path; movement does not split this likelihood.'))
    return rows,layout
