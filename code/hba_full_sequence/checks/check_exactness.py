# -*- coding: utf-8 -*-
"""Check exact compression, analytic gradient, roles, and hidden-value invariance."""
from pathlib import Path
import sys,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from threadpoolctl import threadpool_limits
from layered_dataset import build
from layered_model import MarginalModel
from exact_gradient import Target
from benchmark_current import resolved,model_cfg,training_mask
from benchmark_settings import BENCHMARK
from conditioning import factors
from increment_check import write_check
from statistics_ppc import calculate
from scipy.linalg import block_diag

def check():
    rng=np.random.default_rng(514);F=8;shape=(6,8);N=np.prod(shape);times=np.arange(F)*37.
    yy,xx=np.unravel_index(np.arange(N),shape);gid=np.zeros(N,int);adj=np.zeros((1,1))
    report=np.zeros(shape,bool);report[3:]=True;band=np.zeros(shape,bool);band[:2]=True
    train=training_mask(F,'interpolation');Y=.5+rng.normal(0,.08,(F,N));Y[:,xx==7]=np.nan
    Y[0,yy==2]=np.nan;Y[2,yy==4]=np.nan
    signatures=[]
    with tempfile.TemporaryDirectory() as temp:
        for j in [0,1]:
            out=Path(temp)/str(j);out.mkdir();data=Y.copy()
            if j:data[~train]=rng.normal(100,1,(int((~train).sum()),N));data[~train,::3]=np.nan
            np.save(out/'raw.npy',data.astype('float32'));raw=np.load(out/'raw.npy',mmap_mode='r')
            rows,layout=build(raw,yy,xx,gid,adj,report,band,out,train,7)
            signatures.append({k:np.array([r[k] for r in rows]) for k in rows[0]})
            cfg=model_cfg(resolved(dict(BENCHMARK,profile='quick')),train,1);model=MarginalModel(rows,times,layout,cfg)
            if j==0:
                target=Target(model);v=target.mean+.03*rng.normal(size=target.d);value,grad=target.evaluate(v)
                numeric=np.array([(target.evaluate(v+np.eye(target.d)[i]*1e-5)[0]-target.evaluate(v-np.eye(target.d)[i]*1e-5)[0])/2e-5 for i in range(target.d)])
                err=float(np.max(np.abs(grad-numeric)/(1+np.abs(numeric))));assert err<3e-5,err
                x,glob=target.unpack(v);samples=np.broadcast_to(np.c_[x,np.tile(glob,(model.G,1))],(4,40,model.G,model.P+len(glob))).copy()
                # Compare one group's collapsed density to the dense joint Gaussian.
                for g in range(model.G):
                    ys=[];indices=[];Cs=[]
                    detail=model.group_likelihood(samples[0,0,g],g,True)
                    for p in (out/'segments').glob('end_*_g_%03d_*.npz'%g):
                        with np.load(p,allow_pickle=False) as z:vals=z['values'];obs=z['observed_indices'];roles=z['noise_roles']
                        K=model.covariance_for_roles(detail,roles);C=K[np.ix_(obs,obs)]+np.diag(model.noise(samples[0,0,g],g,roles[obs]))
                        for row in vals:
                            ys.extend(row[obs]-model.level_mean(g));indices.extend(obs);Cs.append(C)
                    if len(ys):
                        idx=np.array(indices);C=block_diag(*Cs)+np.exp(x[g,2])*model.rw[np.ix_(idx,idx)]
                        y=np.array(ys);sgn,ld=np.linalg.slogdet(C);exact=-.5*(y@np.linalg.solve(C,y)+ld+len(y)*np.log(2*np.pi))
                        assert abs(exact-detail[0])<2e-5,(g,exact,detail[0])
                write_check(model,samples,out/'model');calculate(model,samples,8)
            raw._mmap.close()
        for k in signatures[0]:assert np.array_equal(signatures[0][k],signatures[1][k]),k
    print('PASS: dense Gaussian vs collapsed likelihood; analytic gradient; added-role missing observations; all-missing paths; hidden-value/mask invariance. Gradient relative error:',err)
if __name__=='__main__':
    with threadpool_limits(limits=1):check()
