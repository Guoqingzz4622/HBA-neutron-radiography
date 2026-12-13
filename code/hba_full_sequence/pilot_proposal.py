"""Frozen multivariate Student-t independence mixture; exact MH correction.
Pilot draws inform proposals and initial points only, never output sample weights.
No posterior, likelihood or prior modifications.
"""
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import gammaln,logsumexp
import common as io

class StudentMixture:
    def __init__(self,points,labels=None,df=7.,scale=1.15):
        x=np.asarray(points,float)
        if x.ndim!=2 or len(x)<2*x.shape[1]+4 or not np.isfinite(x).all():raise ValueError('Insufficient/nonfinite pilot points.')
        if df<=2 or scale<=0:raise ValueError('Invalid proposal df/scale.')
        self.df=float(df);self.d=x.shape[1];self.points=x
        labels=np.zeros(len(x),int) if labels is None else np.asarray(labels,int)
        self.labels=labels;self.components=[]
        for k in np.unique(labels):
            a=x[labels==k]
            if len(a)<self.d+2:raise ValueError('Pilot component too small.')
            mean=a.mean(0);std=np.maximum(a.std(0,ddof=1),1e-10)
            z=(a-mean)/std;corr=np.atleast_2d(np.cov(z,rowvar=False))
            corr=.9999*corr+.0001*np.eye(self.d)
            val,U=np.linalg.eigh((corr+corr.T)/2)
            corr=(U*np.maximum(val,1e-6))@U.T
            cov=std[:,None]*corr*std[None,:]*scale**2*(df-2)/df
            L=np.linalg.cholesky((cov+cov.T)/2)
            constant=gammaln((df+self.d)/2)-gammaln(df/2)-.5*self.d*np.log(df*np.pi)-np.log(np.diag(L)).sum()
            self.components.append((float(len(a)/len(x)),mean,L,float(constant),np.flatnonzero(labels==k)))
        self.weights=np.array([c[0] for c in self.components])
    def save(self,path):
        io.atomic_npz(path,points=self.points,labels=self.labels,df=np.array(self.df),
            indices=getattr(self,'indices',np.arange(self.d)),initial_points=getattr(self,'initial_points',self.points),
            weights=self.weights,means=np.stack([c[1] for c in self.components]),
            cholesky=np.stack([c[2] for c in self.components]),constants=np.array([c[3] for c in self.components]))
    @classmethod
    def load(cls,path):
        q=cls.__new__(cls)
        with np.load(path,allow_pickle=False) as z:
            q.points=z['points'].copy();q.labels=z['labels'].copy();q.df=float(z['df']);q.d=q.points.shape[1]
            q.weights=z['weights'].copy();q.indices=z['indices'].copy();q.initial_points=z['initial_points'].copy();q.components=[]
            for k,w in enumerate(q.weights):
                q.components.append((float(w),z['means'][k].copy(),z['cholesky'][k].copy(),float(z['constants'][k]),np.flatnonzero(q.labels==k)))
        return q
    def logpdf(self,v):
        values=[]
        for w,m,L,c,_ in self.components:
            z=solve_triangular(L,np.asarray(v)-m,lower=True,check_finite=False)
            values.append(np.log(w)+c-.5*(self.df+self.d)*np.log1p(z@z/self.df))
        return float(logsumexp(values))
    def draw(self,rng):
        _,m,L,_,_=self.components[int(rng.choice(len(self.components),p=self.weights))]
        return m+L@rng.normal(size=self.d)/np.sqrt(rng.chisquare(self.df)/self.df)
    def initial(self,chain,rng):
        # Starts cover proposal components; no component is declared the true mode.
        ids=self.components[chain%len(self.components)][4]
        return getattr(self,'initial_points',self.points)[int(rng.choice(ids))].copy()

def cluster_profiles(points,indices):
    """Deterministic two-component proposal design, not a mode-identification test."""
    a=points[:,indices];sd=np.maximum(a.std(0),1e-10);z=(a-a.mean(0))/sd
    _,_,vt=np.linalg.svd(z,full_matrices=False);projection=z@vt[0]
    centers=np.stack([z[np.argmin(projection)],z[np.argmax(projection)]])
    for _ in range(50):
        labels=np.argmin(((z[:,None,:]-centers[None,:,:])**2).sum(-1),axis=1)
        if min(np.bincount(labels,minlength=2))<points.shape[1]+2:return np.zeros(len(points),int)
        new=np.stack([z[labels==j].mean(0) for j in range(2)])
        if np.max(np.abs(new-centers))<1e-10:break
        centers=new
    return labels

def verified_pilot(target,cfg,out):
    from stable_sampler import SCIENTIFIC_KEYS
    folder=cfg.get('sampler_pilot_dir','')
    if not folder:return None
    root=Path(folder).resolve();out=Path(out).resolve()
    if root==out:raise ValueError('Pilot and new model output must be separate.')
    path=root/'posterior_parameters.npz';identity=io.read_json(root/'mcmc/target_identity.json')
    model=target.model
    if identity['statistics']!=io.sha(out/'sufficient_statistics.npz') or identity['layout']!=io.clean(model.layout):
        raise ValueError('Pilot statistics/layout do not match; no cross-data pilot reuse.')
    for key in SCIENTIFIC_KEYS:
        if identity['settings'].get(key)!=io.clean(cfg.get(key)):raise ValueError('Pilot scientific settings differ: '+key)
    if not np.allclose(identity['profile_anchors'],model.profile_anchors,rtol=0,atol=1e-12):raise ValueError('Pilot time design differs.')
    for field,name in [('gradient_code','exact_gradient.py'),('likelihood_code','layered_model.py')]:
        if identity[field]!=io.sha(Path(__file__).with_name(name)):raise ValueError('Pilot model code differs: '+name)
    with np.load(path,allow_pickle=False) as z:
        a=z['log_variances']
        if a.ndim!=4 or a.shape[2:]!=(model.G,model.P+len(model.global_mean)):raise ValueError('Pilot dimensions differ.')
        globals_=a[:,:,0,model.P:]
        if not np.array_equal(a[:,:,:,model.P:],np.broadcast_to(globals_[:,:,None,:],a[:,:,:,model.P:].shape)):
            raise ValueError('Pilot globals are not shared.')
        points=np.concatenate([a[:,:,:,:model.P].reshape(*a.shape[:2],-1)[:,:,target.ids],globals_],axis=-1)
        # Uniform deterministic thinning within EVERY original chain; no chain exclusion.
        stride=max(1,int(np.ceil(points.shape[0]*points.shape[1]/cfg.get('sampler_pilot_max_points',8000))))
        points=points[:,::stride,:].reshape(-1,target.d).copy()
    if model.process_knots and len(model.global_mean)>=1+2*model.process_knots:
        indices=np.arange(target.n+1+model.process_knots,target.n+1+2*model.process_knots)
        labels=cluster_profiles(points,indices)
    else:labels=np.zeros(len(points),int)
    # Jointly update added-role dynamics/noise and their shared time profile.
    block=[j for j,flat in enumerate(target.ids) if flat%model.P in (3,4,5) and model.kind[flat//model.P]==0 and model.active[flat//model.P,5]]
    block+=list(np.arange(target.n+1+model.process_knots,target.n+1+2*model.process_knots))
    if not block:block=list(range(target.d))
    block=np.array(sorted(set(block)),int)
    frozen=out/'mcmc/pilot_proposal.npz'
    if frozen.exists():
        old_report=io.read_json(out/'mcmc/pilot_proposal_report.json')
        if old_report.get('proposal_sha256')!=io.sha(frozen):raise ValueError('Frozen proposal file changed; use a new output directory.')
        proposal=StudentMixture.load(frozen)
    else:
        proposal=StudentMixture(points[:,block],labels,df=cfg.get('sampler_jump_df',7.),scale=cfg.get('sampler_jump_scale',1.15))
        proposal.indices=block;proposal.initial_points=points
        proposal.save(frozen)
    io.write_json(out/'mcmc/pilot_proposal_report.json',dict(source=str(path),source_sha256=io.sha(path),
        verified_same_target=True,joint_block_dimension=proposal.d,joint_block_indices=proposal.indices.tolist(),source_chains=int(a.shape[0]),pilot_points=len(points),components=len(proposal.components),
        proposal_sha256=io.sha(frozen),weights=proposal.weights.tolist(),df=proposal.df,scale=cfg.get('sampler_jump_scale',1.15),
        role='Frozen proposal geometry and initial points only. No pilot sample enters retained output.',
        acceptance='Exact independence MH: log p(new)-log p(old)+log q(old)-log q(new).'))
    return proposal

def independence_step(target,v,lp,grad,proposal,rng):
    indices=getattr(proposal,'indices',np.arange(len(v)))
    candidate=np.asarray(v).copy();candidate[indices]=proposal.draw(rng);newlp,newgrad=target.evaluate(candidate)
    if not np.isfinite(newlp):return v,lp,grad,False
    ratio=newlp-lp+proposal.logpdf(np.asarray(v)[indices])-proposal.logpdf(candidate[indices])
    if np.log(rng.uniform())<min(0.,ratio):return candidate,newlp,newgrad,True
    return v,lp,grad,False
