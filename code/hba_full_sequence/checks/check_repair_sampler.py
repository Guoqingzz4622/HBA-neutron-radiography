"""Kernel checks on known targets; they do not validate the real experiment."""
from pathlib import Path
import sys,json,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.stats import multivariate_t
from scipy.special import logsumexp
from pilot_proposal import StudentMixture,independence_step
from stable_sampler import mala

def check():
 rng=np.random.default_rng(621)
 cov=np.array([[1.,.85],[.85,1.]])
 pilot=np.r_[rng.multivariate_normal([-4,0],cov,4000),rng.multivariate_normal([4,0],cov,4000)]
 q=StudentMixture(pilot,np.repeat([0,1],4000))
 for v in [np.array([0.,0.]),np.array([-4.,1.]),np.array([6.,-2.])]:
  expected=logsumexp([np.log(w)+multivariate_t.logpdf(v,loc=m,shape=L@L.T,df=q.df)for w,m,L,c,ids in q.components])
  assert abs(q.logpdf(v)-expected)<1e-11
 with tempfile.TemporaryDirectory() as td:
  path=Path(td)/'proposal.npz';q.save(path);restored=StudentMixture.load(path)
  assert q.logpdf(np.array([1.,2.]))==restored.logpdf(np.array([1.,2.]))
 # Deliberately unequal true weights, unlike the 50:50 pilot proposal.
 inv=np.linalg.inv(cov);means=np.array([[-4.,0.],[4.,0.]])
 class Target:
  def evaluate(self,v):
   delta=v-means;ll=np.log([.8,.2])-.5*np.einsum('ki,ij,kj->k',delta,inv,delta)
   lp=logsumexp(ll);resp=np.exp(ll-lp)
   return float(lp),np.sum(resp[:,None]*(-delta@inv),axis=0)
 target=Target();v=pilot[-1].copy();lp,grad=target.evaluate(v);draws=[];accepted=0
 for i in range(26000):
  v,lp,grad,ok=independence_step(target,v,lp,grad,q,rng);accepted+=ok
  # Composition with MALA is also invariant; both kernels use the same target.
  v,lp,grad,_=mala(target,v,lp,grad,np.linalg.cholesky(cov),.5,rng)
  if i>=2000:draws.append(v.copy())
 draws=np.array(draws);right=float(np.mean(draws[:,0]>0));mean=draws.mean(0)
 assert abs(right-.2)<.025,(right,mean)
 assert np.max(np.abs(mean-[-2.4,0]))<.15,mean
 # Conditional block independence MH: untouched coordinates stay fixed.
 class ThreeDimensional:
  def evaluate(self,v):return -.5*float(v@v),-v
 q.indices=np.array([0,2]);v3=np.array([1.,1.234,2.]);lp3,gg3=ThreeDimensional().evaluate(v3)
 for _ in range(50):
  v3,lp3,gg3,_=independence_step(ThreeDimensional(),v3,lp3,gg3,q,rng)
  assert v3[1]==1.234
 del q.indices
 # Fixed proposal + RNG/state restore must reproduce the exact next sequence.
 state=rng.bit_generator.state;start=v.copy();startlp=lp;startgrad=grad.copy();r1=[]
 for _ in range(12):v,lp,grad,_=independence_step(target,v,lp,grad,q,rng);r1.append(v.copy())
 rng.bit_generator.state=state;v=start;lp=startlp;grad=startgrad;r2=[]
 for _ in range(12):v,lp,grad,_=independence_step(target,v,lp,grad,q,rng);r2.append(v.copy())
 assert np.array_equal(r1,r2)
 result=dict(student_t_density_matches_scipy=True,unequal_weight_mixture_recovered=True,
   expected_right_weight=.2,estimated_right_weight=right,expected_mean=[-2.4,0.],estimated_mean=mean.tolist(),
   independence_acceptance=accepted/26000,rng_resume_exact=True,real_data_convergence_tested=False)
 print(json.dumps(result,indent=2));return result
if __name__=='__main__':check()
