"""Scientific/numerical invariants for correlated increments and external noise data."""
from pathlib import Path
import sys,tempfile,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from threadpoolctl import threadpool_limits
from benchmark_current import model_cfg
from benchmark_settings import BENCHMARK
from layered_model import MarginalModel
from exact_gradient import Target
from noise_calibration import resolve

def check():
    rng=np.random.default_rng(21576);F=10;times=np.cumsum(np.r_[0,rng.uniform(20,45,F-1)])
    layout=dict(kind=[0],analysis_groups=1,reference_parent_groups=[],adjacency=[[0]],role_support=[[True,True]])
    records=[]
    for role in [0,1]:
        Y=rng.normal(.4,.06,(19,F));mean=Y.mean(0);dev=Y-mean
        records.append(dict(group=0,pattern=2**F-1,n=len(Y),mean=mean,scatter=dev.T@dev,noise=np.full(F,role,'uint8')))
    cfg=model_cfg(dict(BENCHMARK,individual_increment_correlation='exponential'),np.ones(F,bool),15)
    m=MarginalModel(records,times,layout,cfg);eta=np.r_[m.mu[0],m.global_mean]
    W=m.increment_covariance(eta,0)
    assert np.linalg.eigvalsh(W).min()>0
    assert np.diag(W,1).min()>0
    eta[m.P+m.length_offset]=-30
    correlated=m.process_rw(eta,0)
    old=MarginalModel(records,times,layout,dict(cfg,individual_increment_correlation='independent'))
    expected=old.process_rw(np.r_[old.mu[0],old.global_mean],0)
    assert np.allclose(correlated,expected,rtol=1e-12,atol=1e-12)
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp)/'calibration.json'
        obj=dict(schema='independent_noise_contrasts_v1',independent_of_fitted_observations=True,
            signal_cancelled_by_design=True,provenance='Synthetic independent repeated acquisition test',
            contrasts=[dict(group=0,role='original',df=1000,sum_squares=.04**2*1000)])
        p.write_text(json.dumps(obj));calcfg=resolve(dict(cfg,noise_calibration_file=str(p)))
        cal=MarginalModel(records,times,layout,calcfg);target=Target(cal)
        v=target.mean+.08*rng.normal(size=target.d);value,grad=target.evaluate(v)
        numeric=np.array([(target.evaluate(v+np.eye(target.d)[i]*1e-5)[0]-target.evaluate(v-np.eye(target.d)[i]*1e-5)[0])/2e-5 for i in range(target.d)])
        error=np.max(np.abs(grad-numeric)/(1+np.abs(numeric)));assert error<3e-5,error
        # The likelihood contribution matches independent Gaussian contrasts.
        row=np.r_[cal.mu[0],cal.global_mean]
        score_cal=cal.group_likelihood(row,0);score_plain=m.group_likelihood(row,0)
        expected=-.5*(1000*row[1]+obj['contrasts'][0]['sum_squares']*np.exp(-row[1]))
        assert abs(score_cal-score_plain-expected)<1e-9
        obj['independent_of_fitted_observations']=False;p.write_text(json.dumps(obj))
        try:resolve(calcfg)
        except ValueError:pass
        else:raise AssertionError('Changed calibration bytes accepted.')
        try:MarginalModel(records,times,layout,dict(cfg,noise_calibration_file=str(p)))
        except ValueError:pass
        else:raise AssertionError('Nonindependent contrasts accepted.')
    print('PASS: irregular-time positive covariance; independent-increment limit; calibrated likelihood and gradient; independent-data and content-hash guards. Gradient relative error:',float(error))

if __name__=='__main__':
    with threadpool_limits(limits=1):check()
