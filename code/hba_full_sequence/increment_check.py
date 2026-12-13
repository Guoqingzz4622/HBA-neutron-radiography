# -*- coding: utf-8 -*-
import numpy as np
import common as io

def write_check(model,samples,out):
    chosen=[(c,int(d)) for c in range(len(samples)) for d in np.linspace(0,samples.shape[1]-1,8,dtype=int)];rows=[]
    for g in range(model.G):
        for L in sorted(set(len(r['idx']) for r in model.records[g])):
            if L<2:continue
            rr=[r for r in model.records[g] if len(r['idx'])==L and r['n']>1]
            if not rr:continue
            observed=0.;den=0.;pred=np.zeros(len(chosen))
            Ks=[model.group_likelihood(samples[c,d,g],g,True)[1] for c,d in chosen]
            for r in rr:
                idx=r['idx'];D=np.diff(np.eye(L),axis=0);w=int(r['n'])-1
                observed+=float(np.trace(D@r['scatter'][np.ix_(idx,idx)]@D.T));den+=w*(L-1)
                for j,((c,d),K) in enumerate(zip(chosen,Ks)):
                    eta=samples[c,d,g];K=model.covariance_for_roles(model.group_likelihood(eta,g,True),r['noise'][idx]);C=K[np.ix_(idx,idx)]+np.diag(model.noise(eta,g,r['noise'][idx]));pred[j]+=w*np.trace(D@C@D.T)
            pred/=den;rows.append(dict(group=g,layer='reference' if model.kind[g] else 'analysis',observations_per_track=L,pooled_df=den,observed_variance=observed/den,predicted_variance_mean=pred.mean(),predicted_variance_min=pred.min(),predicted_variance_max=pred.max(),scope='Within cohort centered marginal increments; same-data check, not validation'))
    io.write_csv(out/'increment_moment_check.csv',rows)
    # Cohort-centering removes the shared h path. Keep roles and adjacent
    # calendar intervals separate; gaps must not masquerade as adjacent frames.
    lag_rows=[];D=np.diff(np.eye(model.F),axis=0)
    for g in range(model.G):
        for role in [0] if model.kind[g] else [0,1]:
            rr=[r for r in model.records[g] if len(r['idx'])==model.F and r['n']>1
                and int(r['noise'][0])==role]
            df=sum(int(r['n'])-1 for r in rr)
            if not df:continue
            S=sum((r['scatter'] for r in rr),np.zeros((model.F,model.F)))/df
            obs=D@S@D.T;pred=[]
            for c,d in chosen:
                eta=samples[c,d,g]
                C=model.individual_covariance(eta,g,role)+np.diag(model.noise(eta,g,np.full(model.F,role)))
                pred.append(np.diag(D@C@D.T,k=1))
            q=np.quantile(pred,[.025,.5,.975],axis=0)
            for t in range(model.F-2):
                lag_rows.append(dict(group=g,role='reference' if model.kind[g] else ('added' if role else 'original'),
                    first_increment=t+1,second_increment=t+2,pooled_df=df,observed_covariance=obs[t,t+1],
                    parameter_q025=q[0,t],parameter_median=q[1,t],parameter_q975=q[2,t],
                    scope='Marginal cohort-centered moment; parameter range is NOT a PPC acceptance interval. Complete-calendar cohorts only.'))
    io.write_csv(out/'adjacent_increment_covariance_check.csv',lag_rows)
