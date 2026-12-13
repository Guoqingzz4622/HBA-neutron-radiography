# -*- coding: utf-8 -*-
"""Role-specific individual random-walk variance multipliers, not material classes."""
import numpy as np
import common as io

def write(model,samples,diag,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    midpoint=.5*(model.times[:-1]+model.times[1:]);rows=[];scales=[];fig,axes=plt.subplots(2,1,figsize=(9,8),constrained_layout=True)
    for role,name,column,ax in [(0,'original',0,axes[0]),(1,'added',5,axes[1])]:
        increments=samples[:,:,0,model.P+1+role*model.process_knots:model.P+1+(role+1)*model.process_knots]
        logm=np.einsum('tj,cdj->cdt',model.profile_H,np.cumsum(increments,axis=-1));qm=np.quantile(np.exp(logm),[.025,.5,.975],axis=(0,1))
        for t,time in enumerate(midpoint):rows.append(dict(observation_role=name,interval=t+1,start_frame=t+1,end_frame=t+2,time_seconds=time,variance_multiplier_q025=qm[0,t],variance_multiplier_median=qm[1,t],variance_multiplier_q975=qm[2,t]))
        for g in range(model.A):
            if not model.active[g,column]:continue
            q=np.quantile(np.exp(.5*(samples[:,:,g,column,None]+logm)),[.025,.5,.975],axis=(0,1))
            for t,time in enumerate(midpoint):scales.append(dict(observation_role=name,group=g,interval=t+1,time_seconds=time,individual_process_step_SD_q025=q[0,t],individual_process_step_SD_median=q[1,t],individual_process_step_SD_q975=q[2,t],scale='Per median frame interval; actual increment SD multiplies sqrt(dt/median_dt).'))
        ax.plot(midpoint,qm[1],color='#0B3289',lw=2);ax.fill_between(midpoint,qm[0],qm[2],color='#EFAE1E',alpha=.3);ax.axhline(1,color='gray',ls='--')
        ax.set(xlabel='Time (s)',ylabel='Variance multiplier',title=name+' observation role | MCMC '+('PASS' if diag['passed'] else 'FAIL: exploratory'))
    io.write_csv(out/'model/individual_process_time_multiplier.csv',rows);io.write_csv(out/'model/individual_process_time_scales.csv',scales)
    io.save_figure(fig,out/'model/individual_process_time_multiplier.png',dpi=170);plt.close(fig)
    correlation=[]
    if model.increment_correlation=='exponential':
        for role,name in enumerate(['original','added']):
            a=samples[:,:,0,model.P+model.length_offset+role]
            q=np.quantile(np.exp(a),[.025,.5,.975])
            correlation.append(dict(role=name,length_q025=q[0],length_median=q[1],length_q975=q[2],
                unit='median observed frame interval',median_seconds=q[1]*model.clock_unit,
                note='Correlation scale of the discrete individual increment component; not a physical sublimation timescale.'))
    io.write_csv(out/'model/increment_correlation_lengths.csv',correlation)
    io.write_json(out/'model/process_time_profile_scope.json',dict(knots_per_role=model.process_knots,profile_anchors_normalized=model.profile_anchors,
        training_end_frame=model.profile_training_end+1,model='q_g,role(t)=q_g,role*exp(H_mid @ cumulative_delta_role); original/added fixed geometric roles, NOT physical material labels',
        shared_group_path='One common group path h remains shared between the two roles within a group.',reference_structure_unchanged=True,
        role_process_prior='Both role log base variances have original scale priors and separate proper graph priors; role increments independently N(0,0.7^2).',
        increment_correlation=model.increment_correlation,
        covariance='L diag(sqrt(dt exp(f))) C diag(sqrt(dt exp(f))) L.T; C_ij=exp(-abs(mid_i-mid_j)/ell_role)',
        remaining_limits=['Discrete-time covariance model; no unique continuous-time SDE implied','No residual spatial covariance','Large parameter partitions remain','Role masks fixed','No physical ice classifier']))
