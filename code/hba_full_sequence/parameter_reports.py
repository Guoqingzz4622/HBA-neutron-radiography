# -*- coding: utf-8 -*-
import numpy as np
import common as io
from layered_model import NAMES

def write(model,samples,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'axes.labelsize':20,'legend.fontsize':18,'lines.linewidth':2})
    ids=model.flat_active;P=model.prior_precision[np.ix_(ids,ids)];marg=np.diag(np.linalg.inv(P));prior_sd=dict(zip(ids,np.sqrt(marg)))
    folder=out/'traces';folder.mkdir(exist_ok=True);rows=[];stride=max(1,samples.shape[1]//1200)
    for g in range(model.G):
        active=np.flatnonzero(model.active[g])
        if not len(active):continue
        fig,axes=plt.subplots(len(active),1,figsize=(11,max(4,2.7*len(active))),sharex=True,squeeze=False)
        for ax,j in zip(axes[:,0],active):
            name=model.parameter_name(g,j)
            v=samples[:,:,g,j];q=np.quantile(v,[.025,.5,.975]);rows.append(dict(group=g,coordinate='log_'+name,prior_mean=model.mu[g,j],prior_sd=prior_sd[g*model.P+j],posterior_mean=v.mean(),posterior_sd=v.std(ddof=1),posterior_q025=q[0],posterior_median=q[1],posterior_q975=q[2]))
            for c in range(len(v)):ax.plot(np.arange(v.shape[1])[::stride],v[c,::stride],alpha=.7,label='Chain %d'%(c+1))
            ax.set_title(name,loc='left',fontsize=13);ax.set_ylabel('log variance')
        axes[0,0].legend(frameon=False,ncol=min(4,len(samples)),fontsize=13);axes[-1,0].set_xlabel('Retained iteration');fig.tight_layout();io.save_figure(fig,folder/('group_%03d.png'%g),dpi=130);plt.close(fig)
    global_names=model.global_names()
    fig,axes=plt.subplots(len(global_names),1,figsize=(11,2.7*len(global_names)),sharex=True,squeeze=False)
    for k,name in enumerate(global_names):
        v=samples[:,:,0,model.P+k];q=np.quantile(v,[.025,.5,.975]);rows.append(dict(group='global',coordinate=name,prior_mean=model.global_mean[k],prior_sd=model.global_sd[k],posterior_mean=v.mean(),posterior_sd=v.std(ddof=1),posterior_q025=q[0],posterior_median=q[1],posterior_q975=q[2]))
        ax=axes[k,0]
        for c in range(len(v)):ax.plot(np.arange(v.shape[1])[::stride],v[c,::stride],label='Chain %d'%(c+1))
        ax.set_title(name,loc='left',fontsize=12)
    axes[0,0].legend(frameon=False,ncol=4,fontsize=12);axes[-1,0].set_xlabel('Retained iteration');fig.tight_layout();io.save_figure(fig,folder/'global_process_parameters.png',dpi=150);plt.close(fig)
    io.write_csv(out/'prior_posterior_parameters.csv',rows)
