"""Read saved numerical outputs and regenerate scientific figures without MCMC.

Plots are English; Times New Roman; closed axes; no background grids. Spatial
interquartile ranges and posterior intervals are deliberately kept distinct.
"""
from pathlib import Path
import csv,os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch
REAL_EXPLORATORY=False

def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def val(row,key):
    try:return float(row[key])
    except (ValueError,TypeError,KeyError):return np.nan
def style(font_path=None):
    font_path=font_path or os.environ.get('NEUTRON_FONT_PATH','')
    if font_path:font_manager.fontManager.addfont(font_path);name=font_manager.FontProperties(fname=font_path).get_name()
    else:
        try:p=font_manager.findfont('Times New Roman',fallback_to_default=False)
        except ValueError:raise RuntimeError('Times New Roman not installed. Install it, or set NEUTRON_FONT_PATH to times.ttf; numerical outputs are unaffected.')
        name=font_manager.FontProperties(fname=p).get_name()
    plt.rcParams.update({'font.family':name,'font.size':11,'axes.labelsize':13,'axes.titlesize':12,
        'xtick.labelsize':11,'ytick.labelsize':11,'legend.fontsize':10,'axes.grid':False,
        'axes.spines.top':True,'axes.spines.right':True,'xtick.direction':'in','ytick.direction':'in',
        'xtick.top':True,'ytick.right':True,'axes.linewidth':1.,'lines.linewidth':1.6,
        'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})

def save(fig,folder,name):
    if REAL_EXPLORATORY and not name.startswith('Fig09'):
        fig.suptitle('Exploratory: sampling diagnostics not passed',fontsize=10)
    for ax in fig.axes:
        ax.grid(False)
        if hasattr(ax,'spines'):
            for s in ax.spines.values():s.set_visible(True)
    fig.savefig(folder/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(folder/(name+'.png'),dpi=400,bbox_inches='tight')
    plt.close(fig)

def load_frames(fi):
    result=[]
    for p in sorted(fi.glob('frame_[0-9][0-9][0-9][0-9].npz')):
        with np.load(p,allow_pickle=False) as z:result.append({k:z[k].copy() for k in z.files})
    return result
def extent(f):
    x0,y0,x1,y1=f['bounds_xy_exclusive'];dx,dy=f['pixel_size_mm']
    return [x0*dx,x1*dx,y1*dy,y0*dy]
def image(ax,f,key,cmap,lo,hi):
    cm=plt.get_cmap(cmap).copy();cm.set_bad('white')
    return ax.imshow(f[key],cmap=cm,vmin=lo,vmax=hi,extent=extent(f),origin='upper',interpolation='nearest',rasterized=True)
def spatial_labels(ax,left=True):
    ax.set_xlabel('X position (mm)')
    if left:ax.set_ylabel('Y position (mm)')

def fields_figure(fi,frames,folder):
    n=len(frames);fig,axes=plt.subplots(2,n,figsize=(3*n+1.1,8.9),squeeze=False,layout='constrained')
    for r,(key,cmap,lo,hi,label) in enumerate([('mean','viridis',0,1.5,'Posterior mean attenuation'),('sd','magma',0,.15,'Posterior state SD')]):
        for j,f in enumerate(frames):
            im=image(axes[r,j],f,key,cmap,lo,hi);spatial_labels(axes[r,j],j==0)
            axes[r,j].set_title('(%s) %g s'%(chr(97+r*n+j),float(f['time_seconds'])),loc='left')
        fig.colorbar(im,ax=list(axes[r]),label=label,shrink=.85,pad=.025)
    save(fig,folder,'Fig03_states_and_uncertainty')

def global_figure(fi,folder):
    p=fi/'global_local_metrics.csv'
    if not p.exists():return
    a=rows(p);glob=[r for r in a if r['region']=='all_ROI'];local=[r for r in a if r['region']!='all_ROI' and val(r,'current_pixels')>0]
    if not glob:return
    times=np.array([val(r,'time_seconds') for r in glob]);fig,axs=plt.subplots(2,2,figsize=(10.4,7.0),layout='constrained')
    for ax,key,title,label in zip(axs[0],['mean_attenuation','spatial_sd'],['(a) Mean attenuation','(b) Spatial state variation'],['Mean attenuation','Spatial SD']):
        mid=np.array([val(r,key+'_median') for r in glob]);lo=[val(r,key+'_q025') for r in glob];hi=[val(r,key+'_q975') for r in glob]
        ax.plot(times,mid,color='#286B83');ax.fill_between(times,lo,hi,color='#286B83',alpha=.2)
        ax.set(xlabel='Time (s)',ylabel=label,title=title)
    groups=sorted({int(r['region']) for r in local});mat=np.full((len(groups),len(glob)),np.nan)
    low=[];mid=[];high=[]
    for i,g in enumerate(groups):
        rr=sorted([r for r in local if int(r['region'])==g],key=lambda r:int(r['frame']))
        for r in rr:mat[i,int(r['frame'])-1]=val(r,'fixed_support_change_from_first_median')
        q=rr[-1];low.append(val(q,'fixed_support_change_from_first_q025'));mid.append(val(q,'fixed_support_change_from_first_median'));high.append(val(q,'fixed_support_change_from_first_q975'))
    if groups:
        te=np.r_[times[0]-(times[1]-times[0])/2,(times[:-1]+times[1:])/2,times[-1]+(times[-1]-times[-2])/2]
        scale=max(.05,float(np.nanmax(np.abs(mat))));im=axs[1,0].pcolormesh(te,np.arange(len(groups)+1)-.5,mat,cmap='RdBu_r',vmin=-scale,vmax=scale,shading='flat',rasterized=True)
        axs[1,0].set_ylim(len(groups)-.5,-.5);axs[1,0].set_xlim(times[0],times[-1])
        axs[1,0].set_yticks(range(len(groups)),['G%d'%g for g in groups]);axs[1,0].set(xlabel='Time (s)',ylabel='Parameter group',title='(c) Cumulative decrease')
        fig.colorbar(im,ax=axs[1,0],label='First minus current attenuation',pad=.025)
        mid=np.array(mid);errs=np.maximum(np.array([mid-np.array(low),np.array(high)-mid]),0)
        axs[1,1].errorbar(mid,range(len(groups)),xerr=errs,fmt='o',color='#286B83',capsize=2)
        axs[1,1].set_yticks(range(len(groups)),['G%d'%g for g in groups]);axs[1,1].invert_yaxis()
        axs[1,1].set(xlabel='Endpoint attenuation decrease',ylabel='Parameter group',title='(d) Endpoint decrease (95% CrI)')
    save(fig,folder,'Fig04_global_and_local_evolution')

def geometry_figure(fi,frames,folder):
    p=fi/'geometry_positions.npz'
    if not p.exists():return
    with np.load(p,allow_pickle=False) as z:g={k:z[k] for k in z.files}
    select=frames if len(frames)<=3 else [frames[0],frames[len(frames)//2],frames[-1]]
    if len(select)!=3:return
    fig,axs=plt.subplots(2,3,figsize=(11.0,8.8),layout='constrained');dx,dy=select[0]['pixel_size_mm'];mi=len(g['surface_levels'])//2;mj=len(g['isovalue_levels'])//2
    x=(np.arange(g['surface_median'].shape[-1])+.5)*dx
    for j,f in enumerate(select):
        t=int(f['frame'])-1;im=image(axs[0,j],f,'mean','viridis',0,1.5)
        axs[0,j].plot(x,g['surface_median'][t,mi]+.5*dy,'.',ms=1.5,color='#277E83')
        axs[0,j].plot(x,g['internal_median'][t,mj]+.5*dy,'.',ms=1.5,color='#D18C37')
        axs[0,j].set_title('(%s) %g s'%(chr(97+j),float(f['time_seconds'])),loc='left');spatial_labels(axs[0,j],j==0)
    fig.colorbar(im,ax=list(axs[0]),label='Posterior mean attenuation',shrink=.85,pad=.02)
    times=g['times'];common=g['surface_common_all_levels_columns'];paired=g['paired_common_columns']
    def band(ax,a,color,label):
        if not a.shape[1]:return
        q=np.nanquantile(a,[.25,.5,.75],axis=1);ax.plot(times,q[1],color=color,label=label);ax.fill_between(times,q[0],q[2],color=color,alpha=.15)
    if 'surface_recession_median' in g:
        for j,lev in enumerate(g['surface_levels']):band(axs[1,0],g['surface_recession_median'][:,j][:,common],['#326B9E','#277E83','#D18C37'][j%3],'Offset %.2f'%lev)
    axs[1,0].set(xlabel='Time (s)',ylabel='Surface recession (mm)',title='(d) Common columns: n=%d'%len(common));axs[1,0].legend(frameon=False)
    band(axs[1,1],g['surface_median'][:,mi][:,paired],'#277E83','Surface candidate')
    band(axs[1,1],g['internal_median'][:,mj][:,paired],'#D18C37','Attenuation isovalue')
    axs[1,1].set(xlabel='Time (s)',ylabel='Y position (mm)',title='(e) Paired columns: n=%d'%len(paired));axs[1,1].invert_yaxis();axs[1,1].legend(frameon=False)
    band(axs[1,2],(g['internal_median'][:,mj]-g['surface_median'][:,mi])[:,paired],'#326B9E','Spatial median and IQR')
    axs[1,2].set(xlabel='Time (s)',ylabel='Isovalue minus surface (mm)',title='(f) Difference of position medians')
    save(fig,folder,'Fig05_surface_and_near_surface_positions')

def decrease_figure(fi,frames,folder):
    later=[f for f in frames if int(f['frame'])>1]
    if len(later)<2:return
    later=[later[0],later[-1]];fig,axs=plt.subplots(2,3,figsize=(11.0,9.4),layout='constrained')
    im=image(axs[0,0],frames[0],'mean','viridis',0,1.5);fig.colorbar(im,ax=axs[0,0],label='Mean attenuation',pad=.025,shrink=.8)
    axs[0,0].set_title('(a) Baseline state',loc='left');spatial_labels(axs[0,0])
    for j,f in enumerate(later,1):
        im=image(axs[0,j],f,'decrease','RdBu_r',-1.5,1.5);axs[0,j].set_title('(%s) Decrease: %g s'%(chr(97+j),float(f['time_seconds'])),loc='left');spatial_labels(axs[0,j],False)
    fig.colorbar(im,ax=list(axs[0,1:]),label='Cumulative attenuation decrease',pad=.025,shrink=.8)
    p=fi/'geometry_positions.npz'
    if p.exists():
        with np.load(p,allow_pickle=False) as g:
            s=g['position_support'];times=g['times'];x=(np.arange(s.shape[1])+.5)*later[0]['pixel_size_mm'][0]
            cm=ListedColormap(['#E8EBEF','#2C8D88','#D98B2C','#8C75A2'])
            axs[1,0].pcolormesh(times,x,s.T,cmap=cm,norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4),shading='nearest',rasterized=True)
            supported=np.flatnonzero(np.any(s>0,axis=0))
            if len(supported):axs[1,0].set_ylim(x[supported[0]],x[supported[-1]])
            axs[1,0].legend(handles=[Patch(color=c,label=l) for c,l in zip(cm.colors,['Neither','Surface only','Isovalue only','Both'])],loc='upper center',bbox_to_anchor=(.5,-.19),ncol=2,frameon=False,fontsize=9)
    axs[1,0].set(xlabel='Time (s)',ylabel='X position (mm)',title='(d) Reportable position support')
    for j,f in enumerate(later,1):
        im=image(axs[1,j],f,'probability','viridis',0,1);axs[1,j].set_title('(%s) Probability: %g s'%(chr(100+j),float(f['time_seconds'])),loc='left');spatial_labels(axs[1,j],False)
    fig.colorbar(im,ax=list(axs[1,1:]),label='Pr(decrease > 0.05 | Y)',pad=.025,shrink=.8)
    save(fig,folder,'Fig06_cumulative_decrease_and_probability')

def ppc_figure(fi,folder):
    p=fi/'posterior_predictive_checks.csv'
    if not p.exists():return
    data=[r for r in rows(p) if r['domain']=='original_report_roi'];times={int(r['frame']):val(r,'time_seconds') for r in rows(fi/'frame_times.csv')}
    fig,axs=plt.subplots(2,3,figsize=(11.5,6.4),layout='constrained')
    for j,(name,label) in enumerate([('mean_attenuation','Mean attenuation'),('spatial_sd','Spatial SD'),('adjacent_fixed_coordinate_difference_sd','Time-difference SD')]):
        rr=[r for r in data if r['statistic']==name and np.isfinite(val(r,'observed'))];x=[times[int(r['frame'])] for r in rr]
        y=np.array([val(r,'observed') for r in rr]);mid=np.array([val(r,'replicate_median') for r in rr]);lo=[val(r,'replicate_q025') for r in rr];hi=[val(r,'replicate_q975') for r in rr]
        axs[0,j].fill_between(x,lo,hi,color='#AFC9D3',alpha=.6);axs[0,j].plot(x,mid,color='#326B9E',label='Replicate median (95% interval)');axs[0,j].plot(x,y,color='#222222',label='Observed')
        count=sum(r['inside_95'].lower()=='true' for r in rr);axs[0,j].set(title='(%s) %s: %d/%d inside'%(chr(97+j),label,count,len(rr)),xlabel='Time (s)',ylabel='Statistic value')
        with np.errstate(divide='ignore',invalid='ignore'):bias=100*(mid-y)/y
        axs[1,j].axhline(0,color='#AAB1B7',lw=.8,ls='--');axs[1,j].plot(x,bias,color='#C58B43');axs[1,j].set(xlabel='Time (s)',ylabel='Relative bias (%)',title='(%s) Replicate median bias'%chr(100+j))
    axs[0,0].legend(frameon=False,fontsize=8)
    save(fig,folder,'Fig07_posterior_predictive_checks')

def prediction_figure(real,folder):
    paths=[real/'validation'/s/'prediction_scores.csv' for s in ['interpolation','forecast']]
    if not all(p.exists() for p in paths):return
    fig,axs=plt.subplots(3,2,figsize=(8.6,8.5),layout='constrained')
    for j,p in enumerate(paths):
        rr=[r for r in rows(p) if r['domain']=='original_report_roi'];x=[int(r['frame']) for r in rr]
        for i,(key,label,factor) in enumerate([('RMSE','Observation RMSE',1),('predictive_interval_coverage','95% prediction coverage (%)',100),('mean_predictive_interval_width','Mean 95% interval width',1)]):
            axs[i,j].plot(x,[factor*val(r,key) for r in rr],'-o',ms=3,color=['#326B9E','#C58B43'][j]);axs[i,j].set(xlabel='Held-out frame' if j==0 else 'Predicted frame',ylabel=label)
            if i==1:axs[i,j].axhline(95,color='#AAB1B7',ls='--',lw=.8)
        status=p.parent/'validation_status.json'
        import json
        exploratory=json.loads(status.read_text())['exploratory'] if status.exists() else True
        axs[0,j].set_title(('Held-out reconstruction' if j==0 else 'Future prediction')+('\nExploratory: diagnostic failures' if exploratory else ''))
    save(fig,folder,'Fig08_real_observation_prediction')

def benchmark_figure(broot,folder):
    p=Path(broot)/'benchmark_summary.csv'
    if not p.exists():return
    names={('model_consistent','fit'):'Recovery',('model_consistent','forecast'):'Forecast',
        ('missing_observations','interpolation'):'Missing / held-out',('retreating_texture_stress','fit'):'Moving-texture stress'}
    rr=rows(p);labels=[names.get((r['scenario'],r['task']),r['scenario'])+'\nseed '+r['seed'] for r in rr]
    fig,axs=plt.subplots(2,2,figsize=(11.0,8.2),layout='constrained');x=np.arange(len(rr))
    palette=['#326B9E','#C58B43','#277E83','#8C75A2'];task_order=list(names)
    for r in rr:
        job=Path(broot)/r['job'];key=(r['scenario'],r['task']);color=palette[task_order.index(key)]
        p=job/'state_and_prediction_metrics.csv'
        if p.exists():
            data=[a for a in rows(p) if a['domain']=='analysis_original' and (a['split']=='hidden' or r['task']=='fit')]
            frames=[int(a['frame']) for a in data];label=names[key]+' ('+r['seed']+')'
            axs[0,0].plot(frames,[val(a,'latent_RMSE') for a in data],color=color,label=label)
            axs[0,1].plot(frames,[100*val(a,'latent_pointwise_95_coverage') for a in data],color=color)
        gp=job/'geometry_metrics.csv'
        if gp.exists():
            data=rows(gp);lookup={a['quantity']:a for a in data};qs=['surface','internal','width','surface_speed','internal_speed']
            axs[1,1].plot(range(5),[100*val(lookup.get(q,{}),'conditional_95_coverage') for q in qs],'o-',ms=4,label='Seed '+r['seed'])
    axs[0,0].set(xlabel='Frame',ylabel='State RMSE',title='(a) Latent-state recovery error');axs[0,0].legend(frameon=False,fontsize=8)
    axs[0,1].set(xlabel='Frame',ylabel='95% state coverage (%)',title='(b) Pointwise state-interval coverage',ylim=(0,102));axs[0,1].axhline(95,color='#8A9299',ls='--',lw=1)
    axs[1,0].bar(x,[100*val(r,'mean_frame_latent_95_coverage') for r in rr],color=['#326B9E' if r['sampling_passed'].lower()=='true' else '#C58B43' for r in rr]);axs[1,0].set_xticks(x,labels,rotation=35,ha='right',fontsize=9)
    axs[1,0].set(ylabel='Mean 95% state coverage (%)',title='(c) Scored-frame summary',ylim=(0,102));axs[1,0].axhline(95,color='#8A9299',ls='--',lw=1)
    axs[1,1].set_xticks(range(5),['Surface','Isovalue','Width','Surface\nspeed','Isovalue\nspeed'],fontsize=9)
    axs[1,1].set(ylabel='95% conditional geometry coverage (%)',title='(d) Moving-texture stress',ylim=(0,102));axs[1,1].axhline(95,color='#8A9299',ls='--',lw=1)
    if axs[1,1].lines:axs[1,1].legend(frameon=False,fontsize=9)
    fig.legend(handles=[Patch(color='#326B9E',label='Summary bar: sampling passed'),Patch(color='#C58B43',label='Summary bar: exploratory')],loc='outside lower center',ncol=2,frameon=False)
    import json
    report=Path(broot)/'benchmark_report.json'
    if report.exists() and json.loads(report.read_text()).get('software_check'):
        fig.suptitle('Software check only: reduced benchmark',fontsize=11)
    save(fig,folder,'Fig09_synthetic_state_benchmark')

def evidence_figure(fi,frames,folder):
    later=[f for f in frames if int(f['frame'])>1]
    if len(later)<2:return
    later=[later[0],later[-1]];fig=plt.figure(figsize=(8.5,8.5),layout='constrained');gs=fig.add_gridspec(2,2,height_ratios=[4,1.1]);axs=[fig.add_subplot(gs[0,i]) for i in range(2)];bar=fig.add_subplot(gs[1,:])
    colors=['#4B4B4B','#D66B4B','#5795B3','#E5C85B','#D7D7D7','white'];cm=ListedColormap(colors)
    for ax,f in zip(axs,later):
        a=f['evidence_class'].copy();a[a==255]=5;ax.imshow(a,cmap=cm,norm=BoundaryNorm(np.arange(7)-.5,6),extent=extent(f),origin='upper',interpolation='nearest',rasterized=True);ax.set_title('%g s'%float(f['time_seconds']));spatial_labels(ax)
    stats=[r for r in rows(fi/'pixel_evidence_summary.csv') if r['domain']=='expanded_nonreference'];left=np.zeros(2)
    for name,color in [('strong_decrease_fraction',colors[1]),('below_threshold_fraction',colors[2]),('uncertain_fraction',colors[3]),('unassessable_fraction',colors[0])]:
        values=np.array([next(val(r,name) for r in stats if int(r['frame'])==int(f['frame'])) for f in later])*100
        bar.barh(range(2),values,left=left,color=color)
        for j,v in enumerate(values):
            if v>5:bar.text(left[j]+v/2,j,'%.1f%%'%v,ha='center',va='center',fontsize=10)
        left+=values
    bar.set_yticks(range(2),['%g s'%float(f['time_seconds']) for f in later]);bar.invert_yaxis();bar.set(xlim=(0,100),xlabel='Non-reference analysis-domain fraction (%)')
    fig.legend(handles=[Patch(color=colors[i],label=l) for i,l in [(1,'Strong decrease evidence'),(2,'Strong evidence below threshold'),(3,'Uncertain threshold class'),(0,'Unassessable'),(4,'Reference excluded')]],loc='outside lower center',ncol=2,frameon=False,fontsize=9)
    save(fig,folder,'FigS2_pixel_evidence')

def domain_figure(fi,folder):
    p=fi/'analysis_domains.npz'
    if not p.exists():return
    with np.load(p,allow_pickle=False) as z:d={k:z[k] for k in z.files}
    a=d['parameter_group'].astype(float);a[a<0]=np.nan;dx,dy=d['pixel_size_mm'];x0,y0,x1,y1=d['bounds_xy_exclusive']
    groups=np.unique(a[np.isfinite(a)]).astype(int);n=max(1,int(groups.max())+1)
    fig,ax=plt.subplots(figsize=(5.5,8),layout='constrained');im=ax.imshow(a,cmap=plt.get_cmap('tab20',n),norm=BoundaryNorm(np.arange(n+1)-.5,n),interpolation='nearest',extent=[x0*dx,x1*dx,y1*dy,y0*dy],rasterized=True)
    xx=(np.arange(a.shape[1])+x0+.5)*dx;yy=(np.arange(a.shape[0])+y0+.5)*dy
    for key,col in [('original_mask','#CB8134'),('reference_mask','#8C65A8')]:
        if np.any(d[key]):ax.contour(xx,yy,d[key].astype(float),levels=[.5],colors=[col],linewidths=1)
    for g in groups:
        gy,gx=np.where(a==g);ax.text((np.median(gx)+x0+.5)*dx,(np.median(gy)+y0+.5)*dy,'G%d'%g,ha='center',va='center',fontsize=10,color='black',bbox=dict(facecolor='white',edgecolor='none',alpha=.7,pad=1))
    ax.set(xlabel='X position (mm)',ylabel='Y position (mm)',title='Fixed domains and parameter groups');fig.colorbar(im,ax=ax,label='Parameter group',ticks=groups,shrink=.7)
    save(fig,folder,'FigS3_analysis_domains')

def profile_figure(fi,frames,folder):
    p=fi/'geometry_positions.npz'
    if not p.exists():return
    with np.load(p,allow_pickle=False) as z:g={k:z[k] for k in z.files}
    common=g['paired_common_columns']
    if not len(common):return
    from fronts import field
    columns=common[np.minimum(np.rint(np.array([.2,.5,.8])*(len(common)-1)).astype(int),len(common)-1)]
    selected=frames if len(frames)<=3 else [frames[0],frames[len(frames)//2],frames[-1]]
    fig,axs=plt.subplots(2,3,figsize=(11,7.2),layout='constrained');mi=len(g['surface_levels'])//2;mj=len(g['isovalue_levels'])//2
    for k,f in enumerate(selected):
        x0,y0,x1,y1=f['bounds_xy_exclusive'];dx,dy=f['pixel_size_mm'];t=int(f['frame'])-1
        yy,xx=np.where(np.isfinite(f['mean']));smooth=field(f['mean'][yy,xx],yy,xx,f['mean'].shape,2.)
        ys=(np.arange(smooth.shape[0])+y0+.5)*dy
        color=['#326B9E','#D18C37','#277E83'][k%3]
        for j,col in enumerate(columns):
            local=int(col-x0)
            if not 0<=local<smooth.shape[1]:continue
            v=smooth[:,local];surface=g['surface_median'][t,mi,col]+.5*dy
            dep=ys-surface;take=(dep>=-.3)&(dep<=3)
            axs[0,j].plot(dep[take],v[take],color=color,label='%g s'%float(f['time_seconds']))
            axs[1,j].plot(v,ys,color=color)
            for yyval,marker in [(surface,'o'),(g['internal_median'][t,mj,col]+.5*dy,'^')]:
                yp=(yyval/dy)-y0-.5;lo=int(np.floor(yp));hi=lo+1
                if 0<=lo<hi<len(v) and np.isfinite(v[[lo,hi]]).all():
                    fv=float(np.interp(yp,[lo,hi],v[[lo,hi]]));axs[0,j].plot(yyval-surface,fv,marker,ms=4,color=color,mfc='white');axs[1,j].plot(fv,yyval,marker,ms=4,color=color,mfc='white')
    for j,col in enumerate(columns):
        axs[0,j].set(xlabel='Depth below surface candidate (mm)',ylabel='Smoothed mean attenuation' if j==0 else '',title='X = %.2f mm'%((col+.5)*dx),xlim=(-.3,3))
        axs[1,j].set(xlabel='Smoothed mean attenuation',ylabel='Y position (mm)' if j==0 else '');axs[1,j].invert_yaxis()
    axs[0,0].legend(frameon=False)
    save(fig,folder,'FigS1_near_surface_and_full_depth_profiles')

def make_all(real_output,benchmark_root,font_path=None):
    global REAL_EXPLORATORY
    import json
    real=Path(real_output);folder=real.parent/'publication_figures';folder.mkdir(exist_ok=True);style(font_path)
    dp=real/'model/mcmc_diagnostics.json'
    REAL_EXPLORATORY=dp.exists() and not json.loads(dp.read_text()).get('passed',False)
    fi=real/'figure_inputs'
    if not fi.exists() and not (Path(benchmark_root)/'benchmark_summary.csv').exists():
        raise FileNotFoundError('No completed numerical figure inputs. Run analysis or export first.')
    if fi.exists():
        frames=load_frames(fi)
        if frames:
            fields_figure(fi,frames,folder);geometry_figure(fi,frames,folder);decrease_figure(fi,frames,folder);evidence_figure(fi,frames,folder);profile_figure(fi,frames,folder)
        global_figure(fi,folder);ppc_figure(fi,folder);domain_figure(fi,folder)
    prediction_figure(real,folder);benchmark_figure(benchmark_root,folder)
    print('[PUBLICATION FIGURES]',folder,flush=True)
    return folder
