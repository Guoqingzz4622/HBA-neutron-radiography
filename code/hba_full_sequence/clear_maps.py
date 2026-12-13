# -*- coding: utf-8 -*-
"""Independent, fixed-scale panels; native numerical maps remain unchanged."""
import numpy as np
import common as io
from pathlib import Path


def export(maps,yy,xx,shape,times,cfg,out,passed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    from matplotlib.patches import Patch
    from front_export import load_heights
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
                         'axes.labelsize':20,'xtick.labelsize':15,'ytick.labelsize':15,'lines.linewidth':2})
    dy=cfg.get('pixel_size_y_mm') or 1.;dx=cfg.get('pixel_size_x_mm') or 1.
    unit='mm' if cfg.get('pixel_size_y_mm') else 'pixel'
    lookup=np.full(shape,-1,'int32');lookup[yy,xx]=np.arange(len(yy),dtype='int32')
    step=max(1,int(np.ceil(max(shape)/1400)));index=lookup[::step,::step];inside=index>=0;ids=index[inside]
    extent=[0,shape[1]*dx,shape[0]*dy,0];root=out/'clear_maps';root.mkdir(exist_ok=True)
    sur=load_heights(out/'joint_products/surface_summary.csv',len(times),shape[1],cfg['surface_levels'],dy)
    internal=load_heights(out/'joint_products/internal_summary.csv',len(times),shape[1],cfg['internal_levels'],dy)
    status='PASS' if passed else 'FAIL: EXPLORATORY'
    for t in range(len(times)):
        mean=np.asarray(maps['mean'][t]);sd=np.asarray(maps['sd'][t]);layer=np.asarray(maps['layer_type'][t])
        ref=np.asarray(maps['reference_frame'][t]);length=np.asarray(maps['track_length'][t]);valid=np.isfinite(mean)
        earlier=valid&(layer==0)&(ref<t+1)&(length>=2)&np.isfinite(maps['mean'][0])
        support=np.full(len(yy),np.nan);support[valid]=0;support[earlier]=1;support[valid&(layer==1)]=2
        loss=np.asarray(maps['segment_loss_mean'][t]).copy();loss[~earlier]=np.nan
        probability=np.asarray(maps['P_segment_loss'][t]).copy();probability[~earlier]=np.nan
        specs=[('attenuation',mean,'Posterior mean attenuation','Projected attenuation','viridis',cfg['display_attenuation_range']),
               ('uncertainty',sd,'Posterior state uncertainty','Posterior standard deviation','magma',cfg['display_sd_range']),
               ('fixed_coordinate_change',loss,'Fixed-coordinate change from first frame','First minus current attenuation','RdBu_r',[-.15,.15]),
               ('fixed_coordinate_probability',probability,'P(fixed-coordinate decrease > %g)'%cfg['loss_threshold'],'Posterior probability','viridis',[0,1]),
               ('coordinate_observation_support',support,'Fixed-coordinate comparison support; not material classes','',None,None)]
        for name,v,title,label,cmap,limits in specs:
            folder=root/name;folder.mkdir(exist_ok=True)
            image=np.full(index.shape,np.nan,'float32');image[inside]=v[ids]
            fig,ax=plt.subplots(figsize=(8,10));categorical=name=='coordinate_observation_support'
            if categorical:
                colors=['#D7D7D7','#0B3289','#EFAE1E'];cm=ListedColormap(colors);cm.set_bad('white')
                ax.imshow(image,cmap=cm,norm=BoundaryNorm([-.5,.5,1.5,2.5],3),extent=extent,interpolation='nearest')
                handles=[Patch(facecolor=c,label=s) for c,s in zip(colors,['No observed first-frame reference','First and current coordinate observed','Fixed reference layer'])]
                fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.01),frameon=False,fontsize=12)
                fig.subplots_adjust(left=.15,right=.96,top=.90,bottom=.19)
            else:
                cm=plt.get_cmap(cmap).copy();cm.set_bad('white')
                im=ax.imshow(image,cmap=cm,vmin=limits[0],vmax=limits[1],extent=extent,interpolation='nearest')
                fig.colorbar(im,ax=ax,shrink=.80,pad=.04,label=label)
                fig.subplots_adjust(left=.15,right=.87,top=.90,bottom=.12)
                finite=np.isfinite(v);fraction=float(np.mean((v[finite]<limits[0])|(v[finite]>limits[1]))) if finite.any() else np.nan
                foot='Outside display range: %.2f%% | Native numerical TIFs unchanged'%(100*fraction)
                if name.startswith('fixed_coordinate_'):foot+='\nBlank: no first/current coordinate comparison'
                fig.text(.5,.025,foot,ha='center',fontsize=10)
            if name=='attenuation':
                x=(np.arange(shape[1])+.5)*dx
                ax.plot(x,(sur[t,len(cfg['surface_levels'])//2]+.5)*dy,color='#00B7BF',label='Surface: relative offset %g'%cfg['surface_levels'][len(cfg['surface_levels'])//2])
                ax.plot(x,(internal[t,len(cfg['internal_levels'])//2]+.5)*dy,color='#E69F00',label='Attenuation isovalue: %g'%cfg['internal_levels'][len(cfg['internal_levels'])//2])
                ax.legend(loc='upper right',frameon=False,fontsize=10)
            ax.set(xlabel='X (%s)'%unit,ylabel='Y (%s; downward positive)'%unit,
                   title='%s\nFrame %d | Sampling %s | PPC assessed separately'%(title,t+1,status))
            io.save_figure(fig,folder/('%04d.png'%(t+1)),dpi=180,bbox_inches='tight');plt.close(fig)
        print('[CLEAR MAPS] %d/%d; same numerical fields, fixed display scales'%(t+1,len(times)),flush=True)
