# -*- coding: utf-8 -*-
"""Operational image interfaces. Heights are y-down; no physical ice identity."""
import numpy as np
from scipy.ndimage import gaussian_filter,binary_propagation,map_coordinates


def field(values,yy,xx,shape,sigma):
    a=np.zeros(shape,'float32');v=np.zeros(shape,'float32');good=np.isfinite(values)
    a[yy[good],xx[good]]=values[good];v[yy[good],xx[good]]=1
    if sigma>0:
        num=gaussian_filter(a,sigma);den=gaussian_filter(v,sigma)
        a=np.divide(num,den,out=np.full(shape,np.nan,'float32'),where=den>1e-6)
    a[v==0]=np.nan
    return a


def crossings(v,level):
    ok=np.isfinite(v[:-1])&np.isfinite(v[1:])&(v[:-1]<level)&(v[1:]>=level)
    k=np.flatnonzero(ok)
    return k+(level-v[k])/(v[k+1]-v[k])


def surface(a,level,run):
    valid=np.isfinite(a);low=valid&(a<level);seed=np.zeros_like(valid)
    columns=np.flatnonzero(valid.any(0));top=np.argmax(valid,axis=0)
    seed[top[columns],columns]=low[top[columns],columns]
    air=binary_propagation(seed,mask=low)
    h=np.full(a.shape[1],np.nan);status=np.zeros(a.shape[1],'uint8')
    # 0 no ROI; 1 boundary found; 2 top censored; 3 absent/ambiguous.
    for x in columns:
        if not air[top[x],x]:status[x]=2;continue
        cand=crossings(a[:,x],level);accepted=[]
        for y in cand:
            j=int(np.floor(y));end=j+1+run
            if air[j,x] and end<=len(a) and np.all(np.isfinite(a[j+1:end,x])&(a[j+1:end,x]>=level)):accepted.append(y)
        if len(accepted)==1:h[x]=accepted[0];status[x]=1
        else:status[x]=3
    return h,status,air


def internal(a,level,surface_height,surface_status,exclusion):
    h=np.full(a.shape[1],np.nan);status=np.zeros(a.shape[1],'uint8');valid=np.isfinite(a)
    for x in np.flatnonzero(valid.any(0)):
        # A top-censored material surface provides an ROI-edge lower bound only.
        if surface_status[x] not in (1,2):status[x]=4;continue
        anchor=surface_height[x] if surface_status[x]==1 else np.flatnonzero(valid[:,x])[0]
        hits=crossings(a[:,x],level);hits=hits[hits>anchor+exclusion]
        if len(hits)==1:h[x]=hits[0];status[x]=1
        elif len(hits)>1:status[x]=3
        else:status[x]=2
    return h,status


def normal_width(a,height,low,high,cfg):
    dy=cfg.get('pixel_size_y_mm') or 1.;dx=cfg.get('pixel_size_x_mm') or 1.
    gy,gx=np.gradient(a.astype(float),dy,dx);out=np.full(len(height),np.nan)
    step=cfg['normal_ray_step_pixels']*min(dx,dy);radius=cfg['normal_ray_radius_pixels']*min(dx,dy)
    s=np.arange(-radius,radius+step*.5,step)
    for x in np.flatnonzero(np.isfinite(height)):
        y=height[x];grad=np.array([map_coordinates(gy,[[y],[x]],order=1,mode='constant',cval=np.nan)[0],map_coordinates(gx,[[y],[x]],order=1,mode='constant',cval=np.nan)[0]])
        norm=np.linalg.norm(grad)
        if not np.isfinite(norm) or norm<1e-10:continue
        ny,nx=grad/norm;v=map_coordinates(a,[y+s*ny/dy,x+s*nx/dx],order=1,mode='constant',cval=np.nan)
        lo=crossings(v,low);hi=crossings(v,high)
        if len(lo)!=1 or len(hi)!=1:continue
        l=np.interp(lo[0],np.arange(len(s)),s);r=np.interp(hi[0],np.arange(len(s)),s)
        i=int(np.floor(lo[0]));j=int(np.ceil(hi[0]))
        if l<=0<=r and r>l and np.isfinite(v[max(0,i):min(len(v),j+1)]).all():out[x]=r-l
    return out


def speed(heights,times,cfg):
    """Height-graph normal speed, central space difference; no gap interpolation."""
    dy=cfg.get('pixel_size_y_mm') or 1.;dx=cfg.get('pixel_size_x_mm') or 1.
    result=np.full_like(heights,np.nan,dtype=float)
    if heights.shape[-1]<3:return result
    for t in range(1,len(times)):
        a=heights[t-1];b=heights[t];mid=(a+b)*.5
        slope=np.full_like(mid,np.nan);slope[...,1:-1]=(mid[...,2:]-mid[...,:-2])*dy/(2*dx)
        delta=b-a;ok=np.isfinite(slope)&np.isfinite(delta)&(np.abs(delta)<=cfg['front_max_step_pixels'])
        result[t][ok]=delta[ok]*dy/(times[t]-times[t-1])/np.sqrt(1+slope[ok]**2)
    return result


def analyze(state,yy,xx,shape,times,cfg):
    F=len(times);W=shape[1];sur=np.full((F,len(cfg['surface_levels']),W),np.nan,'float32');inter=np.full((F,len(cfg['internal_levels']),W),np.nan,'float32')
    low_area=np.zeros((F,len(cfg['surface_levels'])));high_area=np.zeros((F,len(cfg['internal_levels'])))
    ss=np.zeros(sur.shape,'uint8');si=np.zeros(inter.shape,'uint8');width=np.full((F,W),np.nan,'float32')
    middle=len(cfg['surface_levels'])//2;imiddle=len(cfg['internal_levels'])//2
    from domain_geometry import masks,background_profile
    search,band=masks(cfg,shape)
    background=np.full((F,W),np.nan,'float32');background_mad=np.full((F,W),np.nan,'float32')
    background_supported=np.zeros((F,W),'uint8')
    for t in range(F):
        a=field(state[t],yy,xx,shape,cfg['front_smoothing_sigma_pixels'])
        a[~search]=np.nan
        b,good,mad=background_profile(a,search,band,cfg)
        background[t]=b;background_mad[t]=mad;background_supported[t]=good
        relative=a-b[None,:]
        for k,lev in enumerate(cfg['surface_levels']):
            sur[t,k],ss[t,k],air=surface(relative,lev,cfg['front_min_material_run_pixels'])
            # Unsupported reference columns are missing, not "no ROI" or material.
            ss[t,k,search.any(axis=0)&~good]=4
            low_area[t,k]=air.sum()
            if k==middle:central_air=air
        for k,lev in enumerate(cfg['internal_levels']):high_area[t,k]=np.sum(np.isfinite(a)&~central_air&(a>=lev))
        for k,lev in enumerate(cfg['internal_levels']):inter[t,k],si[t,k]=internal(a,lev,sur[t,middle],ss[t,middle],cfg['surface_exclusion_pixels'])
        width[t]=normal_width(a,inter[t,imiddle],min(cfg['internal_levels']),max(cfg['internal_levels']),cfg)
    pixel_area=(cfg.get('pixel_size_y_mm') or 1.)*(cfg.get('pixel_size_x_mm') or 1.)
    return dict(surface_low_area=low_area*pixel_area,internal_above_area=high_area*pixel_area,surface=sur,internal=inter,surface_status=ss,internal_status=si,width=width,
                background_reference=background,background_mad=background_mad,background_supported=background_supported,
                surface_recession=(sur-sur[0:1])*(cfg.get('pixel_size_y_mm') or 1.),internal_displacement=(inter-inter[0:1])*(cfg.get('pixel_size_y_mm') or 1.),
                surface_speed=speed(sur,times,cfg),internal_speed=speed(inter,times,cfg))
