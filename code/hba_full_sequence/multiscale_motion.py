# -*- coding: utf-8 -*-
"""Quality-gated local translations. No likelihood warping or physical labels."""
import numpy as np
from scipy.ndimage import gaussian_filter,minimum_filter
from scipy.signal import correlate

DEFAULTS = dict(spacing=96, patch=64, search=24, context=192,
    scales=[[3,9],[4,12]], min_ncc=.65, min_peak_gap=.05,
    exclusion_radius=8, max_fb=1.5, max_scale_difference=2.5,
    min_clean_fraction=.95, min_texture_sd=1e-4, max_cell_spread=4.)


def patch_from_roi(values,lookup,y,x,size):
    r=size//2;h,w=lookup.shape;out=np.full((size,size),np.nan,'float32')
    y0=max(0,y-r);y1=min(h,y+r);x0=max(0,x-r);x1=min(w,x+r)
    if y1<=y0 or x1<=x0:return out
    ids=lookup[y0:y1,x0:x1];valid=ids>=0
    dest=out[y0-y+r:y1-y+r,x0-x+r:x1-x+r]
    dest[valid]=values[ids[valid]]
    return out


def filtered(a,scale):
    valid=np.isfinite(a)
    if not valid.any():return None,None
    filled=np.where(valid,a,np.median(a[valid])).astype('float32')
    s1,s2=scale
    band=gaussian_filter(filled,s1)-gaussian_filter(filled,s2)
    clean=minimum_filter(valid.astype('uint8'),size=2*int(3*s2)+1,mode='constant',cval=0)
    return band,clean


def match(template,template_clean,search,search_clean,cfg):
    if template_clean.mean()<cfg['min_clean_fraction'] or template.std()<cfg['min_texture_sd']:
        return None
    t=template.astype('float64');t-=t.mean();s=search.astype('float64');ones=np.ones(t.shape)
    total=correlate(s,ones,mode='valid',method='fft')
    squares=correlate(s*s,ones,mode='valid',method='fft')
    num=correlate(s,t,mode='valid',method='fft')
    denom=np.sqrt(np.maximum(squares-total*total/t.size,1e-30)*np.sum(t*t))
    score=num/denom
    clean=correlate(search_clean.astype(float),ones,mode='valid',method='fft')/t.size
    score[(clean<cfg['min_clean_fraction']-1e-7) | ((squares-total*total/t.size)/t.size<cfg['min_texture_sd']**2)]=-np.inf
    if not np.isfinite(score).any():return None
    iy,ix=np.unravel_index(np.argmax(score),score.shape)
    gy,gx=np.indices(score.shape);far=(gy-iy)**2+(gx-ix)**2>=cfg['exclusion_radius']**2
    second=float(np.max(score[far])) if far.any() else -1.
    if not np.isfinite(second):second=-1.
    return int(iy),int(ix),float(score[iy,ix]),float(score[iy,ix]-second)


def estimate(current,previous,cfg):
    half=cfg['patch']//2;center=cfg['context']//2;r=cfg['search']
    results=[]
    for scale in cfg['scales']:
        a,va=filtered(current,scale);b,vb=filtered(previous,scale)
        if a is None or b is None:return None
        sl=slice(center-half,center+half);search=slice(center-half-r,center+half+r)
        forward=match(a[sl,sl],va[sl,sl],b[search,search],vb[search,search],cfg)
        if forward is None:return None
        iy,ix,ncc,gap=forward;dy,dx=iy-r,ix-r
        ys=slice(center-half+dy,center+half+dy);xs=slice(center-half+dx,center+half+dx)
        reverse=match(b[ys,xs],vb[ys,xs],a[search,search],va[search,search],cfg)
        if reverse is None:return None
        ry,rx,reverse_ncc,reverse_gap=reverse;fb=float(np.hypot(ry-r,rx-r))
        results.append([dy,dx,ncc,gap,fb,reverse_ncc,reverse_gap])
    a=np.asarray(results);spread=float(np.max(np.linalg.norm(a[:,:2]-a[0,:2],axis=1)))
    accepted=bool(np.all(a[:,2]>=cfg['min_ncc']) and np.all(a[:,3]>=cfg['min_peak_gap'])
        and np.all(a[:,5]>=cfg['min_ncc']) and np.all(a[:,6]>=cfg['min_peak_gap'])
        and np.all(a[:,4]<=cfg['max_fb']) and spread<=cfg['max_scale_difference']
        and np.all(np.max(np.abs(a[:,:2]),axis=1)<r))
    # Use the less smoothed scale; second scale is an independent scale-consistency check.
    return a[0,:2],accepted,a,spread


def estimate_grid(current,previous,lookup,cfg):
    half=cfg['patch']//2;h,w=lookup.shape
    cy=np.arange(half,h-half+1,cfg['spacing'],dtype='int32')
    cx=np.arange(half,w-half+1,cfg['spacing'],dtype='int32')
    shift=np.full((len(cy),len(cx),2),np.nan,'float32');good=np.zeros(shift.shape[:2],bool)
    quality=np.full((*shift.shape[:2],len(cfg['scales']),7),np.nan,'float32')
    for iy,y in enumerate(cy):
        for ix,x in enumerate(cx):
            if lookup[y,x]<0:continue
            a=patch_from_roi(current,lookup,int(y),int(x),cfg['context'])
            b=patch_from_roi(previous,lookup,int(y),int(x),cfg['context'])
            ans=estimate(a,b,cfg)
            if ans is not None:shift[iy,ix],good[iy,ix],quality[iy,ix],_=ans
    return dict(shift=shift,accepted=good,quality=quality,row_centers=cy,column_centers=cx)


def interpolate(grid,y,x,cfg):
    cy=grid['row_centers'];cx=grid['column_centers'];n=len(y)
    result=np.full((n,2),np.nan,'float32');support=np.zeros(n,bool)
    if len(cy)<2 or len(cx)<2:return result,support
    fy=(y-cy[0])/cfg['spacing'];fx=(x-cx[0])/cfg['spacing']
    iy=np.floor(fy).astype(int);ix=np.floor(fx).astype(int)
    inside=(iy>=0)&(ix>=0)&(iy<len(cy)-1)&(ix<len(cx)-1)
    iy=np.clip(iy,0,len(cy)-2);ix=np.clip(ix,0,len(cx)-2)
    g=grid['accepted'];v=grid['shift']
    vertices=np.stack([v[iy,ix],v[iy+1,ix],v[iy,ix+1],v[iy+1,ix+1]],axis=1)
    all_good=g[iy,ix]&g[iy+1,ix]&g[iy,ix+1]&g[iy+1,ix+1]
    spread=np.zeros(n)
    for a in range(4):
        for b in range(a):spread=np.maximum(spread,np.linalg.norm(vertices[:,a]-vertices[:,b],axis=1))
    support=inside&all_good&(spread<=cfg['max_cell_spread'])
    wy=fy-iy;wx=fx-ix
    weights=np.stack([(1-wy)*(1-wx),wy*(1-wx),(1-wy)*wx,wy*wx],axis=1)
    result[support]=np.sum(vertices[support]*weights[support,:,None],axis=1)
    return result,support
