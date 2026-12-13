# -*- coding: utf-8 -*-
from pathlib import Path
import csv
import numpy as np
from PIL import Image,ImageDraw
from skimage.measure import find_contours
import common as io
from fronts import field
from legacy_export import _sample_index,_gray


def load_heights(path,F,W,levels,dy):
    a=np.full((F,len(levels),W),np.nan)
    with path.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['median']:
                k=levels.index(float(row['level']));a[int(row['frame'])-1,k,int(row['column'])]=float(row['median'])/dy
    return a


def export_fronts(mean,yy,xx,shape,times,cfg,out,passed):
    root=out/'front_previews';root.mkdir(exist_ok=True);cont=out/'mean_contours';cont.mkdir(exist_ok=True)
    lookup=np.full(shape,-1,'int32');lookup[yy,xx]=np.arange(len(yy));index=_sample_index(lookup,cfg['preview_max_side']);dy=cfg.get('pixel_size_y_mm') or 1.
    sur=load_heights(out/'joint_products/surface_summary.csv',len(times),shape[1],cfg['surface_levels'],dy)
    internal=load_heights(out/'joint_products/internal_summary.csv',len(times),shape[1],cfg['internal_levels'],dy)
    sx=index.shape[1]/shape[1];sy=index.shape[0]/shape[0]
    # One common display scale, preserving frame comparisons.
    lo,hi=cfg['display_attenuation_range']
    for t in range(len(times)):
        a=field(mean[t],yy,xx,shape,cfg['front_smoothing_sigma_pixels']);saved={}
        from domain_geometry import masks
        search,_=masks(cfg,shape);a[~search]=np.nan
        valid=np.isfinite(a)
        for k,level in enumerate(cfg['internal_levels']):
            for j,line in enumerate(find_contours(a,level,mask=valid)):
                saved['level_%02d_contour_%05d'%(k,j)]=line.astype('float32')
        io.atomic_npz(cont/('contours_%04d.npz'%(t+1)),levels=cfg['internal_levels'],**saved)
        rgb=_gray(np.asarray(mean[t]),index,lo,hi);im=Image.fromarray(rgb);d=ImageDraw.Draw(im)
        # Draw only adjacent valid column pairs: never connect across undefined gaps.
        for arr,color in [(sur[t,len(cfg['surface_levels'])//2],(0,180,220)),(internal[t,len(cfg['internal_levels'])//2],(245,150,25))]:
            ok=np.isfinite(arr[:-1])&np.isfinite(arr[1:])
            for x in np.flatnonzero(ok):d.line([(x*sx,arr[x]*sy),((x+1)*sx,arr[x+1]*sy)],fill=color,width=2)
        banner=Image.new('RGB',(max(im.width,600),im.height+58),'white');banner.paste(im,(0,58));d=ImageDraw.Draw(banner)
        d.text((5,5),'Frame %d | MCMC %s | provisional operational fronts'%(t+1,'PASS' if passed else 'FAIL: EXPLORATORY'),fill='black')
        d.text((5,23),'Cyan: background-relative surface; orange: absolute attenuation isovalue',fill='black')
        d.text((5,40),'Mean contours saved separately; no physical ice label',fill='black');banner.save(root/('front_%04d.png'%(t+1)))
    io.write_json(cont/'README.json',dict(scope='All mean-field isocontours, including closed/multiple components; not posterior front tracks.',levels=cfg['internal_levels'],coordinates='row,column in original pixel grid',source='Gaussian-smoothed posterior mean; same attenuation units at every frame'))
