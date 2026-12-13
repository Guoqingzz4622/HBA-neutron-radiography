# -*- coding: utf-8 -*-
import numpy as np
from multiscale_motion import interpolate


def supported_motion(grid,y,x,cfg):
    shift,good=interpolate(grid,y,x,cfg);mode=good.astype('uint8')
    cy=grid['row_centers'];cx=grid['column_centers']
    if not len(cy) or not len(cx):return shift,mode
    iy=np.clip(np.rint((y-cy[0])/cfg['spacing']).astype(int),0,len(cy)-1)
    ix=np.clip(np.rint((x-cx[0])/cfg['spacing']).astype(int),0,len(cx)-1)
    radius=min(cfg['patch']//2,cfg['spacing']//2)
    core=(np.abs(y-cy[iy])<radius)&(np.abs(x-cx[ix])<radius)&grid['accepted'][iy,ix]&~good
    shift[core]=grid['shift'][iy[core],ix[core]];mode[core]=2
    return shift,mode


def unique_previous(q,eligible,cost):
    ids=np.flatnonzero(eligible)
    if not len(ids):return ids
    order=np.lexsort((ids,cost[ids],q[ids]));chosen=ids[order]
    return chosen[np.r_[True,np.diff(q[chosen])!=0]]
