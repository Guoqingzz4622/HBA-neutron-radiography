"""Measure the visible sample footprint anew on each native quantitative projection."""
import argparse
from pathlib import Path
import shutil
import tempfile

import numpy as np
import tifffile
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import common as io
from RUN_ORANGE_ROI import orange_limits

OFFSET = .15
SIGMA = 2.
RUN = 4


def detect(image, orange, left, right, scale, offset=OFFSET):
    if image.shape != orange.shape or image.ndim != 2 or not 0 < scale < np.inf or offset <= 0:
        raise ValueError('Invalid frame geometry, scale or response offset.')
    zz = image[:,left:right].astype(float)/scale
    valid = np.isfinite(zz) & (zz > 0)
    a = np.zeros_like(zz)
    a[valid] = -np.log(zz[valid])
    v = ndimage.gaussian_filter(valid.astype(float), SIGMA)
    smooth = np.divide(ndimage.gaussian_filter(a,SIGMA),v,out=np.full_like(a,np.nan),where=v>.6)
    chassis = orange[:,left:right]
    ymin = np.flatnonzero(chassis.any(axis=1))[0]
    band_start,band_stop = max(0,ymin-120),ymin-40
    if band_stop-band_start < 20:
        raise ValueError('Insufficient empty-headspace rows above baseline ROI for this detector.')
    bgraw = np.where(valid[band_start:band_stop],a[band_start:band_stop],np.nan)
    count = np.isfinite(bgraw).sum(axis=0)
    background=np.full(zz.shape[1],np.nan)
    reliable=count>=.9*(band_stop-band_start)
    if reliable.any():
        value=np.nanmedian(bgraw[:,reliable],axis=0)
        mad=np.nanmedian(np.abs(bgraw[:,reliable]-value),axis=0)
        background[reliable]=np.where(mad<=.08,value,np.nan)
    # Replace isolated noisy reference columns with a local valid-column median.
    measured = np.isfinite(background)
    for col in np.flatnonzero(~measured):
        adjacent = background[max(0,col-8):col+9]
        usable = measured[max(0,col-8):col+9]
        if usable.sum() >= 4:
            background[col] = np.median(adjacent[usable])
    def surface(level):
        material = valid & chassis & (smooth >= background[None,:]+level)
        # Retain only components reaching the bottom sample band; detached specks cannot set the top.
        labels,n = ndimage.label(material,structure=np.ones((3,3),bool))
        bottom = np.flatnonzero(chassis.any(axis=1))[-1]+1
        seed=np.unique(labels[max(ymin,bottom-24):bottom]);seed=seed[seed>0]
        attached = np.isin(labels,seed) if len(seed) else np.zeros_like(material)
        starts=np.ones((len(image)-RUN+1,zz.shape[1]),bool)
        for k in range(RUN):
            starts &= attached[k:k+len(starts)]
        found=starts.any(axis=0)
        top=np.full(zz.shape[1],-1,np.int32)
        top[found]=starts[:,found].argmax(axis=0)
        return top
    low,top,high = (surface(level) for level in (.10, offset, .20))
    found = top >= 0
    uncertain = ~measured | (low < 0) | (high < 0) | (high-low > 20)
    # Occupied projected envelope. Internal low-response texture is preserved.
    roi=np.zeros_like(orange)
    roi[:,left:right] = chassis & found[None,:] & (np.arange(len(image))[:,None]>=top) 
    return roi,top,uncertain,(band_start,band_stop)


def make(files, times, frames, mask_file, scale, dest, pixel_size=(.02405,.02405)):
    orange=tifffile.imread(mask_file)>0
    left,right=orange_limits(orange)
    original=orange.copy()
    original[:,:left]=False
    original[:,right:]=False
    tifffile.imwrite(dest/'baseline_orange_straight.tif',original.astype('uint8')*255,compression='deflate')
    for n in ('masks','sample_tiff'): (dest/n).mkdir()
    rows=[];tops=[];uncertainties=[];examples={};joint=None
    selected=sorted({0,(len(frames)-1)//2,len(frames)-1})
    y0=max(0,np.flatnonzero(original.any(1))[0]-65)
    y1=min(len(original),np.flatnonzero(original.any(1))[-1]+2)
    x0=max(0,left-75); x1=min(orange.shape[1],right+75)
    def panel(ax,values,roi,caption,top=None,uncertain=None):
        ax.imshow(values[y0:y1,x0:x1],extent=(x0-.5,x1-.5,y1-.5,y0-.5),cmap='gray',
                  vmin=.20,vmax=1.10,interpolation='nearest')
        sub=roi[y0:y1,x0:x1]
        if sub.any():
            ax.contour(np.arange(x0,x1),np.arange(y0,y1),sub.astype('uint8'),levels=[.5],
                       colors=['#ed8724'],linewidths=1)
        if top is not None:
            show=uncertain & (top>=0)
            ax.scatter(np.arange(left,right)[show],top[show],s=3,color="#13a6db",linewidths=0,zorder=4)
        ax.set(xlim=(x0-.5,x1-.5),ylim=(y1-.5,y0-.5),title=caption,xlabel='Column (px)')
    with PdfPages(dest/'all_frames_QC.pdf') as pdf:
        for j,(path,time,frame) in enumerate(zip(files,times,frames)):
            im=tifffile.imread(path)
            roi,top,uncertain,band=detect(im,orange,left,right,scale)
            masked=im.astype('float32',copy=True)
            good=roi&np.isfinite(im)&(im>0)
            masked[~good]=np.nan
            tifffile.imwrite(dest/'masks'/f'mask_{frame:04d}.tif',roi.astype('uint8')*255,compression='deflate')
            tifffile.imwrite(dest/'sample_tiff'/f'sample_{frame:04d}.tif',masked,compression='deflate')
            tops.append(top);uncertainties.append(uncertain);ok=top>=0
            q=np.quantile(top[ok],[.1,.5,.9]) if ok.any() else (None,)*3
            rows.append(dict(frame=frame,seconds=float(time),detected_columns=int(ok.sum()),
                             unassessed_columns=int((~ok).sum()),review_columns=int((uncertain & ok).sum()),sample_pixels=int(roi.sum()),valid_sample_pixels=int(good.sum()),
                             projected_area_mm2=float(roi.sum())*float(np.prod(pixel_size)),top_row_q10=q[0],top_row_median=q[1],top_row_q90=q[2],
                             mean_observed_response=float(np.mean(-np.log(im[good].astype(float)/scale))) if good.any() else None,
                             input_sha256=io.sha(path)))
            if frame==20:
                joint=roi.copy();start_im=im.copy()
            elif joint is not None:joint &= roi
            if frame==40 and joint is not None:
                pair=joint&np.isfinite(im)&np.isfinite(start_im)&(im>0)&(start_im>0)
                delta=np.log(im[pair].astype(float))-np.log(start_im[pair].astype(float))
                included=[f for f in frames if 20<=f<=40]
                io.write_json(dest/'common_support_20_40.json',dict(frames_used=included,
                    all_interval_frames_present=included==list(range(20,41)),pixels=int(pair.sum()),
                    observed_median_decrease=np.median(delta) if len(delta) else None))
            fig,ax=plt.subplots(figsize=(4.2,6),layout='constrained')
            panel(ax,im/scale,roi,f'Frame {frame}   |   {time:g} s   |   {ok.sum()}/{len(ok)} columns',top,uncertain)
            ax.set_ylabel('Native row (px)');ax.set_xlabel('Column (px)   |   Blue points: review');pdf.savefig(fig,dpi=130);plt.close(fig)
            if j in selected:examples[j]=(im/scale,masked/scale,roi,top,uncertain)
    fig,axes=plt.subplots(2,len(selected),figsize=(3.25*len(selected),8),squeeze=False,sharex=True,sharey=True,layout='constrained')
    for k,j in enumerate(selected):
        im,masked,roi,top,uncertain=examples[j]
        panel(axes[0,k],im,roi,f'Frame {frames[j]}   |   {times[j]:g} s',top,uncertain)
        panel(axes[1,k],masked,roi,'Sample only')
    for ax in axes[:,0]:ax.set_ylabel('Native row (px)')
    fig.supxlabel('Orange: current sample envelope     Blue points: uncertain surface',fontsize=11)
    fig.savefig(dest/'sample_roi_comparison.png',dpi=185);plt.close(fig)
    io.write_csv(dest/'frame_summary.csv',rows)
    io.atomic_npz(dest/'sample_surface.npz',frames=np.array(frames),seconds=np.array(times),columns=np.arange(left,right),
                  top_row=np.asarray(tops),review_column=np.asarray(uncertainties))
    io.write_json(dest/'definition.json',dict(column_start=left,column_stop_exclusive=right,
        orange_sha256=io.sha(mask_file),source_sha256=io.sha(__file__),initial_orange_pixels=int(original.sum()),reference_band_rows=band,
        pixel_size_yx_mm=pixel_size,review_rule='local reference substituted or surface unavailable at 0.10 or 0.20, or threshold spread >20 pixels',offset=OFFSET,gaussian_sigma_px=SIGMA,minimum_consecutive_vertical_pixels=RUN,
        surface='first supported material row connected to lower sample band in each supported column; -1 means unassessed',
        footprint='visible projected sample within fixed orange boundary; internal texture retained; no phase identity',
        timing='Each frame segmented independently; no monotonic top assumption.'))


if __name__=='__main__':
    from settings import SETTINGS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path(SETTINGS['output_dir']).parent/'sample_roi_by_frame')
    opt=p.parse_args()
    files,times,_=io.files_and_times(SETTINGS)
    out=opt.out.resolve()
    if out.exists():p.exit(1,f'Output exists: {out}. Set --out to a new directory.\n')
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(dir=out.parent,prefix='sample_roi_'))
    try:
        make(files,times,list(range(1,len(files)+1)),SETTINGS['roi_mask'],float(SETTINGS['transmission_scale']),tmp,
             (SETTINGS['pixel_size_y_mm'], SETTINGS['pixel_size_x_mm']))
        tmp.rename(out)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    print('[SAMPLE ROI]',out)
