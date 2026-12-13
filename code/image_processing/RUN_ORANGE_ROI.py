"""Straighten both sides of the original orange sample ROI before inference."""
import argparse
from pathlib import Path
import tempfile
import shutil
import os

import numpy as np
import tifffile
import common as io
from domain_geometry import infer_search_mask


def orange_limits(report):
    """Find straight sides inside the original ROI, independently of image intensity."""
    rows=np.flatnonzero(report.any(axis=1))
    if len(rows)<4:
        raise ValueError('The orange ROI is empty or too short.')
    body=rows[len(rows)//4:3*len(rows)//4]
    left0=int(np.median(np.argmax(report[body],axis=1)))
    right0=int(np.median(report.shape[1]-1-np.argmax(report[body,::-1],axis=1)))
    top=report.argmax(axis=0)
    continuous=report.any(axis=0) & (report.sum(axis=0)==rows[-1]-top+1)
    candidates=np.flatnonzero(continuous & (np.arange(report.shape[1])>=left0)
                             & (np.arange(report.shape[1])<=right0))
    if len(candidates)<2:
        raise ValueError('Cannot locate two continuous side columns inside this ROI.')
    return int(candidates[0]),int(candidates[-1]+1)


def domains(report, search, left, right):
    if report.shape!=search.shape or report.ndim!=2 or not 0<=left<right<=report.shape[1]:
        raise ValueError('Invalid native frame or lateral limits [left,right).')
    strip=np.zeros(report.shape,bool)
    strip[:,left:right]=True
    keep_report=report & strip
    keep_search=search & strip
    if not keep_report.any() or not keep_search.any():
        raise ValueError('Selected limits do not intersect both original domains.')
    return strip,keep_report,keep_search


def write_mask(path,mask):
    if path.exists():
        if not np.array_equal(tifffile.imread(path)>0,mask):
            raise ValueError('Existing mask differs: '+str(path))
        return
    tmp=path.with_name(path.stem+'.tmp.tif')
    tifffile.imwrite(tmp,mask.astype('uint8')*255,compression='deflate')
    os.replace(tmp,path)


def prepare(files,times,frames,report,search,left,right,dest,save_examples=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    dest.mkdir(parents=True,exist_ok=True)
    strip,r,s=domains(report,search,left,right)
    for fname,mask in [('keep_strip',strip),('report_roi',r),('surface_search_roi',s)]:
        write_mask(dest/(fname+'.tif'),mask)
    selected=sorted({0,(len(files)-1)//2,len(files)-1})
    lo,hi=.20,1.1
    xmin=max(0,left-160)
    xmax=min(report.shape[1],right+150)
    ys=np.flatnonzero(report.any(axis=1))
    ymin=max(0,int(ys.min())-60)
    ymax=min(report.shape[0],int(ys.max())+2)
    region=np.s_[ymin:ymax,xmin:xmax]
    extent=(xmin-.5,xmax-.5,ymax-.5,ymin-.5)
    def show(ax, image, mask, title):
        ax.imshow(image[region],extent=extent,cmap='gray',vmin=lo,vmax=hi,interpolation='nearest')
        ax.contour(np.arange(xmin,xmax),np.arange(ymin,ymax),mask[region].astype('uint8'),
                   levels=[.5],colors=['#e67817'],linewidths=1)
        ax.set(xlim=extent[:2],ylim=extent[2:],xlabel='Column (px)',title=title)
    rows=[]
    with PdfPages(dest/'orange_outline_all_frames.pdf') as pdf:
        fig,axes=plt.subplots(1,len(selected)+1,figsize=(3*(len(selected)+1),6.3),
                              sharey=True,layout='constrained')
        axes[0].set_ylabel('Row (px)')
        for j,(path,t,fr) in enumerate(zip(files,times,frames)):
            a=tifffile.imread(path)
            if a.shape!=report.shape:
                raise ValueError('Image/ROI geometry mismatch: '+str(path))
            valid=np.isfinite(a)&(a>0)
            rows.append(dict(frame=fr,seconds=float(t),old_roi_pixels=int(report.sum()),new_roi_pixels=int(r.sum()),
                             old_valid_pixels=int((report&valid).sum()),new_valid_pixels=int((r&valid).sum())))
            panel,ax=plt.subplots(figsize=(5,6),layout='constrained')
            show(ax,a,r,f'Corrected orange ROI   |   Frame {fr}, {t:g} s')
            ax.set_ylabel('Row (px)')
            pdf.savefig(panel,dpi=135);plt.close(panel)
            if j in selected:
                if j==0:show(axes[0],a,report,'Original orange ROI')
                masked=a.astype('float32',copy=True)
                masked[~r]=np.nan
                show(axes[selected.index(j)+1],masked,r,f'Frame {fr}   |   {t:g} s')
                if save_examples:
                    tifffile.imwrite(dest/f'interior_{fr:04d}.tif',masked,compression='deflate')
        fig.supxlabel('Original outline at left. Corrected fixed sample ROI in the three panels at right. Same transmission scale.',fontsize=9)
        fig.savefig(dest/'orange_sidewalls.png',dpi=200)
        plt.close(fig)
    io.write_csv(dest/'coverage.csv',rows)
    if 20 in frames and 40 in frames:
        frames=list(frames)
        a=tifffile.imread(files[frames.index(20)]).astype(float)
        b=tifffile.imread(files[frames.index(40)]).astype(float)
        ok=report & np.isfinite(a) & np.isfinite(b) & (a>0) & (b>0)
        diff=np.full(a.shape,np.nan)
        diff[ok]=np.log(b[ok])-np.log(a[ok])
        row=[]
        for name,mask in [('original',report),('orange_straight',r)]:
            vals=diff[ok&mask]
            row.append(dict(domain=name,paired_pixels=len(vals),observed_mean_decrease=vals.mean() if len(vals) else None,
                            observed_median_decrease=np.median(vals) if len(vals) else None))
        io.write_csv(dest/'observed_frame20_to40.csv',row)
    io.write_json(dest/'mask_definition.json',dict(shape=list(r.shape),column_first=left,column_last_inclusive=right-1,
        original_reporting_pixels=int(report.sum()),retained_reporting_pixels=int(r.sum()),retained_search_pixels=int(s.sum()),
        retained_reporting_fraction=float(r.sum()/report.sum()),images_checked=[dict(frame=fr,seconds=float(t),name=path.name,sha256=io.sha(path)) for fr,t,path in zip(frames,times,files)],
        scope='Fixed original orange ROI intersected with its continuous vertical sides. Search/background for surface inference is stored separately.'))
    return dest


def main():
    import CONFIG as conf
    from settings import SETTINGS,MCMC,TAG
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit',action='store_true',help='Fit a fresh model in the new domain and reconstruct internal fronts')
    args=p.parse_args()
    old=Path(conf.OUTPUT_ROOT).resolve()
    report=tifffile.imread(SETTINGS['roi_mask'])>0
    if report.shape!=(2048,1668):
        p.error('This study uses native 2048 rows by 1668 columns. Supply the original cropped sequence/ROI.')
    left,right=orange_limits(report)
    new=old.with_name(old.name+f'_orangeROI_x{left}_{right}')
    search,_,_=infer_search_mask(report,SETTINGS)
    old_real=Path(SETTINGS['output_dir'])
    if (old_real/'run_identity.json').exists():
        saved=io.read_json(old_real/'run_identity.json')['settings']
        from domain_geometry import verify_domains
        verify_domains(saved)
        if not np.array_equal(report,tifffile.imread(saved['report_roi_mask'])>0):
            raise ValueError('Original ROI differs from the previous fit.')
        search=tifffile.imread(saved['surface_search_roi_path'])>0
    files,times,_=io.files_and_times(SETTINGS)
    new.mkdir(parents=True,exist_ok=True)
    qc=new/'mask_check'
    with io.lock(new):
        prepare(files,times,range(1,len(files)+1),report,search,left,right,qc)
        print('[QC]',qc/'orange_outline_all_frames.pdf',flush=True)
        if not args.fit:return
        # A changed likelihood requires new data, statistics, chains and surface summary.
        conf.OUTPUT_ROOT=str(new)
        real=new/TAG/'real'
        SETTINGS.update(roi_mask=str(qc/'report_roi.tif'),surface_search_mask=str(qc/'surface_search_roi.tif'),
                        output_dir=str(real))
        MCMC.update(sampler_pilot_dir='',sampler_initialization_posterior='',portable_posterior='')
        from runner import main as run
        run('real')
        from RUN_INTERNAL_FRONTS import analyze
        dest=real/'figure_inputs'/'orange_internal_fronts'
        if dest.exists():print('[EXISTING]',dest);return
        with io.lock(real):
            tmp=Path(tempfile.mkdtemp(dir=dest.parent,prefix='core_work_'))
            try:
                analyze(real,tmp,.95,2,9,.5)
                tmp.rename(dest)
            finally:
                if tmp.exists():shutil.rmtree(tmp)
        print('[REVIEW]',dest/'review_internal_fronts.zip',flush=True)


if __name__=='__main__':main()
