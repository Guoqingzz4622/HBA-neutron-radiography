"""Validate dependencies, quantitative input, clocks and separated output."""
from pathlib import Path
import importlib,shutil,sys
import numpy as np
import common as io
def check(settings,mcmc,out=None):
    for name in ['numpy','scipy','tifffile','PIL','matplotlib','threadpoolctl','arviz']:
        try:importlib.import_module(name)
        except Exception as e:raise RuntimeError('Dependency '+name+' unavailable: '+str(e)+'; install requirements.txt') from e
    import tifffile
    src=Path(settings['input_dir']).expanduser().resolve()
    roi=Path(settings['roi_mask']).expanduser().resolve()
    root=Path(out or settings['output_dir']).expanduser().resolve()
    if not src.is_dir():raise FileNotFoundError('Corrected transmission folder not found: '+str(src))
    if not roi.is_file():raise FileNotFoundError('Original report ROI not found: '+str(roi))
    if root==src or src in root.parents or root in src.parents:
        raise ValueError('Output must be separate from the input image tree.')
    if settings.get('input_mode')!='images':raise ValueError('This release uses standalone quantitative TIFF input.')
    if settings['transmission_scale']<=0:raise ValueError('Transmission scale must be positive.')
    if mcmc.get('sampler_pilot_dir'):
        pilot=Path(mcmc['sampler_pilot_dir'])
        for name in ['posterior_parameters.npz','mcmc/target_identity.json']:
            if not (pilot/name).is_file():raise FileNotFoundError('Same-target pilot missing: '+str(pilot/name)+'; check SAMPLER_PILOT_DIR in CONFIG.py')
        if pilot.resolve()==(root/'model').resolve():raise ValueError('New output must be separate from pilot.')
    files,times,origin=io.files_and_times(settings)
    mask=tifffile.imread(roi)>0
    if mask.ndim!=2 or not mask.any():raise ValueError('Original ROI must be nonempty 2D.')
    summaries=[]
    for i,p in enumerate(files):
        with tifffile.TiffFile(p) as tf:
            if len(tf.series)!=1 or tuple(tf.series[0].shape)!=mask.shape:
                raise ValueError('Each input must be one 2D quantitative frame matching ROI: '+p.name)
        if i in {0,len(files)//2,len(files)-1}:
            im=tifffile.imread(p);v=np.asarray(im[mask],float)/settings['transmission_scale']
            v=v[np.isfinite(v)&(v>0)]
            if not len(v):raise ValueError('No positive finite transmission in ROI: '+p.name)
            summaries.append(dict(frame=i+1,positive_transmission_median=float(np.median(v)),
                                  transmission_q01_q99=np.quantile(v,[.01,.99])))
    if mcmc['chains']!=4 or mcmc['warmup']<1500 or mcmc['draws']<8000:
        raise ValueError('Standard real run requires 4 chains, >=1500 warm-up, >=8000 retained draws.')
    if mcmc['max_rhat']>1.01 or mcmc['min_ess']<100:raise ValueError('Do not relax diagnostic gates.')
    counts=[settings['joint_draws'],settings['review_parameter_draws'],mcmc['prediction_parameter_draws']]
    if len(set(counts))!=1 or counts[0]<32 or counts[0]%mcmc['chains']:
        raise ValueError('Postprocessing draw counts must agree and be a multiple of chains, >=32.')
    root.mkdir(parents=True,exist_ok=True)
    free=shutil.disk_usage(root).free/1024**3
    result=dict(python=sys.version,frames=len(files),shape=mask.shape,original_roi_pixels=int(mask.sum()),
        time_origin=origin,relative_times_seconds=times-times[0],span_seconds=float(times[-1]-times[0]),
        dt_min_median_max_seconds=[float(np.min(np.diff(times))),float(np.median(np.diff(times))),float(np.max(np.diff(times)))],
        input_quantity='Corrected quantitative transmission; attenuation computed internally',
        selected_input_summaries=summaries,free_disk_GiB=free,model_mode=mcmc['individual_increment_correlation'],
        note='Preflight checks input structure, not physical correctness of calibration.')
    io.write_json(root/'preflight_report.json',result)
    print('[PREFLIGHT]',len(files),'frames; shape',mask.shape,'; time source:',origin,flush=True)
    print('[OUTPUT]',root,'; free disk GiB',round(free,1),flush=True)
    if free<12:print('[DISK NOTE] Full maps, cached paths and joint products may need more than 12 GiB.',flush=True)
    return result
