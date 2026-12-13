# -*- coding: utf-8 -*-
"""Small end-to-end images -> MCMC -> native maps/fronts -> export recovery.
Short chains intentionally fail unchanged gates; this is a software test only.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,tifffile
from threadpoolctl import threadpool_limits
from scipy.special import expit
from settings import SETTINGS,MCMC
from workflow import run
from RUN_EXPORT_REFIT import run as export_again
import common as io

def check(destination):
    root=Path(destination).resolve();images=root/'frames';images.mkdir(parents=True,exist_ok=True)
    H,W,F=32,24,8;yy,xx=np.indices((H,W));rng=np.random.default_rng(73)
    roi=np.zeros((H,W),'uint8');roi[10:,2:-2]=1;tifffile.imwrite(root/'roi.tif',roi)
    for t in range(F):
        attenuation=.04+.65*expit((yy-10-5*t/(F-1))/.7)+rng.normal(0,.02,(H,W))
        tifffile.imwrite(images/('%04d.tif'%(t+1)),np.exp(-attenuation).astype('float32'))
    ss=dict(SETTINGS,input_mode='images',input_dir=str(images),roi_mask=str(root/'roi.tif'),output_dir=str(root/'output'),
        expected_frames=F,allow_fixed_dt=True,fallback_dt_seconds=37.,parameter_tile_pixels=64,motion_supplement=False,
        review_frames=[1,4,7,8],review_parameter_draws=8,joint_draws=32,pixel_chunk=64,
        surface_search_x_bounds=[2,W-2],surface_search_y_bounds=[0,H],surface_background_inset_pixels=0,
        surface_background_band_pixels=6,surface_background_x_sigma_pixels=1.,surface_background_max_mad=.08,
        front_smoothing_sigma_pixels=.6,front_min_material_run_pixels=2,surface_exclusion_pixels=1,
        normal_ray_radius_pixels=6,normal_ray_step_pixels=.5,preview_max_side=100)
    mc=dict(MCMC,portable_posterior='',sampler_pilot_dir='',sampler_initialization_posterior='',require_sampling_pass=False,chains=2,warmup=50,draws=40,prediction_parameter_draws=8,checkpoint_every=25)
    run(ss,mc);out=root/'output';sha=io.sha(out/'model/posterior_parameters.npz')
    export_again(out);assert io.sha(out/'model/posterior_parameters.npz')==sha
    report=io.read_json(out/'processing_report.json');assert report['completed'] and report['frames']==F
    assert list(out.rglob('*.tif')) and list(out.rglob('*.png'))
    print('PASS: standalone TIFF+ROI -> exact stats -> new MCMC -> whole-frame/native/geometry export -> export-only recovery with unchanged posterior SHA. Short-chain FAIL retained.')
if __name__=='__main__':
    destination=sys.argv[1] if len(sys.argv)>1 else str(Path(__file__).resolve().parents[1]/'software_check_output')
    with threadpool_limits(limits=1):check(destination)
