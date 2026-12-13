# -*- coding: utf-8 -*-
"""Full-calendar fixed-coordinate field; explicit baseline/candidate model mode."""
from pathlib import Path
import time,shutil,warnings,zipfile
import numpy as np
import tifffile
import common as io
import layered_model as bayes
import layered_dataset
from base_defaults import SETTINGS as DEFAULTS
from release_meta import RELEASE,model_id,description,source_hashes

NEW_DEFAULTS=dict(prior_added_observation_sd=.02,prior_reference_observation_sd=.02,
    prior_reference_shared_sd=.03,reference_level_mean=0.,reference_level_sd=1.,
    noise_role_log_variance_sd=2.,prior_reference_individual_step_sd=.01)


def separate(src,out):
    if src==out or src in out.parents or out in src.parents:raise ValueError('Use a NEW output directory outside old source trees.')


def prepare(settings,overrides,out):
    bayes.backend();out=Path(out);mode=settings['input_mode']
    if mode=='v56_cache':
        src=Path(settings['v56_source_dir']).resolve();separate(src,out)
        old=io.read_json(src/'run_identity.json');report=io.read_json(src/'fit_review_report.json')
        if not report.get('completed') or str(report.get('version'))!='5.6' or not all(old['train']):raise ValueError('Requires completed all-frame V5.6 fixed-coordinate source.')
        ss=dict(old['settings']);ss.update(settings);cfg=dict(old['model'])
        rp=Path(settings.get('raw_cache_override') or old['settings']['cache_raw_path'])
        geo=Path(settings.get('geometry_cache_override') or old['settings']['cache_geometry_path'])
        for p,key in [(rp,'raw_sha256'),(geo,'geometry_sha256')]:
            if not p.is_file() or io.sha(p)!=old['settings'][key]:raise ValueError('Missing/changed exact old cache: '+str(p))
        raw=np.load(rp,mmap_mode='r',allow_pickle=False)
        with np.load(geo,allow_pickle=False) as z:
            yy,xx,gid,adj,times=[z[k].copy() for k in ['yy','xx','group','adjacency','times']];shape=tuple(map(int,z['shape']))
        folder=out/'geometry_v57';folder.mkdir(exist_ok=True)
        for name in ['report_roi.tif','surface_search_roi.tif','model_roi.tif','background_band.tif']:
            p=src/'geometry_v56'/name
            expected=[v for k,v in old['settings']['domain_mask_hashes'].items() if str(k).replace('\\','/').rsplit('/',1)[-1]==name]
            if len(expected)!=1 or io.sha(p)!=expected[0]:raise ValueError('Old fixed mask changed: '+name)
            dest=folder/name
            if dest.exists() and io.sha(dest)!=expected[0]:raise ValueError('New fixed mask changed.')
            if not dest.exists():shutil.copyfile(p,dest)
        # Old accepted trajectories are never used for the new likelihood or validation fitting.
        ss['motion_supplement_source']=str(settings.get('motion_segments_override') or old['settings'].get('motion_supplement_source',''))
        if 'motion_source_manifest_sha256' in old['settings']:ss['motion_source_manifest_sha256']=old['settings']['motion_source_manifest_sha256']
        ss['source_v56_identity_sha256']=io.sha(src/'run_identity.json')
        ss['full_statistics_source_dir']=str(src)
        ss.update(roi_mask=str(folder/'model_roi.tif'),report_roi_mask=str(folder/'report_roi.tif'),
            surface_search_roi_path=str(folder/'surface_search_roi.tif'),surface_background_band_path=str(folder/'background_band.tif'),
            domain_mask_hashes={str(folder/n):io.sha(folder/n) for n in ['report_roi.tif','surface_search_roi.tif','model_roi.tif','background_band.tif']})
        print('[REUSE DATA ONLY] exact V5.6 fixed-coordinate paths/statistics; NEW temporal-process posterior',flush=True)
    elif mode=='images':
        from domain_geometry import prepare as domains
        from data_io import prepare as images
        ss=domains(settings,out);cfg=dict(DEFAULTS)
        for key in ['input_dir','roi_mask','expected_frames','transmission_scale','times_file','fallback_dt_seconds','allow_fixed_dt','parameter_tile_pixels']:cfg[key]=ss[key]
        cfg.update(output_dir=str(out/'input_cache'),motion_review=False)
        (out/'input_cache').mkdir(exist_ok=True)
        raw,yy,xx,gid,boxes,adj,times,shape,files=images(cfg,out/'input_cache')
        rp=out/'input_cache/cache/attenuation_roi.npy';geo=out/'input_cache/cache/geometry.npz'
        if settings.get('motion_supplement',True):
            # Supplement only: optional NEW accepted matches, not likelihood connections.
            ss['motion_supplement_source']=str(out/'motion_tracks/segments')
        else:ss['motion_supplement_source']=''
    else:raise ValueError("input_mode must be 'v56_cache' or 'images'.")
    ss.pop('max_track_observations',None)
    cfg.update(NEW_DEFAULTS);cfg.update(overrides);cfg.update(output_dir=str(out),warm_start_posterior='',trajectory_design='fixed_coordinate_full_calendar')
    from noise_calibration import resolve
    cfg=resolve(cfg)
    if not cfg.get('learn_initial_velocity_scale',True):raise ValueError('Global initial velocity scale remains inferred.')
    for key,value in [('directional_slice_every',10),('additional_scalar_every',10),('curvature_refresh_every',500)]:cfg.setdefault(key,value)
    if cfg['chains']<2 or cfg['draws']<40 or cfg['max_rhat']>1.01 or cfg['min_ess']<100:raise ValueError('Keep original convergence gate; >=2 chains, >=40 retained draws.')
    if len(times)!=settings['expected_frames'] or raw.shape!=(len(times),len(yy)) or np.any(np.diff(times)<=0):raise ValueError('Input shape/times mismatch.')
    ss.update(raw_sha256=io.sha(rp),geometry_sha256=io.sha(geo),cache_raw_path=str(rp),cache_geometry_path=str(geo),
        trajectory_design='fixed_coordinate_full_calendar',old_target_samples_combined=False)
    return raw,yy,xx,gid,adj,times,shape,cfg,ss


def target(out,ss,cfg,train):
    ident=io.clean(dict(version=RELEASE,settings=ss,model=dict(cfg,training_mask=np.asarray(train,bool).tolist()),train=train,sources=source_hashes()));p=out/'run_identity.json'
    if p.exists() and io.read_json(p)!=ident:raise ValueError('Code/settings changed: choose a new output directory for the changed target.')
    io.write_json(p,ident)


def fit(raw,yy,xx,gid,shape,ss,out,train,times,adj,cfg):
    cfg=dict(cfg,training_mask=np.asarray(train,bool).tolist())
    if not np.all(train):
        cfg['sampler_initialization_posterior']=''
        cfg['portable_posterior']=''
        cfg['sampler_pilot_dir']=''
    report=tifffile.imread(ss['report_roi_mask'])>0;band=tifffile.imread(ss['surface_background_band_path'])>0
    if ss.get('full_statistics_source_dir') and np.all(train):
        records,layout,folder=cached_records(ss,out,raw)
    else:
        records,layout=layered_dataset.build(raw,yy,xx,gid,adj,report,band,out,train,int(ss['pixel_chunk']));folder=out/'segments'
    cfg['segment_source_dir']=str(folder);model=bayes.MarginalModel(records,times,layout,cfg)
    samples=bayes.fit(model,cfg,out/'model');io.atomic_npz(out/'model/posterior_parameters.npz',log_variances=samples,active_parameters=model.active,layer_kind=model.kind)
    diag=bayes.diagnostics(samples,cfg,out/'model',model)
    from parameter_reports import write
    write(model,samples,out/'model')
    from increment_check import write_check
    write_check(model,samples,out/'model')
    if not diag['passed']:warnings.warn('MCMC FAIL: retain exploratory output; no gate relaxation.')
    return model,samples,diag


def next_run(settings,overrides):
    out=Path(settings['output_dir']).resolve();out.mkdir(parents=True,exist_ok=True)
    with io.lock(out):
        start=time.perf_counter();print('[VERSION]', RELEASE, description(overrides), flush=True)
        print('[FIT SCOPE] every finite observation ONCE; no motion-based likelihood splitting',flush=True)
        raw,yy,xx,gid,adj,times,shape,cfg,ss=prepare(settings,overrides,out)
        train=np.ones(len(times),bool);target(out,ss,cfg,train)
        model,samples,diag=fit(raw,yy,xx,gid,shape,ss,out,train,times,adj,cfg)
        # Always make a compact sampler review before expensive posterior field export.
        with zipfile.ZipFile(out/'sampler_diagnostic_review.zip','w',zipfile.ZIP_DEFLATED) as z:
            for p in (out/'model').rglob('*'):
                is_trace=p.is_file() and p.suffix=='.png' and 'traces' in p.parts
                is_summary=p.is_file() and p.name in ['mcmc_diagnostics.json','diagnostic_parameters.csv','initialization_report.json','pilot_proposal_report.json','prior_posterior_parameters.csv','completed.json'] and 'segments' not in p.parts
                if is_trace or is_summary:
                    z.write(p,str(p.relative_to(out)))
            z.write(out/'run_identity.json','run_identity.json')
        print('[SAMPLER REVIEW]',out/'sampler_diagnostic_review.zip',flush=True)
        if cfg.get('require_sampling_pass',False) and not diag['passed']:
            io.write_json(out/'sampling_gate.json',dict(passed=False,diagnostics=diag,formal_fields_exported=False))
            raise RuntimeError('Sampling gate FAILED. New chains and sampler_diagnostic_review.zip retained. Formal state/geometry exports stopped; no gate relaxation.')
        io.write_json(out/'sampling_gate.json',dict(passed=bool(diag['passed']),diagnostics=diag))
        from fit_review import run
        run(model,samples,raw,yy,xx,gid,times,shape,ss,out,diag)
        from process_report import write as process_write
        process_write(model,samples,diag,out)
        from ppc_comparison import write as compare_ppc
        compare_ppc(ss,out)
        from statistics_ppc import write as statistics_check
        statistics_check(model,samples,out/'model',cfg.get('statistics_ppc_draws',128))
        io.write_json(out/'fit_review_report.json',dict(completed=True,version=RELEASE,seconds_this_call=time.perf_counter()-start,
            frames=len(times),model_domain_pixels=len(yy),diagnostics=diag,new_mcmc=not bool(cfg.get('portable_posterior')),verified_precomputed_posterior=bool(cfg.get('portable_posterior')),old_target_samples_combined=False,old_samples_combined=False,
            same_target_initialization_only=bool(cfg.get('sampler_initialization_posterior')) and not bool(cfg.get('portable_posterior')),
            all_observations_once=True,active_parameters=int(model.active.sum())+len(model.global_mean),process_time_knots=model.process_knots,process_roles=2,process_time_coefficients=2*model.process_knots,full_field_exported=False,full_geometry_exported=False,benchmark=False,
            independent_prediction_completed=False,trajectory_design='fixed_coordinate_full_calendar',
            limitation='Model check candidate. Fixed-coordinate change includes occupancy/thickness/motion; not physical ice loss.'))
        packet(out,'review_packet.zip');print('[DONE FIT REVIEW]',out,flush=True);print('[SEND]',out/'review_packet.zip',flush=True)


def export_all(model,samples,raw,yy,xx,gid,times,shape,cfg,ss,out,diag):
    from segment_reconstruction import reconstruct
    from legacy_export import export
    from products import joint_products
    from front_export import export_fronts
    from clear_maps import export as clear_export
    from motion_supplement import prepare as motion_prepare
    motion_prepare(raw,yy,xx,gid,shape,ss,out)
    maps=reconstruct(model,samples,raw,ss,out);export(raw,maps,yy,xx,shape,times,cfg,ss,diag,out)
    joint_products(model,samples,raw,yy,xx,gid,shape,times,ss,out)
    export_fronts(maps['mean'],yy,xx,shape,times,ss,out,diag['passed'])
    clear_export(maps,yy,xx,shape,times,dict(ss,loss_threshold=cfg['loss_threshold']),out,diag['passed'])
    from motion_supplement import summarize
    summarize(out,times,ss)
    io.write_json(out/'processing_report.json',dict(completed=True,version=RELEASE,frames=len(times),model_domain_pixels=len(yy),
        diagnostics=diag,all_observations_once=True,physical_ice_classifier=False,benchmark=False,
        trajectory_design='fixed_coordinate_full_calendar',motion='Postprocessing only; no additional likelihood',
        limits=['Fixed ROI and reference band','Group-shared dynamics, not a full spatial state process','Gaussian conditional spatial independence',
            'Nonmonotonic Eulerian response; motion/occupancy/thickness remain part of signal','No calibrated ice mass or true 3D front',
            'Operational front speeds rely on same-column height correspondence']))
    packet(out,'review_packet.zip')


def run(settings,overrides):
    next_run(settings,overrides)
    from RUN_EXPORT_REFIT import run as recover
    recover(settings['output_dir'])


def validate(settings,overrides,validation):
    from validation import score
    root=Path(settings['output_dir']).resolve()/'validation';root.mkdir(parents=True,exist_ok=True)
    with io.lock(root):
        raw,yy,xx,gid,adj,times,shape,cfg,ss=prepare(settings,overrides,root)
        a=np.ones(len(times),bool);frames=np.asarray(validation['interpolation_holdout_frames'],int)
        if np.any((frames<=1)|(frames>=len(times))) or len(set(frames))!=len(frames):raise ValueError('Holdouts must be unique interior one-based frame IDs.')
        a[frames-1]=False;b=np.arange(len(times))<validation['forecast_train_frames']
        for name,train in [('interpolation',a),('forecast',b)]:
            if train.sum()<4 or train.all():raise ValueError('Need >=4 training and >=1 hidden frames.')
            out=root/name;out.mkdir(exist_ok=True);fcfg=dict(cfg,warm_start_posterior='',sampler_initialization_posterior='',portable_posterior='')
            target(out,ss,fcfg,train)
            model,samples,diag=fit(raw,yy,xx,gid,shape,ss,out,train,times,adj,fcfg)
            score(model,samples,raw,train,validation,out,yy,xx,ss)
            io.write_json(out/'validation_status.json',dict(diagnostics=diag,exploratory=not diag['passed'],motion_supplement_used=False))
        packet(root,'validation_review.zip');print('[SEND]',root/'validation_review.zip',flush=True)


def packet(out,name):
    with zipfile.ZipFile(out/name,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if not p.is_file() or p.suffix.lower() not in ('.json','.csv','.png'):continue
            rel=p.relative_to(out)
            if any(v in rel.parts for v in ['input_cache','segments','motion_tracks','motion_pairs','validation']):continue
            if p.name.startswith('draw_') or p.name=='identity.json':continue
            if p.suffix=='.png' and ('previews' in rel.parts or 'front_previews' in rel.parts) and not any(k in p.stem for k in ['0001','0020','0039','0040']):continue
            if p.suffix=='.png' and 'clear_maps' in rel.parts and p.stem not in ['0001','0020','0039','0040']:continue
            z.write(p,str(rel))


def cached_records(ss,out,raw):
    src=Path(ss['full_statistics_source_dir']);p=src/'model/sufficient_statistics.npz'
    marker=io.read_json(src/'segments/completed.json');target_=io.read_json(src/'model/mcmc/target_identity.json')
    if target_['version']!='FIXED-COORDINATE-COLLAPSED-BAYES-5.6':raise ValueError('Only exact V5.6 fixed-coordinate cache may be reused.')
    if io.sha(p)!=target_['statistics'] or io.sha(p)!=marker['statistics_sha256'] or not marker.get('partition_verified'):
        raise ValueError('Source sufficient statistics changed.')
    if io.read_json(src/'model/layer_layout.json')!=target_['layout']:raise ValueError('Source parameter layout changed.')
    folder=Path(target_['settings']['segment_source_dir'])
    if marker.get('fixed_coordinate_paths')!=raw.shape[1]:raise ValueError('Source paths are not full fixed-coordinate paths.')
    for j,item in enumerate(marker['shards']):
        if io.sha(folder/item['name'])!=item['sha256']:raise ValueError('Source fixed-coordinate shard changed.')
        if (j+1)%500==0 or j+1==len(marker['shards']):print('[VERIFY FIXED CACHE] %d/%d'%(j+1,len(marker['shards'])),flush=True)
    if sum(int(np.isfinite(row).sum()) for row in raw)!=int(marker['training_observations']):raise ValueError('Source observation count changed.')
    (out/'segments').mkdir(exist_ok=True);(out/'model').mkdir(exist_ok=True)
    for old,new in [(p,out/'model/sufficient_statistics.npz'),(src/'model/layer_layout.json',out/'model/layer_layout.json'),(src/'segments/completed.json',out/'segments/completed.json')]:
        if new.exists() and io.sha(new)!=io.sha(old):raise ValueError('Existing new cache differs from source.')
        if not new.exists():shutil.copyfile(old,new)
    return layered_dataset.load(p),io.read_json(src/'model/layer_layout.json'),folder
