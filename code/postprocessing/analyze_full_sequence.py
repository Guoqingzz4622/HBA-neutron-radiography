"""Read verified original joint-reconstruction fields; preserve the full orange sample."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent / 'model'))
import common as io
from conditioning import factors
from layered_dataset import load
from layered_model import MarginalModel
from release_meta import source_hashes


OUT = Path(__file__).resolve().parent.parent
ROOT = OUT.parent
REAL = ROOT / 'real'
ROI = ROOT / 'sample_roi_by_frame_20261129_c9d4f5f79b'
CROP = ROI / 'orange_crop_20261130_115232_568789'
LATE = ROOT / 'posterior_common_sample_25_40_20261130_89bbe026'
TRACKED = {}


def register(path):
    p = Path(path)
    st = p.stat()
    TRACKED.setdefault(str(p), dict(bytes=st.st_size, mtime_ns=st.st_mtime_ns))
    return p


def sha(path):
    p = register(path)
    result = hashlib.sha256()
    with p.open('rb') as stream:
        for b in iter(lambda: stream.read(1048576), b''):
            result.update(b)
    return result.hexdigest()


def read_json(path):
    return json.loads(register(path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    with register(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    io.write_csv(path, rows)


def image(path):
    return tifffile.imread(register(path))


def available(values):
    return np.isfinite(values)


def mask_values(values, mask, dtype='float32'):
    result = np.full(mask.shape, np.nan, dtype=dtype)
    result[mask] = values[mask]
    return result


def main():
    (OUT / 'data/cumulative').mkdir(parents=True, exist_ok=True)
    (OUT / 'data/adjacent').mkdir(parents=True, exist_ok=True)
    if (OUT / 'definition.json').exists():
        raise RuntimeError('Analysis already completed; run plotting/validation separately.')
    meta = read_json(CROP / 'native_coordinates.json')
    rule = read_json(CROP / 'crop_rule_1_40.json')
    assert meta['frames'] == list(range(1, 41))
    assert (meta['native_row_start'], meta['native_row_stop_exclusive'], meta['native_column_start'], meta['native_column_stop_exclusive']) == (364, 2047, 432, 1170)
    y0, x0 = meta['native_row_start'], meta['native_column_start']
    shape = (1683, 738)
    ident = read_json(REAL / 'run_identity.json')
    target = read_json(REAL / 'model/mcmc/target_identity.json')
    cfg = {**ident['settings'], **target['settings']}
    assert ident['sources'] == source_hashes() and all(ident['train'])
    assert target['version'] == 'FIXED-FIELD-V58R2-20261114-INDEPENDENT'
    diagnostics = read_json(REAL / 'model/mcmc_diagnostics.json')
    assert diagnostics['passed'] and diagnostics['failed_checks'] == 0
    reconstruction = read_json(REAL / 'model/segment_posterior/identity.json')
    complete = read_json(REAL / 'model/segment_posterior/completed.json')
    assert sha(REAL / 'model/posterior_parameters.npz') == reconstruction['posterior_sha256']
    assert sha(REAL / 'model/sufficient_statistics.npz') == reconstruction['statistics_sha256'] == target['statistics']
    assert sha(cfg['cache_geometry_path']) == cfg['geometry_sha256']
    assert sha(cfg['cache_raw_path']) == cfg['raw_sha256']
    assert len(reconstruction['chosen']) == complete['parameter_draws_used'] == 128
    assert sha(Path(__file__).parent / 'model/segment_reconstruction.py') == reconstruction['source_sha256']
    with np.load(register(cfg['cache_geometry_path']), allow_pickle=False) as z:
        yy, xx, gid, times, native_shape = [z[k].copy() for k in ['yy', 'xx', 'group', 'times', 'shape']]
    lookup = np.full(tuple(native_shape), -1, np.int32)
    lookup[yy, xx] = np.arange(len(yy))
    lookup = lookup[y0:2047, x0:1170].copy()
    safe_lookup = np.maximum(lookup, 0)
    raw = np.load(register(cfg['cache_raw_path']), mmap_mode='r', allow_pickle=False)
    names = ['mean', 'sd', 'P_segment_loss', 'segment_loss_mean', 'track_rate_mean', 'track_rate_sd', 'reference_frame']
    fields = {}
    for name in names:
        path = REAL / 'model/segment_posterior' / (name + '.npy')
        assert sha(path) == complete['hashes'][name], name
        fields[name] = np.load(register(path), mmap_mode='r', allow_pickle=False)
        assert fields[name].shape == (40, len(yy))
    manifest = read_json(REAL / 'input_cache/input_manifest.json')
    frame_input = read_csv(ROI / 'frame_summary.csv')
    with np.load(register(ROI / 'sample_surface.npz'), allow_pickle=False) as z:
        np.testing.assert_array_equal(z['seconds'], times)
    assert len(manifest['source_files']) == len(frame_input) == 40
    masks, valid, samples = [], [], []
    alignment = []
    baseline = image(CROP / 'baseline_orange_straight.tif') > 0
    for t in range(40):
        mask = image(CROP / 'masks' / f'mask_{t+1:04d}.tif') > 0
        sample = image(CROP / 'sample_tiff' / f'sample_{t+1:04d}.tif')
        assert mask.shape == sample.shape == shape
        assert not np.any(mask & ~baseline)
        good = mask & np.isfinite(sample) & (sample > 0)
        assert (lookup[good] >= 0).all()
        native_mask = image(ROI / 'masks' / f'mask_{t+1:04d}.tif') > 0
        native_sample = image(ROI / 'sample_tiff' / f'sample_{t+1:04d}.tif')
        np.testing.assert_array_equal(mask, native_mask[y0:2047, x0:1170])
        np.testing.assert_array_equal(sample, native_sample[y0:2047, x0:1170])
        assert int(good.sum()) == int(np.isfinite(native_sample).sum())
        source = manifest['source_files'][t]
        assert sha(Path(cfg['input_dir']) / source['name']) == source['sha256'] == frame_input[t]['input_sha256']
        assert float(frame_input[t]['seconds']) == times[t]
        expected = -np.log(sample[good].astype('float64'))
        np.testing.assert_array_equal(expected.astype('float32'), raw[t, lookup[good]])
        state_ok = np.isfinite(fields['mean'][t, safe_lookup]) & np.isfinite(fields['sd'][t, safe_lookup]) & (fields['sd'][t, safe_lookup] >= 0) & (lookup >= 0)
        posterior_good = good & state_ok
        alignment.append(dict(frame=t+1, seconds=times[t], sample_valid_pixels=int(good.sum()),
                              mapped_native_pixels=int((good & (lookup >= 0)).sum()), posterior_state_pixels=int(posterior_good.sum()),
                              posterior_state_coverage_denominator=int(good.sum()), posterior_state_coverage_fraction=float(posterior_good.sum()/good.sum()),
                              native_zero_based_columns_975_977_valid_pixels=int(good[:, 975-x0:978-x0].sum()),
                              native_one_based_columns_975_977_valid_pixels=int(good[:, 974-x0:977-x0].sum()),
                              native_coordinate_and_values_match=True, no_column_exclusion=True))
        masks.append(mask); samples.append(sample); valid.append(good)
    masks, samples, valid = np.asarray(masks), np.asarray(samples), np.asarray(valid)
    print('[ALIGNMENT] All 40 frames verified; native columns 975-977 retained.', flush=True)

    # Use the original already-integrated, joint conditional reconstructions. Recompute
    # a sparse independent check and every threshold-near pixel using the same draws.
    prefix = masks[0].copy()
    near = []
    for t in range(40):
        prefix &= masks[t]
        support = prefix & valid[0] & valid[t]
        ids = lookup[support]
        prob = fields['P_segment_loss'][t, ids].astype('float64')
        for k in np.flatnonzero(np.abs(prob - .95) < 1e-7):
            near.append((t, int(ids[k])))
    with np.load(register(REAL / 'model/posterior_parameters.npz'), allow_pickle=False) as z:
        parameter_samples = z['log_variances']
    model = MarginalModel(load(REAL / 'model/sufficient_statistics.npz'), times, target['layout'], cfg)
    chosen = reconstruction['chosen']
    all_ids = np.unique(lookup[np.any(valid, axis=0)])
    numerical_checks, corrections = [], {}
    for group in np.unique(gid[all_ids]):
        group = int(group)
        pool = all_ids[gid[all_ids] == group]
        selected = pool[np.linspace(0, len(pool)-1, min(4, len(pool)), dtype=int)]
        extra = [p for t, p in near if gid[p] == group]
        ids = np.unique(np.r_[selected, extra]).astype(int)
        values = raw[:, ids].T.astype(float)
        means, losses, rates, probabilities, rate_second = [], [], [], [], []
        for c, d in chosen:
            eta = parameter_samples[c, d, group]
            detail = model.group_likelihood(eta, group, True)
            gain, offset, _, _, covariance, _ = factors(model, eta, group, detail, np.arange(40), np.arange(40), np.zeros(40, np.uint8))
            m = values @ gain.T + offset
            loss = m[:, 0, None] - m
            variance = np.maximum(np.diag(covariance) + covariance[0,0] - 2*covariance[0], 0)
            p = ndtr((loss - .05) / np.sqrt(np.maximum(variance, 1e-30)))
            rate = -np.diff(m, axis=1) / np.diff(times)
            rv = np.maximum(np.diag(covariance)[1:] + np.diag(covariance)[:-1] - 2*np.diag(covariance,1), 0) / np.diff(times)**2
            means.append(m); losses.append(loss); rates.append(rate); probabilities.append(p); rate_second.append(rate**2 + rv)
        mean = np.mean(means,0); loss = np.mean(losses,0); prob = np.mean(probabilities,0); rate = np.mean(rates,0)
        rate_sd = np.sqrt(np.maximum(np.mean(rate_second,0) - rate**2, 0))
        errors = dict(group=group, checked_pixels=len(ids), checked_frames=40,
                      max_state_mean_error=float(np.max(np.abs(mean - fields['mean'][:,ids].T))),
                      max_cumulative_mean_error=float(np.max(np.abs(loss - fields['segment_loss_mean'][:,ids].T))),
                      max_probability_error=float(np.max(np.abs(prob - fields['P_segment_loss'][:,ids].T))),
                      max_adjacent_mean_error=float(np.max(np.abs(rate - fields['track_rate_mean'][1:,ids].T))),
                      max_adjacent_sd_error=float(np.max(np.abs(rate_sd - fields['track_rate_sd'][1:,ids].T))))
        assert errors['max_state_mean_error'] < 2e-7 and errors['max_cumulative_mean_error'] < 2e-7
        assert errors['max_probability_error'] < 4e-8 and errors['max_adjacent_mean_error'] < 1e-8 and errors['max_adjacent_sd_error'] < 1e-8
        numerical_checks.append(errors)
        for t, pixel in near:
            if gid[pixel] == group:
                j = int(np.flatnonzero(ids == pixel)[0])
                corrections[t, pixel] = float(prob[j,t])
    correction_rows = [dict(frame=t+1, model_pixel=p, native_row=int(yy[p]), native_column=int(xx[p]),
                            saved_probability=float(fields['P_segment_loss'][t,p]), full_precision_probability=value,
                            classification_changed=bool((float(fields['P_segment_loss'][t,p]) >= .95) != (value >= .95)))
                       for (t,p), value in corrections.items()]
    io.write_json(OUT / 'threshold_precision_check.json', dict(near_threshold_pixels=len(near), recomputed_with_original_128_draws=True, values=correction_rows))
    print('[JOINT CHECK] Saved cumulative probabilities and all adjacent covariance-based moments match original 128 draws.', flush=True)

    prefix = masks[0].copy()
    run = np.zeros(shape, np.uint8)
    onset = np.zeros(shape, np.uint8)
    first_exit = np.zeros(shape, np.uint8)
    evaluations = np.zeros(shape, np.uint8)
    windows = np.zeros(shape, np.uint8)
    previous_evaluable = np.zeros(shape, bool)
    cumulative_rows, rate_rows = [], []
    prefixes = []
    base = valid[0]
    for t in range(40):
        prefix &= masks[t]
        first_exit[base & ~prefix & (first_exit == 0)] = t+1
        support = prefix & valid[0] & valid[t]
        mapped = lookup >= 0
        mean = fields['segment_loss_mean'][t,safe_lookup].copy()
        prob = fields['P_segment_loss'][t,safe_lookup].astype('float64')
        for (frame_index, pixel), value in corrections.items():
            if frame_index == t:
                prob[int(yy[pixel])-y0, int(xx[pixel])-x0] = value
        post_ok = mapped & np.isfinite(mean) & np.isfinite(prob) & np.isfinite(fields['sd'][0,safe_lookup]) & np.isfinite(fields['sd'][t,safe_lookup])
        assessed = support & post_ok
        assert np.all(fields['reference_frame'][t,safe_lookup][assessed] == 1)
        actual = np.full(shape, np.nan, 'float32')
        actual[support] = (np.log(samples[t,support].astype(float)) - np.log(samples[0,support].astype(float))).astype('float32')
        if t == 0:
            mean[assessed] = 0; prob[assessed] = 0
        strong = assessed & (prob >= .95)
        n = int(assessed.sum()); total = int(support.sum())
        eligible = assessed & (t > 0)
        evaluations += eligible
        windows += eligible & previous_evaluable
        run[:] = np.where(eligible & strong, run+1, 0)
        new = (onset == 0) & (run >= 2)
        onset[new] = t  # one-based first frame of this two-frame run
        previous_evaluable = eligible
        prefixes.append(assessed.copy())
        cumulative_rows.append(dict(frame=t+1, seconds=times[t], current_sample_valid_pixels=int(valid[t].sum()),
                                    prefix_sample_membership_pixels=int((prefix & masks[0]).sum()), endpoint_valid_sample_pixels=total,
                                    valid_posterior_pixels=n, posterior_coverage_fraction=n/total,
                                    posterior_coverage_denominator=total, strong_evidence_pixels=int(strong.sum()),
                                    strong_fraction=float(strong.sum()/n), strong_fraction_denominator=n,
                                    observed_mean_decrease=float(actual[assessed].mean(dtype=float)),
                                    latent_posterior_mean_decrease=float(mean[assessed].mean(dtype=float)),
                                    latent_spatial_median_decrease=float(np.median(mean[assessed])),
                                    first_sustained_evidence_new_pixels=int(new.sum()), first_sustained_evidence_cumulative_pixels=int((onset>0).sum()),
                                    retained_native_columns975_977_pixels=int(assessed[:,975-x0:978-x0].sum())))
        np.savez_compressed(OUT / 'data/cumulative' / f'frame_{t+1:04d}.npz',
                            frame=t+1, seconds=times[t], sample_mask=masks[t], sample_valid=valid[t], sample_transmission=samples[t],
                            prefix_sample_membership=prefix, support=assessed, endpoint_valid_support=support,
                            observed_decrease=actual, posterior_mean_decrease=mask_values(mean,assessed),
                            probability_gt_0p05=mask_values(prob,assessed,dtype='float64'), strong_evidence=strong)
        if t:
            pair = valid[t-1] & valid[t]
            post_pair = pair & mapped & np.isfinite(fields['mean'][t-1,safe_lookup]) & np.isfinite(fields['mean'][t,safe_lookup])
            rmean = fields['track_rate_mean'][t,safe_lookup].astype('float64') * 100
            rsd = fields['track_rate_sd'][t,safe_lookup].astype('float64') * 100
            evaluated = post_pair & np.isfinite(rmean) & np.isfinite(rsd) & (rsd >= 0)
            dt = float(times[t] - times[t-1])
            measured = np.full(shape,np.nan,'float32')
            measured[pair] = ((np.log(samples[t,pair].astype(float)) - np.log(samples[t-1,pair].astype(float))) * 100/dt).astype('float32')
            nn = int(evaluated.sum()); dd = int(pair.sum())
            rate_rows.append(dict(start_frame=t,end_frame=t+1,start_seconds=times[t-1],end_seconds=times[t],duration_seconds=dt,
                                  pair_common_sample_pixels=dd,valid_posterior_pixels=nn,posterior_coverage_fraction=nn/dd,
                                  posterior_coverage_denominator=dd,observed_mean_decrease_per100s=float(measured[evaluated].mean(dtype=float)),
                                  latent_posterior_mean_decrease_per100s=float(rmean[evaluated].mean()),
                                  latent_spatial_median_per100s=float(np.median(rmean[evaluated])),
                                  retained_native_columns975_977_pixels=int(evaluated[:,975-x0:978-x0].sum())))
            np.savez_compressed(OUT / 'data/adjacent' / f'interval_{t:04d}_{t+1:04d}.npz',
                                start_frame=t,end_frame=t+1,duration_seconds=dt,pair_support=pair,support=evaluated,
                                observed_rate_per100s=measured,posterior_mean_rate_per100s=mask_values(rmean,evaluated),
                                posterior_sd_rate_per100s=mask_values(rsd,evaluated))
        print(f'[EXPORT] cumulative {t+1}/40; prefix support {n}; current sample {int(valid[t].sum())}',flush=True)
    final_support = prefixes[-1]
    status = np.zeros(shape,np.uint8)
    detected = base & (onset > 0)
    status[detected & final_support] = 1
    status[detected & ~final_support] = 2
    status[base & ~detected & final_support & (windows>0)] = 3
    status[base & ~detected & ~final_support] = 4
    status[base & ~detected & final_support & (windows==0)] = 5
    onset_seconds = np.full(shape,np.nan,'float64')
    onset_seconds[detected] = times[onset[detected]-1]
    np.savez_compressed(OUT/'data/first_sustained_evidence.npz',onset_frame=onset,onset_seconds=onset_seconds,
                        confirmation_frame=np.where(onset>0,onset+1,0).astype('uint8'),first_sample_exit_frame=first_exit,
                        status=status,baseline_valid=base,final_cumulative_support=final_support,evaluable_frames=evaluations,
                        evaluable_adjacent_windows=windows,times_seconds=times)
    for name, a in [('first_sustained_onset_frame',onset),('first_sustained_onset_seconds',onset_seconds.astype('float32')),
                    ('first_sustained_status',status)]:
        tifffile.imwrite(OUT/'data'/(name+'.tif'),a,compression='deflate')
    write_csv(OUT/'frame_cumulative_summary.csv',cumulative_rows)
    write_csv(OUT/'adjacent_interval_summary.csv',rate_rows)
    write_csv(OUT/'frame_alignment_coverage.csv',alignment)
    write_csv(OUT/'joint_reconstruction_checks.csv',numerical_checks)
    onset_status = [dict(code=i,name=name,pixels=int((status==i).sum())) for i,name in [
        (1,'已出现持续证据，末帧仍可评价'),(2,'已出现持续证据，之后离开样品或失去支持'),
        (3,'末帧可评价但尚未达到持续判据'),(4,'未记录持续证据，已离开样品或缺少支持'),(5,'支持窗口不足')]]
    write_csv(OUT/'onset_status_summary.csv',onset_status)
    onset_by_frame=[]
    for t in range(1,41):
        at=onset==t
        onset_by_frame.append(dict(onset_frame=t,seconds=times[t-1],onset_pixels=int(at.sum()),
                                   later_lost_support_pixels=int((at&~final_support).sum()),
                                   retained_support_pixels=int((at&final_support).sum())))
    write_csv(OUT/'onset_time_summary.csv',onset_by_frame)
    # Exact same 25-40 support and original-precision probability as the prior accepted result.
    late_common = np.all(valid[24:40],axis=0)
    assert int(late_common.sum())==934907
    np.testing.assert_array_equal(late_common,image(CROP/'common_25_40.tif')>0)
    with np.load(register(LATE/'posterior_fields.npz'),allow_pickle=False) as z:
        nr,nc=z['row'],z['column']
        full_mask=np.zeros(shape,bool);full_mask[nr-y0,nc-x0]=True
        np.testing.assert_array_equal(full_mask,late_common)
        strong_count=int((z['probability_gt_0p05']>=.95).sum())
        assert strong_count==227365
        check25=dict(common_pixels=int(late_common.sum()),strong_evidence_pixels_full_precision=strong_count,
                     denominator=int(late_common.sum()),strong_fraction=strong_count/int(late_common.sum()),
                     exact_same_support_as_prior_25_40=True,baseline_frame=25,end_frame=40,
                     full_precision_source=str(LATE/'posterior_fields.npz'))
    io.write_json(OUT/'check_25_40.json',check25)
    preserve=[]
    for path,st in TRACKED.items():
        p=Path(path)
        assert p.stat().st_size==st['bytes'] and p.stat().st_mtime_ns==st['mtime_ns'],path
        preserve.append(dict(path=path,**st,unchanged=True))
    write_csv(OUT/'input_preservation.csv',preserve)
    io.write_json(OUT/'definition.json',dict(completed=True,new_mcmc=False,model_version=target['version'],
        posterior_sha256=reconstruction['posterior_sha256'],chosen_parameter_draws=reconstruction['chosen'],parameter_draws=128,
        source_real=str(REAL),source_crop=str(CROP),source_late_analysis=str(LATE),crop_rule=rule,
        native_row_offset=y0,native_column_offset=x0,cropped_shape=shape,times_seconds=times,
        cumulative_support='Intersection of sample MASK membership from frame 1 through t; valid observations only required at endpoints 1,t. Posterior state support checked separately. Intermediate missing observations do not by themselves permanently remove a pixel.',
        adjacent_support='Common sample and valid observations of each adjacent pair ONLY, not full-sequence intersection.',
        probability='P(F1-Ft>0.05), threshold >=0.95; baseline t=1 difference and probability exactly zero.',
        onset='First frame of earliest two consecutive evaluated observations each with marginal P(F1-Ft>0.05)>=0.95. Confirmation is following frame; not a joint probability event. Gaps reset evidence runs.',
        onset_domain='Initial valid sample; detections before later exit retained. No reentry after sample exit for cumulative/onset analysis.',
        status_codes={str(r['code']):r['name'] for r in onset_status},
        reconstruction='Reuse original completed 128-draw integrated fields: segment_loss_mean and P_segment_loss for frame-1 cumulative; track_rate_mean and track_rate_sd for adjacent changes. These were jointly conditioned with variance Vaa+Vbb-2Vab before parameter integration.',
        precision='Original completed state products are float32; reuse values without fabricating extra precision. Every cumulative support pixel within 1e-7 of probability 0.95 recomputed in float64 with original 128 draws; explicit strong flags stored. Original-precision 25-40 count from existing float64 NPZ.',
        threshold_near_recomputed_pixels=len(near),retained_columns='All approved orange sample columns retained, including zero-based 975,976,977 and one-based 975,976,977. No right-review-column deletion.',
        sample_boundary_uncertainty='Fixed approved masks; uncertainty of segmentation not propagated.',
        inference_scope='原固定建模域拟合，在逐时刻共同样品区内汇总；条件于全部40帧，是回顾性变化证据，不是实时预报或物质相变时刻。',
        diagnostic_record=diagnostics,check_25_40=check25,original_input_files_unchanged=len(preserve)))
    print('[COMPLETE] numerics',OUT,flush=True)
    print('Onset status:',onset_status,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
