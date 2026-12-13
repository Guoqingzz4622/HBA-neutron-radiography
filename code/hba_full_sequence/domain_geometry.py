# -*- coding: utf-8 -*-
"""Fixed report domain + expanded model/search domain, with explicit geometry provenance.

Only the supplied ROI geometry determines default bounds. Image values are read
for preflight diagnostics, never to tune the mask to obtain a desired front.
"""
from pathlib import Path
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter1d
import common as io

DOMAIN_KEYS = ['surface_search_mask', 'surface_search_x_bounds',
               'surface_search_y_bounds', 'surface_side_margin_pixels',
               'surface_background_padding_pixels', 'surface_background_inset_pixels',
               'surface_background_band_pixels', 'surface_background_x_sigma_pixels',
               'surface_background_min_valid_fraction', 'surface_background_max_mad']


def infer_search_mask(report, cfg):
    """Provisional cavity-core rectangle; explicit user mask/bounds take precedence."""
    h, w = report.shape
    if cfg.get('surface_search_mask'):
        search = tifffile.imread(cfg['surface_search_mask']) > 0
        if search.shape != report.shape or not search.any():
            raise ValueError('Surface search mask must be nonempty and match ROI.')
        source = 'supplied fixed surface search mask'
    else:
        yy, xx = np.where(report)
        ylo, yhi = int(yy.min()), int(yy.max()) + 1
        # Robust row envelopes reduce influence of isolated side protrusions.
        rows = np.arange(ylo + (yhi-ylo)//4, ylo + 3*(yhi-ylo)//4)
        ends = [np.flatnonzero(report[y]) for y in rows if report[y].any()]
        margin = int(cfg['surface_side_margin_pixels'])
        if cfg.get('surface_search_x_bounds') is None:
            x0 = int(np.ceil(np.median([v[0] for v in ends]))) + margin
            x1 = int(np.floor(np.median([v[-1]+1 for v in ends]))) - margin
        else:
            x0, x1 = map(int, cfg['surface_search_x_bounds'])
        if not 0 <= x0 < x1 <= w:
            raise ValueError('Invalid surface x bounds; supply explicit image coordinates.')
        cols = np.arange(x0, x1)
        cols = cols[report[:, cols].any(axis=0)]
        if len(cols) < 3:
            raise ValueError('Surface search needs at least three ROI-supported columns.')
        tops = np.argmax(report[:, cols], axis=0)
        if cfg.get('surface_search_y_bounds') is None:
            y0 = max(0, int(np.floor(np.percentile(tops, 5))) - int(cfg['surface_background_padding_pixels']))
            y1 = yhi
        else:
            y0, y1 = map(int, cfg['surface_search_y_bounds'])
        if not 0 <= y0 < y1 <= h:
            raise ValueError('Invalid surface y bounds.')
        search = np.zeros_like(report)
        search[y0:y1, x0:x1] = True
        source = 'provisional rectangle inferred ONLY from original fixed ROI row envelopes'
    ys, xs = np.where(search)
    return search, source, (int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1))


def background_profile(a, search, band, cfg):
    """A statistic of ONE state draw; no claim of instrument-only drift.

No interpolation across unsupported columns: smoothing is restricted to each
contiguous reliable column run. Unreliable columns retain NaN.
    """
    w = a.shape[1]
    b = np.full(w, np.nan, dtype=float)
    good = np.zeros(w, bool)
    mad = np.full(w, np.nan)
    for x in np.flatnonzero(search.any(axis=0)):
        intended = band[:, x]
        vals = a[intended, x]
        finite = vals[np.isfinite(vals)]
        if not len(vals) or len(finite) < max(4, int(np.ceil(len(vals)*cfg['surface_background_min_valid_fraction']))):
            continue
        center = float(np.median(finite))
        mad[x] = float(np.median(np.abs(finite-center)))
        if mad[x] > cfg['surface_background_max_mad']:
            continue
        b[x] = center
        good[x] = True
    cut = np.flatnonzero(np.diff(np.r_[False, good, False]))
    for lo, hi in zip(cut[::2], cut[1::2]):
        if hi-lo >= 3 and cfg['surface_background_x_sigma_pixels'] > 0:
            b[lo:hi] = gaussian_filter1d(b[lo:hi], cfg['surface_background_x_sigma_pixels'], mode='nearest')
    return b, good, mad


def prepare(settings, out):
    """Add all search-domain observations to fit, retain original ROI for reporting."""
    out = Path(out)
    root = out/'geometry_v57'
    root.mkdir(parents=True, exist_ok=True)
    for key in ['surface_background_padding_pixels','surface_background_inset_pixels','surface_background_band_pixels']:
        value=settings[key]
        if isinstance(value,bool) or int(value)!=value or value<0:
            raise ValueError(key+' must be a nonnegative integer.')
    if settings['surface_background_band_pixels']<4 or not 0<settings['surface_background_min_valid_fraction']<=1 or settings['surface_background_max_mad']<=0:
        raise ValueError('Invalid background band / reliability settings.')
    if settings['surface_background_x_sigma_pixels']<0 or settings['surface_side_margin_pixels']<0:
        raise ValueError('Negative geometry scales are not allowed.')
    report_path = Path(settings['roi_mask']).resolve()
    report = tifffile.imread(report_path) > 0
    if report.ndim != 2 or not report.any():
        raise ValueError('Original report ROI must be nonempty and 2D.')
    search, source, bounds = infer_search_mask(report, settings)
    ytop = np.argmax(search, axis=0)
    band = np.zeros_like(search)
    for x in np.flatnonzero(search.any(axis=0)):
        lo = int(ytop[x]) + int(settings['surface_background_inset_pixels'])
        hi = lo + int(settings['surface_background_band_pixels'])
        if hi > search.shape[0] or not search[lo:hi, x].all():
            raise ValueError('Background band extends outside search mask.')
        band[lo:hi, x] = True
    fit = report | search
    files, times, time_origin = io.files_and_times(settings)
    identity = io.clean(dict(
        version='DUAL-DOMAIN-5.7',
        report_mask_sha256=io.sha(report_path),
        settings={k: settings.get(k) for k in DOMAIN_KEYS},
        supplied_search_sha256=io.sha(settings['surface_search_mask']) if settings.get('surface_search_mask') else None,
        source_files=[dict(name=p.name, sha256=io.sha(p)) for p in files],
        times=times, scale=settings['transmission_scale'],
        domain_code=io.sha(__file__)))
    old = root/'domain_identity.json'
    if old.exists() and io.read_json(old) != identity:
        raise ValueError('Domain settings/images/code changed: use a new output directory.')
    io.write_json(old, identity)
    for name, a in [('report_roi.tif', report), ('surface_search_roi.tif', search),
                    ('model_roi.tif', fit), ('background_band.tif', band)]:
        dest = root/name
        if dest.exists():
            if not np.array_equal(tifffile.imread(dest)>0, a):
                raise ValueError('Saved generated domain changed: '+str(dest))
        else:
            tifffile.imwrite(dest, a.astype('uint8')*255)
    rows = []
    for t, path in enumerate(files):
        image = tifffile.imread(path)
        if image.shape != report.shape:
            raise ValueError('All input images must match ROI.')
        a = image.astype('float32') / float(settings['transmission_scale'])
        valid = np.isfinite(a) & (a > 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            np.log(a, out=a, where=valid)
        a *= -1
        a[~valid] = np.nan
        b, good, mad = background_profile(a, search, band, settings)
        selected = search.any(axis=0)
        finite_b = b[np.isfinite(b)]
        rows.append(dict(frame=t+1, time_seconds=times[t], filename=path.name,
                         report_valid=int((valid & report).sum()), model_valid=int((valid & fit).sum()),
                         background_supported_columns=int(good.sum()), search_columns=int(selected.sum()),
                         background_median=float(np.median(finite_b)) if len(finite_b) else np.nan,
                         background_q05=float(np.quantile(finite_b,.05)) if len(finite_b) else np.nan,
                         background_q95=float(np.quantile(finite_b,.95)) if len(finite_b) else np.nan))
        if t in sorted(set([0, len(files)//2-1, len(files)-2, len(files)-1])):
            preview(root/('domain_%04d.png'%(t+1)), a, report, search, band, bounds, t)
        print('[DOMAIN PREFLIGHT] %d/%d; background columns %d/%d; no threshold tuning' %
              (t+1,len(files),good.sum(),selected.sum()), flush=True)
        del a, image
    io.write_csv(root/'background_preflight.csv', rows)
    io.write_json(root/'domain_report.json', dict(
        original_report_roi=str(report_path), report_pixels=int(report.sum()),
        model_pixels=int(fit.sum()), added_pixels=int((fit & ~report).sum()),
        search_pixels=int(search.sum()), search_bounds_xy_exclusive=bounds,
        source=source, time_origin=time_origin,
        model_observations='Every finite original-ROI OR search-ROI observation enters the likelihood.',
        reporting='Whole/global/local curves and PPC retain ORIGINAL fixed ROI, not expanded fit ROI.',
        background='Per-draw median profile from fixed top band; local reference response, NOT identified instrument drift.',
        uncertainty='Background state, material state and shared paths are drawn jointly; masks, band, smoothing and thresholds remain fixed assumptions.',
        warnings=['Inferred rectangle is a provisional cavity-core search domain, not verified physical cavity segmentation.',
                  'Background-band geometry must be inspected for probe/walls/material contamination.',
                  'A new likelihood requires new MCMC; old posterior is NOT reused.',
                  'Reference stability, heterogeneous noise adequacy and spatial dependence still require model checks.']))
    settings = dict(settings, original_report_roi=str(report_path), roi_mask=str(root/'model_roi.tif'),
                    report_roi_mask=str(root/'report_roi.tif'), surface_search_roi_path=str(root/'surface_search_roi.tif'),
                    surface_background_band_path=str(root/'background_band.tif'),
                    domain_mask_hashes={str(root/name):io.sha(root/name) for name in
                        ['report_roi.tif','surface_search_roi.tif','model_roi.tif','background_band.tif']})
    return settings


def preview(path, a, report, search, band, bounds, t):
    from PIL import Image, ImageDraw
    from scipy.ndimage import binary_erosion
    h, w = a.shape
    ratio = min(1., 900./max(h,w))
    nh, nw = max(1,round(h*ratio)), max(1,round(w*ratio))
    yy = np.minimum(((np.arange(nh)+.5)*h/nh).astype(int),h-1)
    xx = np.minimum(((np.arange(nw)+.5)*w/nw).astype(int),w-1)
    v = a[np.ix_(yy,xx)]
    gray = np.nan_to_num(np.clip(1-(v+.05)/1.55,0,1),nan=1.)
    rgb = np.repeat((gray*255).astype('uint8')[:,:,None],3,axis=2)
    for mask, color in [(report,(239,174,30)), (search,(0,175,215)), (band,(230,50,180))]:
        small = mask[np.ix_(yy,xx)]
        rgb[small & ~binary_erosion(small)] = color
    image=Image.fromarray(rgb)
    canvas=Image.new('RGB',(max(nw,650),nh+68),'white');canvas.paste(image,(0,68))
    d=ImageDraw.Draw(canvas)
    d.text((5,5),'Frame %d | fixed display A=-0.05..1.50 | NOT ice classification'%(t+1),fill='black')
    d.text((5,24),'Gold: original report ROI; cyan: provisional surface search; magenta: reference band',fill='black')
    d.text((5,43),'Search bounds (x0,y0,x1,y1), exclusive: '+str(bounds),fill='black')
    canvas.save(path);canvas.close();image.close()


def masks(cfg, shape):
    search=tifffile.imread(cfg['surface_search_roi_path'])>0
    band=tifffile.imread(cfg['surface_background_band_path'])>0
    if search.shape != tuple(shape) or band.shape != tuple(shape):
        raise ValueError('Surface domain dimensions changed.')
    return search, band


def verify_domains(cfg):
    for path, digest in cfg['domain_mask_hashes'].items():
        if io.sha(path)!=digest:
            raise ValueError('Fixed domain mask changed after fit: '+path)


def group_layout(yy,xx,gid,shape,cfg,out):
    """Positions and report/model pixel counts for every parameter group."""
    from PIL import Image,ImageDraw
    report=tifffile.imread(cfg['report_roi_mask'])>0
    h,w=shape;ratio=min(1.,900./max(h,w));nh,nw=max(1,round(h*ratio)),max(1,round(w*ratio))
    ry=np.minimum(((np.arange(nh)+.5)*h/nh).astype(int),h-1)
    rx=np.minimum(((np.arange(nw)+.5)*w/nw).astype(int),w-1)
    label=np.full(shape,-1,'int16');label[yy,xx]=gid
    little=label[np.ix_(ry,rx)];rgb=np.full((nh,nw,3),255,'uint8')
    palette=np.array([[210,225,245],[230,225,205],[205,235,225],[235,210,220]],'uint8')
    ok=little>=0;rgb[ok]=palette[little[ok]%len(palette)]
    image=Image.fromarray(rgb);canvas=Image.new('RGB',(max(650,nw),nh+50),'white');canvas.paste(image,(0,50));d=ImageDraw.Draw(canvas)
    d.text((5,5),'Parameter groups: shared statistics, NOT material classes or block-averaged states',fill='black')
    d.text((5,24),'Global/local metrics use original report ROI. Added search/background pixels enter fit.',fill='black')
    rows=[]
    for g in range(int(gid.max())+1):
        take=gid==g;y=yy[take];x=xx[take]
        d.text((int(np.median(x)*ratio),50+int(np.median(y)*ratio)),'G%d'%g,fill='black')
        rows.append(dict(group=g,model_pixels=int(take.sum()),original_report_pixels=int(report[y,x].sum()),
                         tile_row=int(y[0]//cfg['parameter_tile_pixels']),tile_column=int(x[0]//cfg['parameter_tile_pixels']),
                         x_min=int(x.min()),x_max=int(x.max()),y_min=int(y.min()),y_max=int(y.max())))
    root=Path(out)/'geometry_v57'
    canvas.save(root/'parameter_group_locations.png');canvas.close();image.close()
    io.write_csv(root/'parameter_group_locations.csv',rows)
