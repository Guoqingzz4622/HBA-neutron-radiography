"""Optional independent Gaussian noise contrasts; never infer calibration from truth.

For orthonormal contrasts z with no latent signal, sum(z**2)/sigma**2 is
chi-square(df). Pair differences must be divided by sqrt(2), and contrast
sets must be independent of the image observations used in this likelihood.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

def resolve(cfg):
    cfg = dict(cfg)
    path = cfg.get('noise_calibration_file', '')
    if not path:
        if cfg.get('noise_calibration_sha256'):
            raise ValueError('Calibration digest without calibration file.')
        cfg['noise_calibration_sha256'] = ''
        return cfg
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if cfg.get('noise_calibration_sha256') and cfg['noise_calibration_sha256'] != digest:
        raise ValueError('Independent noise calibration changed; use a new output directory.')
    cfg['noise_calibration_sha256'] = digest
    return cfg

def load(cfg, active, kind):
    path = cfg.get('noise_calibration_file', '')
    if not path:
        return [[] for _ in kind]
    resolve(cfg)
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    if obj.get('schema') != 'independent_noise_contrasts_v1':
        raise ValueError('Unknown noise calibration schema.')
    if obj.get('independent_of_fitted_observations') is not True:
        raise ValueError('Calibration must be independent of fitted image observations.')
    if obj.get('signal_cancelled_by_design') is not True or not obj.get('provenance', '').strip():
        raise ValueError('Document signal cancellation and calibration provenance.')
    result = [[] for _ in kind]
    seen = set()
    for row in obj['contrasts']:
        g, role = row['group'], row['role']
        if type(g) is not int or not 0 <= g < len(kind) or role not in ('original', 'added', 'reference'):
            raise ValueError('Invalid noise calibration group/role.')
        if (kind[g] and role != 'reference') or (not kind[g] and role == 'reference'):
            raise ValueError('Noise calibration role disagrees with parameter layout.')
        j = 4 if role == 'added' else 1
        if not active[g, j] or (g, j) in seen:
            raise ValueError('Inactive or duplicate noise calibration target.')
        seen.add((g, j))
        df, ss = row['df'], row['sum_squares']
        if type(df) is not int or df <= 0 or not np.isfinite(ss) or ss <= 0:
            raise ValueError('Positive contrast df and sum_squares required.')
        result[g].append((j, df, float(ss)))
    if not seen:
        raise ValueError('Empty calibration file.')
    return result

def log_likelihood(rows, eta):
    # Parameter-independent normalization is omitted.
    return -.5 * sum(df * eta[j] + ss * np.exp(-eta[j]) for j, df, ss in rows)

def score(rows, eta, gradient):
    for j, df, ss in rows:
        gradient[j] += .5 * (ss * np.exp(-eta[j]) - df)
