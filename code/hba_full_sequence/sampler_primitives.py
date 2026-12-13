# -*- coding: utf-8 -*-
"""V5.2 scalar/directional slice and curvature primitives, preserved in V5.7."""
import numpy as np

def backend():
    import scipy.signal as signal
    if not hasattr(signal, 'gaussian'):
        from scipy.signal.windows import gaussian
        signal.gaussian = gaussian
    import arviz as az
    probe = np.random.default_rng(7).normal(size=(2, 32))
    az.rhat(probe, method='rank')
    az.ess(probe, method='bulk')
    az.ess(probe, method='tail')
    return az

def scalar_slice(current, log_density, rng, width=0.8, steps=20):
    """Neal stepping-out/shrinkage slice update, fixed width and bounded expansion.
    Random division of the expansion budget preserves reversibility.
    """
    level = float(log_density(current)) + np.log(rng.uniform())
    left = current - width * rng.uniform()
    right = left + width
    j = int(rng.integers(steps))
    k = steps - 1 - j
    while j > 0 and log_density(left) > level:
        left -= width
        j -= 1
    while k > 0 and log_density(right) > level:
        right += width
        k -= 1
    for _ in range(1000):
        proposal = rng.uniform(left, right)
        if log_density(proposal) >= level:
            return proposal
        if proposal < current:
            left = proposal
        else:
            right = proposal
    raise RuntimeError('Scalar slice shrinkage exhausted.')

def regularize_covariance(cov):
    """Numerical proposal regularization only; never changes the model prior."""
    cov = (np.asarray(cov) + np.asarray(cov).T) * 0.5
    if not np.isfinite(cov).all():
        raise ValueError('Nonfinite proposal covariance')
    val, vec = np.linalg.eigh(cov)
    floor = max(1e-14, float(val.max()) * 1e-12)
    return vec * np.maximum(val, floor) @ vec.T

def numeric_hessian(fun, x, minimum_precision=0.25):
    n = len(x)
    H = np.empty((n, n))
    steps = np.repeat(0.001, n)
    f = fun(x)
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = steps[i]
        H[i, i] = (fun(x + ei) - 2 * f + fun(x - ei)) / steps[i] ** 2
        for j in range(i):
            ej = np.zeros(n)
            ej[j] = steps[j]
            H[i, j] = H[j, i] = (fun(x + ei + ej) - fun(x + ei - ej) - fun(x - ei + ej) + fun(x - ei - ej)) / (4 * steps[i] * steps[j])
    H = (H + H.T) * 0.5
    v, U = np.linalg.eigh(H)
    return U @ np.diag(1 / np.maximum(v, minimum_precision)) @ U.T

def elliptical_direction(current, direction, mean, prior_sd, loglike, rng):
    """Exact conditional elliptical slice along a fixed orthonormal direction."""
    value = float(direction @ (current - mean))
    nu = rng.normal(0, prior_sd)
    level = float(loglike(current)) + np.log(rng.uniform())
    angle = rng.uniform(0, 2 * np.pi)
    lower = angle - 2 * np.pi
    upper = angle
    for _ in range(1000):
        proposal = current + direction * (value * np.cos(angle) + nu * np.sin(angle) - value)
        lp = loglike(proposal)
        if np.isfinite(lp) and lp >= level:
            return (proposal, lp)
        if angle < 0:
            lower = angle
        else:
            upper = angle
        angle = rng.uniform(lower, upper)
    raise RuntimeError('Directional slice bracket exhausted; no biased fallback.')
