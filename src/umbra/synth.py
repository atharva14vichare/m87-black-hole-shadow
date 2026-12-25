"""Synthetic observations with the exact coverage and noise of a real night."""
from __future__ import annotations

import numpy as np

from .closure import GAIN_SIGMA, GAIN_SIGMA_BAND, gain_sigma, implied_gains, time_blocks
from .data import Vis
from .models import UAS


def observe(d: Vis, vis_true, f=0.02, gain_amp=0.2, seed=0, min_snr=3.0, flux=0.6, log_gains=None) -> Vis:
    """Corrupt a model with station gains, non-closing error and thermal noise.

    `flux` [Jy] is the brightness of a model with unit flux.  Gains get log-normal
    amplitudes (rms gain_amp) and uniformly random phases, drawn independently per station
    and scan.  `log_gains`, the ln|g_i g_j| of every visibility, replaces the amplitudes.
    """
    rng = np.random.default_rng(seed)
    g = {}
    for s, a, b in zip(d.scan, d.s1, d.s2):
        for x in (a, b):
            if (s, x) not in g:
                g[s, x] = np.exp(gain_amp * rng.standard_normal() + 2j * np.pi * rng.random())
    G = np.array([g[s, a] * np.conj(g[s, b]) for s, a, b in zip(d.scan, d.s1, d.s2)])
    if log_gains is not None:
        G *= np.exp(log_gains) / np.abs(G)
    cn = lambda: rng.standard_normal(len(d)) + 1j * rng.standard_normal(len(d))
    V = flux * np.asarray(vis_true) * (1 + f * cn()) * G + d.sig * cn()
    out = Vis(d.t, d.s1, d.s2, d.u, d.v, V, d.sig, d.scan, d.night, d.band)
    return out.select(np.abs(V) / d.sig > min_snr)


def prior_gains(d: Vis, rng):
    """ln(gain) drawn from the prior of the calibrated likelihood, as a table like `implied_gains`.

    An offset for the night, an error for every scan, and a smaller offset per band.
    """
    st = sorted(set(d.s1) | set(d.s2))
    on = np.array([[float(x in ab) for x in st] for ab in zip(d.s1, d.s2)])
    sg, out = gain_sigma(st), np.zeros(on.shape)
    for groups, sigma in ((d.night, sg), (time_blocks(d), sg), (100 * d.night + d.band, GAIN_SIGMA_BAND)):
        for k in np.unique(groups):
            out += (groups == k)[:, None] * on * sigma * rng.standard_normal(len(st))
    return out


def repeat_night(d: Vis, vis_true, fitted, f=0.02, seed=0) -> Vis:
    """Repeat the real observation d with a known source in place of the real one.

    The source is as bright as the real one: the median amplitude on well-calibrated
    baselines is the same.  Gains are drawn from their prior, except for the poorly
    calibrated telescopes.  Those were less sensitive than their nominal calibration says,
    so their gains are copied from `fitted`, the visibilities of the best fit to d.
    Without these steps the simulated data would be more precise than the real ones, and
    every test with them too optimistic.
    """
    st = sorted(set(d.s1) | set(d.s2))
    poor = gain_sigma(st) > GAIN_SIGMA
    g = prior_gains(d, np.random.default_rng([seed, 1]))
    g[:, poor] = implied_gains(d, fitted, per_visibility=True)[:, poor]
    m = ~(np.isin(d.s1, np.array(st)[poor]) | np.isin(d.s2, np.array(st)[poor]))
    ratio = np.abs(d.vis) / np.abs(np.asarray(vis_true) * np.exp(g.sum(1)))
    return observe(d, vis_true, f, seed=seed, flux=float(np.median(ratio[m])), log_gains=g.sum(1))


def image_vis(img, pix, u, v, pa=0.0):
    """Visibilities of an image with pixel size pix (uas), rotated by pa East of North.

    img[iy, ix]: +y is North.  ix increases to the right, i.e. towards West, as on
    a conventional sky plot, so East is -x.
    """
    n = img.shape[0]
    c = (np.arange(n) - (n - 1) / 2) * pix
    east, north = -c[None, :], c[:, None]
    X = (east * np.cos(pa) + north * np.sin(pa)).ravel()
    Y = (-east * np.sin(pa) + north * np.cos(pa)).ravel()
    I = img.ravel() / img.sum()
    m = I > 1e-9
    return np.exp(-2j * np.pi * UAS * (np.outer(u, X[m]) + np.outer(v, Y[m]))) @ I[m]


def render(model, p, n=128, pix=1.0, blur=0.0):
    """Sky image (North up, East left) of a parametric model, optionally blurred (FWHM, uas).

    Computed on a field three times wider and cropped, so that components outside
    the frame do not wrap around into it.
    """
    m = 3 * n
    k = np.fft.fftfreq(m, pix * UAS)
    u, v = np.meshgrid(k, k)
    V = model.vis(p, u.ravel(), v.ravel()).reshape(m, m)
    V = V * np.exp(-np.pi ** 2 / (4 * np.log(2)) * max(blur, 2 * pix) ** 2 * UAS ** 2 * (u ** 2 + v ** 2))
    img = np.fft.fftshift(np.fft.ifft2(V).real)              # rows: North up; columns: East right
    img = np.roll(img[:, ::-1], 1, axis=1)                   # flip so that East is left
    return np.maximum(img[n:2 * n, n:2 * n], 0)
