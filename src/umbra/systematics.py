"""Measure the non-closing error from closures that contain no source information.

ALMA/APEX and JCMT/SMA are co-located, so both members of a pair see the same
visibility on every baseline to a third station.  Two families of closures are
therefore known in advance, whatever M87* looks like:

* phase around a triangle containing the pair     = 0
* ln[ |V_ax| |V_by| / (|V_ay| |V_bx|) ]            = 0   for a pair (a, b)

Any scatter beyond thermal noise is systematic (polarization leakage, bandpass...).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .data import EPOCHS, load_epoch

PAIRS = (("AA", "AP"), ("JC", "SM"))


def trivial_closures(epoch, min_snr=5.0):
    """Values and thermal variances of all trivial closure phases and log amplitudes."""
    d = load_epoch(epoch, min_snr, drop_intrasite=False)
    cp, ca = [], []
    for s in np.unique(d.scan):
        m = d.scan == s
        V = {}
        for a, b, x, sg in zip(d.s1[m], d.s2[m], d.vis[m], d.sig[m]):
            V[a, b], V[b, a] = (x, (sg / abs(x)) ** 2), (np.conj(x), (sg / abs(x)) ** 2)
        for p, q in PAIRS:
            others = [c for c in sorted(set(d.s1[m]) | set(d.s2[m])) if (p, c) in V and (q, c) in V]
            for c in others:
                if (p, q) in V:
                    t = V[p, q], V[q, c], V[c, p]
                    cp.append((np.angle(t[0][0] * t[1][0] * t[2][0]), sum(x[1] for x in t)))
            for c, e in combinations(others, 2):
                t = V[p, c], V[q, e], V[p, e], V[q, c]
                ca.append((np.log(abs(t[0][0]) * abs(t[1][0]) / (abs(t[2][0]) * abs(t[3][0]))), sum(x[1] for x in t)))
    return np.array(cp).reshape(-1, 2), np.array(ca).reshape(-1, 2)


def robust_error(z, legs):
    """Per-visibility error f for which the median |residual| is as expected (0.6745 sigma).

    Based on the median, so a few bad scans do not drive it.
    """
    f = np.concatenate([[0.0], np.geomspace(1e-3, 0.3, 600)])
    med = [np.median(np.abs(z[:, 0]) / np.sqrt(z[:, 1] + legs * q * q)) for q in f]
    return float(f[int(np.argmin(np.abs(np.array(med) - 0.6745)))])


def measure():
    out = {}
    rng = np.random.default_rng(0)
    for e in EPOCHS:
        cp, ca = trivial_closures(e)
        row = {}
        for name, z, legs in (("phase", cp, 3), ("amplitude", ca, 4)):
            if len(z) < 10:
                continue
            boot = [robust_error(z[rng.integers(0, len(z), len(z))], legs) for _ in range(60)]
            row[name] = dict(n=len(z), f=robust_error(z, legs), lo=float(np.percentile(boot, 16)), hi=float(np.percentile(boot, 84)))
        out[e] = row
    return out
