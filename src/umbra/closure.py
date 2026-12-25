"""Closure phases, log closure amplitudes and their exact joint likelihood.

Each station multiplies the true visibility by an unknown complex gain,
V_ij -> g_i g_j^* V_ij.  Sums of phases around triangles and log-amplitude
combinations on quadrangles are unchanged by any choice of gains.  Within a scan
these closures share baselines, so their errors are correlated; the covariance is
propagated in full following Blackburn et al. (2020, ApJ 894, 31).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.sparse import block_diag, coo_array, csr_array

from .data import Vis

# Fractional non-closing error f, added in quadrature to every visibility.  It is
# sampled on this grid, so that each covariance is factorised once, not per call.
# The 1% floor is the error budget adopted in EHT Paper VI; systematics.py measures
# it independently.  With a much lower floor, flexible models over-fit calibration
# errors (see results/deep_floor_0.1pct and the paper's Appendix).
F_GRID = np.geomspace(0.01, 0.4, 30)

GAIN_SIGMA, GAIN_SIGMA_POOR = 0.2, 1.0
GAIN_SIGMA_BAND = 0.1       # further night-long error that differs between frequency bands


def gain_sigma(stations):
    """Prior errors of ln(station gain amplitude), used only in calibrated mode.

    20% for most stations and 100% for the LMT, as in EHT Paper VI (Appendix A).  In 2018
    the Greenland Telescope was new and the IRAM 30 m (PV) had bad weather on 25 April
    (EHTC 2024, Section 5.1.4), so both get 100% on both nights of 2018.
    """
    poor = {"LM", "GL"} | ({"PV"} if "GL" in stations else set())       # GL joined in 2018
    return np.array([GAIN_SIGMA_POOR if x in poor else GAIN_SIGMA for x in stations])


def _greedy_rows(cands, var, rank):
    """Keep the lowest-variance linearly independent rows (Gram-Schmidt)."""
    order = np.argsort((cands ** 2) @ var)
    basis, keep = [], []
    for i in order:
        r = cands[i].astype(float)
        for b in basis:
            r = r - (r @ b) * b
        n = np.linalg.norm(r)
        if n > 1e-6:
            basis.append(r / n)
            keep.append(i)
            if len(keep) == rank:
                break
    return cands[keep]


def scan_designs(s1, s2, var):
    """Minimal triangle and quadrangle design matrices for one scan."""
    idx = {(a, b): k for k, (a, b) in enumerate(zip(s1, s2))}
    st = sorted(set(s1) | set(s2))
    nb = len(s1)

    def leg(a, b):
        return (idx[a, b], 1) if (a, b) in idx else (idx[b, a], -1) if (b, a) in idx else None

    tri, quad = [], []
    for a, b, c in combinations(st, 3):
        legs = [leg(a, b), leg(b, c), leg(c, a)]
        if None not in legs:
            row = np.zeros(nb)
            for k, s in legs:
                row[k] = s
            tri.append(row)
    for a, b, c, d in combinations(st, 4):
        pairs = [(leg(a, b), leg(c, d)), (leg(a, c), leg(b, d)), (leg(a, d), leg(b, c))]
        for p, q in combinations(pairs, 2):
            if None not in p + q:
                row = np.zeros(nb)
                for k, _ in p:
                    row[k] = 1
                for k, _ in q:
                    row[k] = -1
                quad.append(row)
    pick = lambda c: _greedy_rows(np.array(c), var, np.linalg.matrix_rank(np.array(c))) if c else np.zeros((0, nb))
    return pick(tri), pick(quad)


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def _diag(blocks):
    return csr_array(block_diag([coo_array(b) for b in blocks], format="csc"))


def time_blocks(d: Vis):
    """Index of the scan each visibility belongs to, the same for all frequency bands.

    Bands are split into separate scans when averaging; here scans of the same night with
    mean times within 2.5 minutes are identified again.
    """
    scans = np.unique(d.scan)
    key = np.array([d.night[d.scan == s][0] * 1000 + d.t[d.scan == s].mean() for s in scans])
    rank = np.argsort(key)
    group = np.empty(len(scans), int)
    group[rank] = np.concatenate([[0], np.cumsum(np.diff(key[rank]) > 0.042)])
    return group[np.searchsorted(scans, d.scan)]


class ClosureLikelihood:
    """Gaussian likelihood of all independent closures of a data set.

    use = "both" (default), "phase" or "amplitude" selects the closures.
    use = "calibrated" replaces closure amplitudes by calibrated amplitudes, see `_gains`;
    gain_scale widens or narrows the priors on the station gains by a common factor.

    Closures never mix scans, so every matrix is block diagonal and ~99% zeros;
    sparse storage keeps this fast and small (a few MB instead of several hundred).
    """

    def __init__(self, d: Vis, f_grid=F_GRID, use="both", gain_scale=1.0):
        self.d, self.f_grid = d, np.asarray(f_grid)
        rel2 = (d.sig / np.abs(d.vis)) ** 2
        order, T, Q, var = [], [], [], []
        for s in np.unique(d.scan):
            m = np.flatnonzero(d.scan == s)
            t, q = scan_designs(d.s1[m], d.s2[m], rel2[m])
            order.append(m)
            T.append(t if use != "amplitude" else t[:0])
            Q.append(q if use in ("both", "amplitude") else q[:0])
            var.append(rel2[m])
        self.T, self.WT, self.WTT, normT = self._whiten(order, T, [np.diag(v) for v in var])
        self.B = None                       # only used in calibrated mode
        if use == "calibrated":
            order, Q, cov, X = self._gains(d, rel2, gain_scale)
        else:
            cov = [np.diag(v) for v in var]
        self.Q, WQ, self.WQQ, normQ = self._whiten(order, Q, cov)
        amp = np.sqrt(np.maximum(np.abs(d.vis) ** 2 - d.sig ** 2, 1e-12))   # debiased
        self.cp = wrap(self.T @ np.angle(d.vis))
        self.lca = self.Q @ np.log(amp)
        self.WQc = [w @ self.lca for w in WQ]
        self.ncp, self.nca = len(self.cp), len(self.lca)
        self.n = self.ncp + self.nca
        self.norm = [a + b - 0.5 * self.n * np.log(2 * np.pi) for a, b in zip(normT, normQ)]
        if use == "calibrated":
            # Integrate out the night-long offsets (matrix determinant lemma and QR).
            self.B = []
            for k, w in enumerate(self.WQQ):
                q, r = np.linalg.qr(np.vstack([w @ X, np.eye(X.shape[1])]))
                self.B.append(q)
                self.norm[k] -= np.log(np.abs(np.diag(r))).sum()

    def _whiten(self, order, D, cov):
        """W = L^-1 with L L^T = D (cov + f^2) D^T, block by block, for each noise level f."""
        back = np.empty(len(self.d), int)
        back[np.concatenate(order)] = np.arange(len(self.d))
        stack = lambda blocks: csr_array(_diag(blocks).tocsc()[:, back])     # original visibility order
        W, WD, norm = [], [], []
        for f in self.f_grid:
            w = []
            for b, c in zip(D, cov):
                w.append(np.linalg.inv(np.linalg.cholesky(b @ (c + f ** 2 * np.eye(len(c))) @ b.T)))
            norm.append(sum(np.log(np.diag(x)).sum() for x in w))
            W.append(_diag(w))
            WD.append(stack([x @ b for x, b in zip(w, D)]))
        return stack(D), W, WD, norm

    @staticmethod
    def _gains(d, rel2, scale=1.0):
        """Calibrated amplitudes, integrated over station gains with Gaussian priors.

        This adds what closures ignore: are the gains that a source implies plausible?
        ln(gain) of a station is the sum of an offset that is constant for the night and an
        independent error in every scan.  Both have the published prior width, and both are
        shared by all frequency bands, so that one calibration error is counted once.  A
        smaller night-long offset per band allows for the differences between bands.
        """
        st = sorted(set(d.s1) | set(d.s2))
        on = np.array([[float(x in (a, b)) for x in st] for a, b in zip(d.s1, d.s2)])
        A = on * scale * gain_sigma(st)
        block = time_blocks(d)
        order = [np.flatnonzero(block == g) for g in np.unique(block)]
        cov = [np.diag(rel2[m]) + A[m] @ A[m].T for m in order]
        # Night-long parameters: one offset per station, one per station and band, and one
        # free flux scale (rms 3 in ln).
        X = [np.column_stack([A * (d.night == n)[:, None], 3.0 * (d.night == n)]) for n in np.unique(d.night)]
        X += [on * scale * GAIN_SIGMA_BAND * ((d.night == n) & (d.band == b))[:, None] for n in np.unique(d.night) for b in np.unique(d.band)]
        return order, [np.eye(len(m)) for m in order], cov, np.hstack(X)

    def _amp(self, k, x):
        """Whitened amplitude residuals (or derivatives); removes night-long gain offsets."""
        if self.B is None:
            return x
        x = np.concatenate([x, np.zeros((self.B[k].shape[1], *x.shape[1:]))])
        return x - self.B[k] @ (self.B[k].T @ x)

    def residuals(self, model, k=0):
        """Whitened residual vector for noise-grid index k (unit normal if correct)."""
        lv = np.log(model)
        rp = wrap(self.cp - self.T @ lv.imag)
        return np.concatenate([self.WT[k] @ rp, self._amp(k, self.WQc[k] - self.WQQ[k] @ lv.real)])

    def jacobian(self, model, dmodel, k=0):
        """d(residuals)/d(parameters), given dV/d(parameters)."""
        dl = dmodel / model[:, None]
        return -np.vstack([self.WTT[k] @ dl.imag, self._amp(k, self.WQQ[k] @ dl.real)])

    def f_index(self, f):
        return int(np.argmin(np.abs(np.log(self.f_grid / f))))

    def loglike(self, model, k=0):
        r = self.residuals(model, k)
        return self.norm[k] - 0.5 * (r @ r)

    def loglike_all(self, model):
        """loglike at every noise level of the grid (shares the expensive logarithm)."""
        lv = np.log(model)
        rp, la = wrap(self.cp - self.T @ lv.imag), lv.real
        out = np.empty(len(self.f_grid))
        for k in range(len(out)):
            a, b = self.WT[k] @ rp, self._amp(k, self.WQc[k] - self.WQQ[k] @ la)
            out[k] = self.norm[k] - 0.5 * (a @ a + b @ b)
        return out

    def grad_logv(self, model, k=0):
        """loglike and its gradients w.r.t. ln|V| and arg V at every baseline."""
        lv = np.log(model)
        rp = self.WT[k] @ wrap(self.cp - self.T @ lv.imag)
        ra = self._amp(k, self.WQc[k] - self.WQQ[k] @ lv.real)
        return (self.norm[k] - 0.5 * (rp @ rp + ra @ ra),
                self.WQQ[k].T @ ra[:self.nca], self.WTT[k].T @ rp)


def implied_gains(d: Vis, model, f=0.02, per_visibility=False):
    """Station gains that a source model implies: posterior mean of ln(gain).

    Same priors as in calibrated mode.  Returns {station: values}, one per scan and band,
    or a table with one row per visibility and one column per station (0 if not involved).
    """
    st = sorted(set(d.s1) | set(d.s2))
    order, _, cov, X = ClosureLikelihood._gains(d, (d.sig / np.abs(d.vis)) ** 2 + f ** 2)
    C = X @ X.T
    for m, c in zip(order, cov):
        C[np.ix_(m, m)] += c
    y = 0.5 * np.log(np.abs(d.vis) ** 2 - d.sig ** 2) - np.log(np.abs(model))
    w = np.linalg.solve(C, y)
    out, table = {}, np.zeros((len(d), len(st)))
    for c, (x, var) in enumerate(zip(st, gain_sigma(st) ** 2)):
        on, g = (d.s1 == x) | (d.s2 == x), []
        for m in order:
            tonight = on & (d.night == d.night[m[0]])
            for b in np.unique(d.band[m][on[m]]):
                g.append(var * (w[m][on[m]].sum() + w[tonight].sum()) + GAIN_SIGMA_BAND ** 2 * w[tonight & (d.band == b)].sum())
                table[m[on[m] & (d.band[m] == b)], c] = g[-1]
        out[str(x)] = np.array(g)
    return table if per_visibility else out
