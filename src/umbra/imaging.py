"""Non-parametric Bayesian imaging from closures only.

The image is I = softmax(m + sigma * F z), with z ~ N(0, 1) per pixel.  F correlates
neighbouring pixels (a log-normal random-field prior) and m is a broad centred
Gaussian.  Nothing in this prior knows about rings.  The posterior over ~1000
pixels is sampled with preconditioned Hamiltonian Monte Carlo and a hand-derived gradient.
The non-closing error is held at 2%, the level set by trivial closure triangles.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .closure import ClosureLikelihood
from .models import UAS


class Imager:
    def __init__(self, L: ClosureLikelihood, n=32, fov=128.0, sigma=1.2, corr=14.0, prior_fwhm=70.0, f=0.02):
        self.L, self.n, self.pix, self.sigma = L, n, fov / n, sigma
        c = (np.arange(n) - (n - 1) / 2) * self.pix
        self.x, self.y = (q.ravel() for q in np.meshgrid(-c, c))      # East = -column
        self.A = np.exp(-2j * np.pi * UAS * (np.outer(L.d.u, self.x) + np.outer(L.d.v, self.y)))
        # Triangle x triangle (bilinear) pixel response
        self.A *= (np.sinc(L.d.u * self.pix * UAS) * np.sinc(L.d.v * self.pix * UAS))[:, None] ** 2
        self.m = -4 * np.log(2) * (self.x ** 2 + self.y ** 2) / prior_fwhm ** 2
        k = np.fft.fftfreq(n, self.pix)
        P = (1 + (k[:, None] ** 2 + k[None, :] ** 2) * (2 * np.pi * corr / 2.355) ** 2) ** -1.5
        self.filt = P / np.sqrt((P ** 2).mean())
        self.k = L.f_index(f)

    def F(self, z):
        return np.fft.ifft2(np.fft.fft2(z.reshape(self.n, self.n)) * self.filt).real.ravel()

    def image(self, z):
        s = self.m + self.sigma * self.F(z)
        e = np.exp(s - s.max())
        return e / e.sum()

    def logpost(self, z):
        """ln posterior and gradient. Chain rule: closures -> ln V -> I -> softmax -> z."""
        I = self.image(z)
        V = self.A @ I
        ll, ga, gp = self.L.grad_logv(V, self.k)
        gI = (((ga - 1j * gp) / V) @ self.A).real
        # Closures ignore position; pin the centroid softly (2 uas) to stop drift.
        cx, cy = I @ self.x, I @ self.y
        gI -= (cx * self.x + cy * self.y) / 4
        gs = I * (gI - I @ gI)
        return ll - (cx ** 2 + cy ** 2) / 8 - 0.5 * z @ z, self.sigma * self.F(gs) - z

    def map(self, starts=6, seed=0, maxiter=600):
        rng = np.random.default_rng(seed)
        best = None
        for _ in range(starts):
            r = minimize(lambda z: tuple(-q for q in self.logpost(z)), 0.3 * rng.standard_normal(self.n ** 2),
                         jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter))
            if best is None or r.fun < best.fun:
                best = r
        return best.x

    def whitener(self, z):
        """C with C C^T = (1 + J^T J)^-1, J = d(residuals)/dz: the local posterior shape."""
        L, k, N = self.L, self.k, self.n ** 2
        I = self.image(z)
        F = np.array([self.F(e) for e in np.eye(N)])                    # symmetric
        dI = self.sigma * (I[:, None] * F - np.outer(I, I @ F))
        dlv = (self.A @ dI) / (self.A @ I)[:, None]
        J = np.vstack([L.WT[k] @ (L.T @ dlv.imag), L.WQQ[k] @ dlv.real])
        ch = np.linalg.cholesky(np.eye(N) + J.T @ J)
        return np.linalg.inv(ch).T

    def sample(self, z, warm=(60, 60, 80), keep=250, seed=0):
        """Warm up in stages, re-estimating the curvature at the current state each time.

        The curvature at the posterior peak is a poor guide in high dimension, because
        the probability mass lies elsewhere (the typical set).
        """
        for i, w in enumerate(warm[:-1]):
            z = self.hmc(z, warm=w, keep=1, seed=100 * seed + i)["z"]
        return self.hmc(z, warm=warm[-1], keep=keep, seed=100 * seed + 99)

    def hmc(self, z0, warm=250, keep=400, length=1.5, seed=0):
        """HMC in y, where z = z0 + C y, with dual-averaging steps (Hoffman & Gelman 2014)."""
        rng = np.random.default_rng(seed)
        C = self.whitener(z0)

        def post(y):
            lp, g = self.logpost(z0 + C @ y)
            return lp, g @ C

        y = np.zeros(len(z0))
        lp, g = post(y)
        eps, Hb, leb, mu = 0.05, 0.0, 0.0, np.log(0.5)
        out, acc, lps = [], [], []
        for it in range(warm + keep):
            p = rng.standard_normal(len(y))
            H0 = lp - 0.5 * p @ p
            steps = min(max(1, int(length * rng.uniform(0.6, 1.4) / eps)), 60)
            q, gq = y, g
            p = p + 0.5 * eps * gq
            for s in range(steps):
                q = q + eps * p
                lq, gq = post(q)
                p = p + (eps if s < steps - 1 else 0.5 * eps) * gq
            dH = lq - 0.5 * p @ p - H0
            a = np.exp(min(0.0, dH)) if np.isfinite(dH) else 0.0
            if rng.random() < a:
                y, lp, g = q, lq, gq
            if it < warm:
                t = it + 1
                Hb += (0.8 - a - Hb) / (t + 10)
                le = mu - np.sqrt(t) / 0.05 * Hb
                leb += t ** -0.75 * (le - leb)
                eps = np.exp(le if t < warm else leb)
            else:
                out.append(self.image(z0 + C @ y).reshape(self.n, self.n))
                acc.append(a); lps.append(lp)
        return dict(images=np.array(out), accept=float(np.mean(acc)), eps=float(eps), lp=np.array(lps), z=z0 + C @ y)


def ring_features(img, pix, blur=0.0):
    """Diameter, brightness PA and central depth of an image, with no ring assumed.

    The centre is the point from which the radius of peak brightness varies least
    with direction (as in EHT Paper IV).  depth = 1 - (centre brightness)/(mean peak
    brightness): near 1 for a ring, about 0 for a filled or centrally peaked source.
    """
    from scipy.ndimage import map_coordinates
    from scipy.ndimage import gaussian_filter
    if blur:
        img = gaussian_filter(img, blur / 2.355 / pix)
    n = img.shape[0]
    th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    r = np.arange(0, 45, 0.75)

    def polar(cx, cy):
        X, Y = cx + np.outer(np.sin(th), r), cy + np.outer(np.cos(th), r)       # East, North
        return map_coordinates(img, [Y / pix + (n - 1) / 2, -X / pix + (n - 1) / 2], order=1)

    best = None
    c = (np.arange(n) - (n - 1) / 2) * pix
    tot = img.sum()
    x0, y0 = (img.sum(0) @ -c) / tot, (img.sum(1) @ c) / tot
    for step, span in ((4.0, 12.0), (1.0, 3.0)):
        g = np.arange(-span, span + 1e-9, step)
        bx, by = (x0, y0) if best is None else best[1:3]
        for cx in bx + g:
            for cy in by + g:
                P = polar(cx, cy)
                rp = r[np.argmax(P, 1)]
                if rp.mean() < 5:
                    continue
                q = rp.std() / rp.mean()
                if best is None or q < best[0]:
                    best = (q, cx, cy, P, rp)
    if best is None:
        return dict(d=0.0, pa=np.nan, depth=0.0, scatter=np.nan)
    q, cx, cy, P, rp = best
    pk = P.max(1)
    return dict(d=float(2 * rp.mean()), pa=float(np.angle(pk @ np.exp(1j * th)) % (2 * np.pi)),
                depth=float(1 - P[:, r < 5].mean() / pk.mean()), scatter=float(q))
