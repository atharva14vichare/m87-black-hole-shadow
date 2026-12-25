"""General-relativistic ray tracing of optically thin flows around a Kerr black hole.

Units G = M = c = 1.  Null geodesics in Boyer-Lindquist coordinates separate; in
Mino time tau, with w = 1/r and mu = cos(theta), they obey *polynomial* equations

    (dw/dtau)^2  = W(w) = 1 + (a^2 - L^2 - Q) w^2 + 2[(L - a)^2 + Q] w^3 - a^2 Q w^4
    (dmu/dtau)^2 = U(mu) = Q - (Q + L^2 - a^2) mu^2 - a^2 mu^4

for unit photon energy, angular momentum L and Carter constant Q.  Integrating the
second-order forms w'' = W'(w)/2 and mu'' = U'(mu)/2 passes smoothly through turning
points and starts exactly at infinity (w = 0).  The emission models used here are
stationary and axisymmetric, so t and phi are never needed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def horizon(a):
    return 1 + np.sqrt(1 - a * a)


def isco(a):
    """Prograde (a > 0) or retrograde (a < 0) innermost stable circular orbit."""
    z1 = 1 + np.cbrt(1 - a * a) * (np.cbrt(1 + a) + np.cbrt(1 - a))
    z2 = np.sqrt(3 * a * a + z1 * z1)
    return 3 + z2 - np.sign(a) * np.sqrt((3 - z1) * (3 + z1 + 2 * z2))


def critical_curve(a, inc, n=400):
    """Bardeen's (1973) analytic shadow boundary: screen coordinates (alpha, beta)."""
    if abs(a) < 1e-6:
        t = np.linspace(0, 2 * np.pi, n)
        return np.sqrt(27) * np.cos(t), np.sqrt(27) * np.sin(t)
    ph = lambda s: 2 * (1 + np.cos(2 / 3 * np.arccos(s * abs(a))))
    r = np.linspace(ph(-1), ph(1), 20001)[1:-1]
    L = a + r / a * (r - 2 * (r * r - 2 * r + a * a) / (r - 1))
    # Q from the double-root conditions R = R' = 0:
    D = r * r - 2 * r + a * a
    Q = (r * r + a * a - a * L) ** 2 / D - (L - a) ** 2
    alpha = -L / np.sin(inc)
    b2 = Q + (a * np.cos(inc)) ** 2 - (L / np.tan(inc)) ** 2
    ok = b2 >= 0
    al, be = alpha[ok], np.sqrt(b2[ok])
    return np.concatenate([al, al[::-1]]), np.concatenate([be, -be[::-1]])


@dataclass
class Flow:
    """Semi-analytic radiatively inefficient accretion flow.

    Emissivity j ~ r^-p exp(-cot^2(theta) / 2h^2) nu^-s.  The velocity interpolates
    between circular motion (plunging inside the ISCO) and radial free fall:
    fk = 1 is Keplerian and fk = 0 free fall (cf. Pu et al. 2016).
    """
    a: float = 0.5
    p: float = 3.0
    h: float = 0.3
    fk: float = 0.7
    s: float = 1.0
    r_in: float = 0.0       # optional inner truncation of the emission


def _metric(r, mu, a):
    s2 = np.maximum(1 - mu * mu, 1e-12)
    S = r * r + (a * mu) ** 2
    D = r * r - 2 * r + a * a
    return S, D, s2, -(1 - 2 * r / S), -2 * a * r * s2 / S, (r * r + a * a + 2 * a * a * r * s2 / S) * s2


def _circular(r, a):
    """Omega and u^r of equatorial circular orbits, or of the plunge inside the ISCO."""
    rm = isco(a) if a != 0 else 6.0
    om = lambda x: 1 / (x ** 1.5 + a)
    S, D, _, gtt, gtp, gpp = _metric(rm, 0.0, a)
    ut = 1 / np.sqrt(-(gtt + 2 * gtp * om(rm) + gpp * om(rm) ** 2))
    E, l = -(gtt + gtp * om(rm)) * ut, (gtp + gpp * om(rm)) * ut
    S, D, _, gtt, gtp, gpp = _metric(r, 0.0, a)
    # Conserved E and l during the plunge:
    ut_p, up_p = (gpp * E + gtp * l) / D, -(gtp * E + gtt * l) / D
    ur2 = -(1 - E * ut_p + l * up_p) * D / (r * r)
    inside = r < rm
    return np.where(inside, up_p / ut_p, om(np.maximum(r, rm))), np.where(inside, -np.sqrt(np.maximum(ur2, 0)), 0.0)


def redshift(r, mu, L, pr, fl: Flow):
    """g = nu_obs / nu_emitted for photon momentum (-1, pr, *, L)."""
    a = fl.a
    S, D, s2, gtt, gtp, gpp = _metric(r, mu, a)
    om_k, ur_k = _circular(r, a)
    om_f = 2 * a * r / ((r * r + a * a) ** 2 - D * a * a * s2)
    ur_f = -np.sqrt(2 * r * (r * r + a * a)) / S
    om = om_f + fl.fk * (om_k - om_f)
    ur = ur_f + fl.fk * (ur_k - ur_f)
    den = -(gtt + 2 * gtp * om + gpp * om * om)
    ut = np.sqrt((1 + S / D * ur * ur) / np.maximum(den, 1e-9))
    nu = ut * (1 - L * om) - pr * ur
    return np.where((den > 1e-6) & (nu > 1e-6), 1 / np.maximum(nu, 1e-6), 0.0)


def trace(fl: Flow, inc_deg=17.0, half=16.0, n=96, steps=700, r_max=60.0, return_error=False):
    """Image on an n x n screen spanning +-half (units GM/c^2); image[iy, ix].

    The projected spin axis points to +y and +x is to its right.  Classical RK4 with
    a step that shrinks near the hole; intensity integral g^(2+s) j Sigma dtau.
    """
    a, inc = fl.a, np.deg2rad(inc_deg)
    x = (np.arange(n) + 0.5) / n * 2 * half - half
    al, be = (q.ravel() for q in np.meshgrid(x, x))
    L = -al * np.sin(inc)
    Q = be ** 2 + (al ** 2 - a * a) * np.cos(inc) ** 2
    k1, k2, k3 = a * a - L ** 2 - Q, (L - a) ** 2 + Q, a * a * Q
    m1 = Q + L ** 2 - a * a
    acc = lambda w, mu: (k1 * w + 3 * k2 * w * w - 2 * k3 * w ** 3, -m1 * mu - 2 * a * a * mu ** 3)
    w, dw = np.zeros_like(al), np.ones_like(al)
    mu, dmu = np.full_like(al, np.cos(inc)), be * np.sin(inc)
    I = np.zeros_like(al)
    wh = 1 / (horizon(a) * 1.005)
    alive = np.ones(len(al), bool)
    b = np.sqrt(al ** 2 + be ** 2) + 3
    for _ in range(steps):
        h = np.where(alive, 0.012 * 6 / b * np.where(w < 1 / r_max, 2.0, 1.0), 0.0)
        A1 = acc(w, mu)
        A2 = acc(w + h / 2 * dw, mu + h / 2 * dmu)
        A3 = acc(w + h / 2 * dw + h * h / 4 * A1[0], mu + h / 2 * dmu + h * h / 4 * A1[1])
        A4 = acc(w + h * dw + h * h / 2 * A2[0], mu + h * dmu + h * h / 2 * A2[1])
        w = w + h * dw + h * h / 6 * (A1[0] + A2[0] + A3[0])
        mu = mu + h * dmu + h * h / 6 * (A1[1] + A2[1] + A3[1])
        dw = dw + h / 6 * (A1[0] + 2 * A2[0] + 2 * A3[0] + A4[0])
        dmu = dmu + h / 6 * (A1[1] + 2 * A2[1] + 2 * A3[1] + A4[1])
        alive &= (w < wh) & (w > 0)
        em = alive & (w > 1 / r_max)
        if em.any():
            r, m = 1 / w[em], np.clip(mu[em], -1, 1)
            S, D, s2, *_ = _metric(r, m, a)
            # dr/dtau = -dw/w^2 along the backward ray; the photon itself moves the
            # other way, so p_r = -(dr/dtau)/Delta.
            pr = dw[em] * r * r / D
            g = redshift(r, m, L[em], pr, fl)
            j = r ** -fl.p * np.exp(-m * m / s2 / (2 * fl.h ** 2)) * (r > fl.r_in)
            I[em] += g ** (2 + fl.s) * j * S * h[em]
        if not alive.any():
            break
    img = I.reshape(n, n)
    if return_error:
        W = 1 + k1 * w ** 2 + 2 * k2 * w ** 3 - k3 * w ** 4
        U = Q - m1 * mu ** 2 - a * a * mu ** 4
        return img, dict(w=w, captured=w >= wh, errW=np.abs(dw ** 2 - W), errU=np.abs(dmu ** 2 - U), alpha=al, beta=be)
    return img
