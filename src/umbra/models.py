"""Geometric source models with analytic Fourier transforms.

All fluxes are fractions of the compact flux: closures carry no absolute flux or
position information.  Angles in uas, position angles in radians East of North.
"""
from __future__ import annotations

import numpy as np
from scipy.special import j0, j1

UAS = np.pi / 180 / 3600 / 1e6
_G = np.pi ** 2 / (4 * np.log(2))


def gauss(u, v, fwhm, q=1.0, pa=0.0):
    """Elliptical Gaussian; major-axis FWHM along pa, axis ratio q <= 1."""
    a = u * np.sin(pa) + v * np.cos(pa)
    b = u * np.cos(pa) - v * np.sin(pa)
    return np.exp(-_G * (fwhm * UAS) ** 2 * (a ** 2 + (q * b) ** 2))


def bessels(z, m):
    """J_0..J_m by upward recurrence (safe here: m <= 4 and z is floored)."""
    z = np.maximum(z, 1e-2)
    J = [j0(z), j1(z)]
    for k in range(1, m):
        J.append(2 * k / z * J[k] - J[k - 1])
    return J


def mring(u, v, d, w, amps, pas):
    """Ring of diameter d convolved with a Gaussian of FWHM w.

    Azimuthal brightness: 1 + 2 sum_k A_k cos[k (phi - phi_k)] (Johnson+ 2020).
    """
    rho, phi = np.hypot(u, v), np.arctan2(u, v)
    z = np.pi * d * UAS * rho
    J = bessels(z, len(amps))
    out = J[0].astype(complex)
    for k, (A, p) in enumerate(zip(amps, pas), 1):
        out += 2 * A * (-1j) ** k * J[k] * np.cos(k * (phi - p))
    return out * gauss(u, v, w)


def disk(u, v, d, w, slope, pa):
    """Uniform disk with a linear brightness gradient, blurred by FWHM w."""
    rho, phi = np.hypot(u, v), np.arctan2(u, v)
    z = np.maximum(np.pi * d * UAS * rho, 1e-2)
    J = bessels(z, 2)
    return (2 * J[1] / z - 2j * slope * J[2] / z * np.cos(phi - pa)) * gauss(u, v, w)


class Model:
    """A core component plus ``ng`` circular Gaussians that absorb extra structure.

    ``core`` is 'ring1'...'ring4', 'disk' or 'gauss'.  The last parameter is
    always ln f, the log fractional non-closing error.
    """

    def __init__(self, core: str, ng: int = 0, f_range=(0.01, 0.4)):
        self.core, self.ng = core, ng
        P = []
        if core.startswith("ring"):
            self.m = int(core[4:])
            P += [("d", 10, 90), ("w", 1, 40)]
            for k in range(1, self.m + 1):
                P += [(f"A{k}", 0, 0.5), (f"pa{k}", 0, 2 * np.pi / k)]
        elif core == "disk":
            P += [("d", 10, 120), ("w", 1, 40), ("slope", 0, 1), ("pa1", 0, 2 * np.pi)]
        elif core == "gauss":
            P += [("fwhm", 5, 100), ("q", 0.1, 1), ("pa", 0, np.pi)]
        else:
            raise ValueError(core)
        for j in range(1, ng + 1):
            P += [(f"g{j}", 0, 1), (f"x{j}", -80, 80), (f"y{j}", -80, 80), (f"s{j}", 2, 80)]
        P += [("lnf", np.log(f_range[0]), np.log(f_range[1]))]
        self.names = [p[0] for p in P]
        self.lo = np.array([p[1] for p in P], float)
        self.hi = np.array([p[2] for p in P], float)
        self.ndim = len(P)
        self.periodic = [i for i, n in enumerate(self.names) if n.startswith("pa")]
        self.name = core + (f"+{ng}g" if ng else "")

    def prior(self, cube):
        return self.lo + cube * (self.hi - self.lo)

    def vis(self, p, u, v):
        return self._eval(p, u, v, False)[0]

    def vis_jac(self, p, u, v):
        """Visibilities and their derivatives with respect to every source parameter."""
        return self._eval(p, u, v, True)

    def _eval(self, p, u, v, jac):
        # Everything is written out here (rather than composed from the functions
        # above) so that the model and its analytic derivatives share their work.
        rho2 = u * u + v * v
        D = []
        if self.core == "gauss":
            fw, q, pa = p[:3]
            i = 3
            s, c = np.sin(pa), np.cos(pa)
            a, b = u * s + v * c, u * c - v * s
            G = _G * UAS ** 2
            e = a * a + q * q * b * b
            out = np.exp(-G * fw * fw * e).astype(complex)
            if jac:
                D += [-2 * G * fw * e * out, -2 * G * fw * fw * q * b * b * out,
                      -2 * G * fw * fw * a * b * (1 - q * q) * out]
        else:
            d, w = p[:2]
            rho, phi = np.sqrt(rho2), np.arctan2(u, v)
            k0 = np.pi * UAS * rho
            z = np.maximum(d * k0, 1e-2)
            B = np.exp(-_G * (w * UAS) ** 2 * rho2)
            if self.core == "disk":
                i = 4
                sl, pa = p[2:4]
                J = bessels(z, 2)
                c = np.cos(phi - pa)
                out = (2 * J[1] / z - 2j * sl * J[2] / z * c) * B
                if jac:
                    D += [k0 * (-2 * J[2] / z - 2j * sl * c * (J[1] / z - 3 * J[2] / z ** 2)) * B,
                          -2 * _G * w * UAS ** 2 * rho2 * out,
                          -2j * J[2] / z * c * B, -2j * sl * J[2] / z * np.sin(phi - pa) * B]
            else:
                i = 2 + 2 * self.m
                J = bessels(z, self.m)
                H, dH, dA = J[0].astype(complex), -J[1].astype(complex), []
                for k in range(1, self.m + 1):
                    A, pk = p[2 * k], p[2 * k + 1]
                    t = 2 * (-1j) ** k * np.cos(k * (phi - pk))
                    H += A * t * J[k]
                    if jac:
                        dH += A * t * (J[k - 1] - k * J[k] / z)
                        dA += [t * J[k] * B, 2 * A * (-1j) ** k * J[k] * k * np.sin(k * (phi - pk)) * B]
                out = H * B
                if jac:
                    D += [k0 * dH * B, -2 * _G * w * UAS ** 2 * rho2 * out] + dA
        # Fluxes g_j are relative to the core, which has unit flux.
        for _ in range(self.ng):
            g, x, y, s = p[i:i + 4]
            C = np.exp(-_G * (s * UAS) ** 2 * rho2 - 2j * np.pi * UAS * (u * x + v * y))
            out = out + g * C
            if jac:
                gC = g * C
                D += [C, -2j * np.pi * UAS * u * gC, -2j * np.pi * UAS * v * gC, -2 * _G * s * UAS ** 2 * rho2 * gC]
            i += 4
        return out, (np.array(D).T if jac else None)
