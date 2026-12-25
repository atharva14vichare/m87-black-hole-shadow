import numpy as np
import pytest

from umbra import synth
from umbra.models import Model, UAS, disk, gauss, mring

N, PIX = 401, 0.6
C = (np.arange(N) - N // 2) * PIX
E, NN = np.meshgrid(C, C)                 # East, North
RNG = np.random.default_rng(0)
U, V = RNG.normal(0, 3e9, (2, 40))


def numeric(I):
    return np.array([(I * np.exp(-2j * np.pi * UAS * (a * E + b * NN))).sum() for a, b in zip(U, V)]) / I.sum()


def test_gaussian():
    a, b = E * np.sin(.5) + NN * np.cos(.5), E * np.cos(.5) - NN * np.sin(.5)
    I = np.exp(-4 * np.log(2) * ((a / 40) ** 2 + (b / 20) ** 2))
    assert np.allclose(gauss(U, V, 40, .5, .5), numeric(I), atol=1e-6)


def test_mring():
    from scipy.special import ive
    s = 12 / 2.354820045
    r, ph, R = np.hypot(E, NN), np.arctan2(E, NN), 21.0
    z = r * R / s ** 2
    I = np.exp(-(r - R) ** 2 / (2 * s * s)) * (ive(0, z) + 2 * .3 * ive(1, z) * np.cos(ph - 2.) + 2 * .1 * ive(2, z) * np.cos(2 * (ph - .4)))
    assert np.allclose(mring(U, V, 42, 12, [.3, .1], [2., .4]), numeric(I), atol=1e-5)


def test_disk():
    I = np.where(np.hypot(E, NN) < 30, 1 + .5 * (E * np.sin(1.) + NN * np.cos(1.)) / 30, 0)
    assert np.allclose(disk(U, V, 60, 1e-3, .5, 1.), numeric(I), atol=6e-3)


def test_image_vis_orientation():
    """A pixel placed to the East (left on the sky plot) must land at +x."""
    img = np.zeros((11, 11)); img[5, 0] = 1            # leftmost column = East
    assert np.allclose(synth.image_vis(img, 4, U, V), np.exp(-2j * np.pi * UAS * U * 20))
    img = np.zeros((11, 11)); img[10, 5] = 1           # top = North; rotate by 90 deg -> East
    assert np.allclose(synth.image_vis(img, 4, U, V, pa=np.pi / 2), np.exp(-2j * np.pi * UAS * U * 20))


@pytest.mark.parametrize("core,ng", [("ring2", 2), ("disk", 1), ("gauss", 3)])
def test_flux_is_positive_sum(core, ng):
    M = Model(core, ng)
    p = M.prior(np.full(M.ndim, .5))
    g = p[[i for i, n in enumerate(M.names) if n.startswith("g")]].sum()
    assert np.isclose(M.vis(p, np.array([1.]), np.array([0.]))[0].real, 1 + g, atol=1e-3)


@pytest.mark.parametrize("core,ng", [("ring3", 2), ("disk", 2), ("gauss", 2)])
def test_analytic_derivatives(core, ng):
    """Model derivatives agree with central finite differences for every parameter."""
    M = Model(core, ng)
    p = M.prior(np.random.default_rng(1).uniform(.2, .8, M.ndim))[:-1]
    _, D = M.vis_jac(p, U, V)
    for i in range(len(p)):
        h = 1e-6 * (M.hi[i] - M.lo[i])
        e = np.zeros(len(p)); e[i] = h
        fd = (M.vis(p + e, U, V) - M.vis(p - e, U, V)) / (2 * h)
        assert np.allclose(D[:, i], fd, atol=1e-6 * max(1, np.abs(fd).max())), M.names[i]


def test_fast_path_equals_reference():
    """The optimised model evaluation equals the readable reference functions."""
    r = Model("ring2", 1)
    p = r.prior(np.full(r.ndim, .37))
    ref = mring(U, V, p[0], p[1], [p[2], p[4]], [p[3], p[5]]) + p[6] * gauss(U, V, p[9]) * np.exp(-2j * np.pi * UAS * (U * p[7] + V * p[8]))
    assert np.allclose(r.vis(p, U, V), ref)
    m = Model("disk")
    q = m.prior(np.full(m.ndim, .37))
    assert np.allclose(m.vis(q, U, V), disk(U, V, *q[:4]))
