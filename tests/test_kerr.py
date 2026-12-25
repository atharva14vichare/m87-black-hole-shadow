import numpy as np
import pytest

from umbra.kerr import Flow, critical_curve, horizon, isco, redshift, trace


def test_textbook_radii():
    assert np.isclose(isco(1e-9), 6, atol=1e-6) and np.isclose(horizon(0.), 2)
    assert np.isclose(isco(.9), 2.3209, atol=1e-3) and np.isclose(isco(-.9), 8.7174, atol=1e-3)


@pytest.mark.parametrize("a", [0.0, 0.5, -0.5, 0.94])
def test_shadow_matches_bardeen(a):
    """Numerically captured rays fill the analytic critical curve."""
    _, e = trace(Flow(a=a), half=8, n=128, return_error=True)
    al, be = critical_curve(a, np.deg2rad(17))
    area = .5 * abs(np.sum(al * np.roll(be, -1) - be * np.roll(al, -1)))
    r_num = np.sqrt(e["captured"].sum() * (16 / 128) ** 2 / np.pi)
    assert np.isclose(r_num, np.sqrt(area / np.pi), rtol=0.01)


def test_constants_of_motion():
    _, e = trace(Flow(a=.9), n=48, return_error=True)
    ok = ~e["captured"]
    assert e["errW"][ok].max() < 1e-5 and e["errU"][ok].max() < 1e-2


def test_redshift_limits():
    fl = Flow(a=0., fk=1.)
    # Face-on circular orbit (L = 0): g = sqrt(1 - 3/r), the textbook result.
    assert np.isclose(redshift(np.array([10.]), np.array([0.]), 0., 0., fl)[0], np.sqrt(1 - .3))
    # The approaching side is blueshifted relative to the receding side.
    g = [redshift(np.array([10.]), np.array([0.]), L, 0., fl)[0] for L in (3., -3.)]
    assert g[0] > g[1]


def test_step_size_convergence():
    a = trace(Flow(a=.5), n=48, steps=700)
    # Tighter inner cut-off changes the image by far less than the EHT can see.
    b = trace(Flow(a=.5), n=48, steps=1400)
    assert np.abs(a - b).sum() / b.sum() < 0.01
