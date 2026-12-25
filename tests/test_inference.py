import numpy as np

from umbra import fit, synth
from umbra.closure import ClosureLikelihood
from umbra.imaging import Imager, ring_features
from umbra.models import Model


def test_imaging_gradient(toy):
    """The hand-derived gradient agrees with finite differences."""
    M = Model("ring1")
    V = M.vis([42, 12, .2, 3., 0], toy.u, toy.v)
    im = Imager(ClosureLikelihood(synth.observe(toy, V, seed=0)), n=16)
    rng = np.random.default_rng(0)
    z, h = rng.normal(0, .3, 256), 1e-5
    _, g = im.logpost(z)
    for i in rng.integers(0, 256, 8):
        e = np.zeros(256); e[i] = h
        fd = (im.logpost(z + e)[0] - im.logpost(z - e)[0]) / (2 * h)
        assert np.isclose(fd, g[i], rtol=1e-4, atol=1e-3)


def test_parameter_recovery_and_evidence(toy):
    """The ring is recovered, and sequential Monte Carlo agrees with nested sampling."""
    M = Model("ring1")
    p = np.array([42, 12, .2, 3., np.log(.02)])
    L = ClosureLikelihood(synth.observe(toy, M.vis(p, toy.u, toy.v), f=.02, seed=4))
    r = fit.evidence(L, M, restarts=20, hops=0, particles=1000)
    d = r["samples"][:, 0]
    assert abs(d.mean() - 42) < 4 * d.std()
    n = fit.nested(L, M, nlive=200)
    assert abs(n["logz"] - r["logz"]) < 4 * n["logzerr"]
    assert abs(n["samples"][:, 0].std() / d.std() - 1) < .25


def test_evidence_is_repeatable_with_interchangeable_components(toy):
    """Independent runs agree on ln Z and on the diameter for a 13-parameter model."""
    M = Model("ring1", 2)
    p = np.array([42, 12, .2, 3., .3, -30, 10, 20, .2, 25, 30, 15, np.log(.02)])
    L = ClosureLikelihood(synth.observe(toy, M.vis(p, toy.u, toy.v), f=.02, seed=4))
    a, b = (fit.evidence(L, M, restarts=5, hops=10, init=[p], particles=600, moves=10, seed=s) for s in (1, 2))
    assert abs(a["logz"] - b["logz"]) < 1
    da, db = a["samples"][:, 0], b["samples"][:, 0]
    assert abs(da.mean() - db.mean()) < .5 * da.std() and abs(da.mean() - 42) < 4 * da.std()


def test_search_finds_the_truth(toy):
    """With two extra components the search must reach at least the true likelihood."""
    M = Model("ring1", 2)
    p = np.array([42, 12, .2, 3., .3, -30, 10, 20, .2, 25, 30, 15, np.log(.02)])
    L = ClosureLikelihood(synth.observe(toy, M.vis(p, toy.u, toy.v), f=.02, seed=4))
    s = fit.Search(L, M, seed=1)
    truth = s.best_noise(p[:-1])[0]
    r = s.run(60, 120).result()
    assert r["lnl"] >= truth - 0.5 and abs(r["params"]["d"] - 42) < 1.5


def test_ring_features():
    c = (np.arange(32) - 15.5) * 4.
    E, N = np.meshgrid(-c, c)
    r, ph = np.hypot(E, N), np.arctan2(E, N)
    f = ring_features(np.exp(-(r - 21) ** 2 / 50) * (1 + .4 * np.cos(ph - np.pi)), 4.)
    assert abs(f["d"] - 42) < 3 and abs(f["pa"] - np.pi) < .1 and f["depth"] > .8
    assert ring_features(np.exp(-r ** 2 / 400), 4.)["depth"] < .3


def test_persistence_model():
    """Equal nightly diameters favour one persistent size; unrelated ones do not."""
    from umbra.summary import persistence
    rng = np.random.default_rng(0)
    same = persistence({i: rng.normal(44, .8, 5000) for i in range(6)}, .5)
    diff = persistence({i: rng.normal(m, .8, 5000) for i, m in enumerate((15, 30, 42, 57, 70, 85))}, .5)
    assert same["ln_b_persistent"] > 8 and abs(same["mean"] - 44) < 1 and same["scatter"][2] < 1
    assert diff["ln_b_persistent"] < 1 and diff["scatter"][2] > 8
