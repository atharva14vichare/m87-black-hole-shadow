import numpy as np

from umbra import synth
from umbra.closure import F_GRID, ClosureLikelihood, wrap
from umbra.models import Model, mring


def _obs(toy, **kw):
    V = mring(toy.u, toy.v, 42, 12, [0.2], [3.0])
    return V, synth.observe(toy, V, min_snr=0, **kw)


def test_counts_match_theory(toy):
    L = ClosureLikelihood(_obs(toy, seed=1)[1])
    assert L.ncp == 6 * (6 * 5 // 2) and L.nca == 6 * (7 * 4 // 2)     # (N-1)(N-2)/2, N(N-3)/2


def test_station_gains_cancel_exactly(toy):
    """Arbitrary complex gains must leave the likelihood unchanged."""
    V, d = _obs(toy, seed=1)
    L0 = ClosureLikelihood(d)
    rng = np.random.default_rng(0)
    g = {(s, a): np.exp(rng.normal() + 6.28j * rng.random()) for s in range(6) for a in set(d.s1) | set(d.s2)}
    G = np.array([g[s, a] * np.conj(g[s, b]) for s, a, b in zip(d.scan, d.s1, d.s2)])
    d2 = d.select(slice(None)); d2.vis = d.vis * G; d2.sig = d.sig * np.abs(G)
    assert np.isclose(L0.loglike(V, 20), ClosureLikelihood(d2).loglike(V, 20), atol=1e-6)


def test_equals_gain_marginalisation(toy):
    """chi^2 of minimal closures equals the residual after fitting free gains.

    This is an independent route to the same number: weighted least squares for
    station phases and log-amplitudes, with no closure ever formed.
    """
    V, d = _obs(toy, seed=2, f=0.01, gain_amp=0.05)
    L = ClosureLikelihood(d)
    k = 25
    r = L.residuals(V, k)
    var = (d.sig / np.abs(d.vis)) ** 2 + L.f_grid[k] ** 2
    amp = 0.5 * np.log(np.abs(d.vis) ** 2 - d.sig ** 2) - np.log(np.abs(V))
    chi = 0.0
    for s in range(6):
        m = d.scan == s
        st = sorted(set(d.s1[m]) | set(d.s2[m]))
        A = np.array([[float(x == a) for x in st] for a in d.s1[m]])
        B = np.array([[float(x == b) for x in st] for b in d.s2[m]])
        w = 1 / np.sqrt(var[m])
        D = (A + B) * w[:, None]
        chi += np.sum((amp[m] * w - D @ np.linalg.lstsq(D, amp[m] * w, rcond=None)[0]) ** 2)
    assert np.isclose(chi, np.sum(r[L.ncp:] ** 2), rtol=1e-8)


def test_chi2_statistics(toy):
    """With the right model and noise, the whitened residuals are unit normal."""
    c, k = [], 6
    for s in range(20):
        # Simulate exactly at a grid value of f, so there is no rounding of the noise.
        V, d = _obs(toy, seed=s, f=F_GRID[k])
        c.append(np.mean(ClosureLikelihood(d).residuals(V, k) ** 2))
    assert abs(np.mean(c) - 1) < 0.05


def test_wrap():
    assert np.allclose(wrap(np.array([3.5, -3.5, 0.1])), [3.5 - 2 * np.pi, 2 * np.pi - 3.5, 0.1])


def test_calibrated_mode_reduces_to_closures(toy, monkeypatch):
    """With infinitely uncertain gains, calibrated amplitudes know only what closures know.

    ln L differences between two source models must then agree.  With realistic gain
    priors they must not: that is the extra information.
    """
    from umbra import closure
    A, B = Model("ring1"), Model("gauss", 1)
    va = A.vis([42, 12, .2, 3., 0], toy.u, toy.v)
    vb = B.vis([45, .7, 1., .3, 20, -10, 30, 0], toy.u, toy.v)
    d = synth.observe(toy, va, f=.02, seed=2, min_snr=0)

    def difference(use):
        L = ClosureLikelihood(d, f_grid=[.05], use=use)
        return L.loglike(va) - L.loglike(vb)

    realistic = difference("calibrated")
    monkeypatch.setattr(closure, "GAIN_SIGMA", 300.0)
    monkeypatch.setattr(closure, "GAIN_SIGMA_POOR", 300.0)
    assert np.isclose(difference("calibrated"), difference("both"), rtol=1e-4)
    assert abs(realistic - difference("both")) > 1


def _two_bands(a, b):
    from umbra.data import _stack
    b = b.select(slice(None))
    b.band = b.band + 1
    return _stack([a, b])


def test_calibrated_mode_matches_brute_force(toy):
    """The fast likelihood equals a multivariate normal with the full covariance matrix.

    Two frequency bands: they share the night-long offsets and the errors of each scan,
    and each band has a small offset of its own.
    """
    from scipy.stats import multivariate_normal
    from umbra.closure import GAIN_SIGMA_BAND, gain_sigma
    V, d = _obs(toy, seed=3)
    d = _two_bands(d, _obs(toy, seed=4)[1])
    V = np.r_[V, V]
    f = .05
    st = sorted(set(d.s1) | set(d.s2))
    on = np.array([[float(x in ab) for x in st] for ab in zip(d.s1, d.s2)])
    A = on * gain_sigma(st)
    same_scan, same_band = (q[:, None] == q[None] for q in (d.t, d.band))
    C = (np.diag((d.sig / abs(d.vis)) ** 2 + f ** 2) + A @ A.T * same_scan + A @ A.T
         + GAIN_SIGMA_BAND ** 2 * on @ on.T * same_band + 9.0)
    y = .5 * np.log(abs(d.vis) ** 2 - d.sig ** 2) - np.log(abs(V))
    fast = ClosureLikelihood(d, [f], "calibrated").loglike(V) - ClosureLikelihood(d, [f], "phase").loglike(V)
    assert np.isclose(fast, multivariate_normal.logpdf(y, np.zeros(len(y)), C), rtol=1e-9)


def test_calibrated_mode_expects_the_assumed_gains(toy):
    """Gains drawn from the prior give chi^2 = n under the calibrated likelihood."""
    d = _two_bands(toy, toy)
    V = mring(d.u, d.v, 42, 12, [0.2], [3.0])
    z = []
    for s in range(40):
        q = synth.observe(d, V, f=.02, seed=s, min_snr=0, log_gains=synth.prior_gains(d, np.random.default_rng(s)).sum(1))
        L = ClosureLikelihood(q, [.02], "calibrated")
        r = L.residuals(V)[L.ncp:]
        z.append((r @ r - L.nca) / np.sqrt(2 * L.nca))
    assert abs(np.mean(z)) < 4 / np.sqrt(len(z)) and np.std(z) < 1.6


def test_a_repeated_night_is_as_precise_as_the_real_one(toy):
    """Same brightness and same weak telescope, however the model is normalised."""
    V, real = _obs(toy, seed=1, gain_amp=.02, flux=.2)
    weak = (real.s1 == "LM") | (real.s2 == "LM")
    real.vis = real.vis * np.where(weak, .5, 1)
    a, b = (synth.repeat_night(real, k * V, V, seed=2) for k in (1, 4))
    assert np.allclose(a.vis, b.vis) and len(a) == len(real)
    for m in (weak, ~weak):
        x = [np.median(abs(synth.repeat_night(real, V, V, seed=s).vis[m]) / abs(real.vis[m])) for s in range(20)]
        assert np.isclose(np.median(x), 1, atol=.15)


def test_implied_gains_recovers_known_offsets(toy):
    """Constant station offsets are read back from the data, given the right source."""
    from umbra.closure import implied_gains
    V = mring(toy.u, toy.v, 42, 12, [0.2], [3.0])
    off = dict(AA=.1, AP=-.1, AZ=.15, JC=-.2, LM=-.6, PV=.05, SM=0.)
    d = toy.select(slice(None))
    d.vis = .6 * V * np.exp([off[a] + off[b] for a, b in zip(d.s1, d.s2)])
    got = implied_gains(d, V)
    assert all(abs(np.median(got[x]) - off[x]) < .03 for x in off)
