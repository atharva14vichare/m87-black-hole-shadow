"""Model fitting: global maximum-likelihood search, evidence, and nested sampling."""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp

from .closure import ClosureLikelihood
from .models import Model


class Search:
    """Global search for the best fit of one model to one data set.

    Closure likelihoods are rugged: phases wrap and components can swap roles, so a
    single optimiser start succeeds only a few per cent of the time.  Two
    complementary strategies are combined:

    * restarts from random points, annealed: the noise level f starts high, which
      smooths the likelihood, and is then lowered;
    * hops, which re-draw one component of a good solution and re-optimise.

    Each local optimisation is Levenberg-Marquardt with analytic derivatives.
    """

    def __init__(self, L: ClosureLikelihood, model: Model, seed=0):
        self.L, self.M, self.rng = L, model, np.random.default_rng(seed)
        self.u, self.v = L.d.u, L.d.v
        self.n = model.ndim - 1                               # source parameters, without ln f
        self.lo, self.hi = model.lo[:-1].copy(), model.hi[:-1].copy()
        self.per = list(model.periodic)
        self.lo[self.per], self.hi[self.per] = -np.inf, np.inf     # angles are free
        self.modes = []                                       # (lnL, x, k), best first

    def draw(self):
        return self.M.prior(self.rng.uniform(0.02, 0.98, self.M.ndim))[:-1]

    def lm(self, x, k, nit=25, tol=1e-3):
        """Levenberg-Marquardt within the prior bounds at fixed noise level."""
        L, M, u, v = self.L, self.M, self.u, self.v
        x = np.clip(x, self.lo, self.hi)
        lam = 1e-2
        V, D = M.vis_jac(x, u, v)
        r = L.residuals(V, k)
        c = r @ r
        for _ in range(nit):
            J = L.jacobian(V, D, k)
            g, A = J.T @ r, J.T @ J
            free = ~(((x <= self.lo) & (g > 0)) | ((x >= self.hi) & (g < 0)))
            if not free.any():
                break
            # Scale to unit diagonal: parameters span many orders of magnitude.
            sc = 1 / np.sqrt(np.diag(A)[free] + 1e-12 * np.trace(A) + 1e-30)
            Af, gf = A[np.ix_(free, free)] * np.outer(sc, sc), g[free] * sc
            eye = np.eye(len(sc))
            for _ in range(7):
                dx = np.zeros(self.n)
                dx[free] = -sc * np.linalg.solve(Af + (lam + 1e-9) * eye, gf)
                y = np.clip(x + dx, self.lo, self.hi)
                Vy = M.vis(y, u, v)
                ry = L.residuals(Vy, k)
                cy = ry @ ry
                if cy < c:
                    break
                lam *= 5
            else:
                break
            done = c - cy < tol * (1 + c * 1e-3)
            x, r, c, lam = y, ry, cy, max(lam / 5, 1e-7)
            if done:
                break
            V, D = M.vis_jac(x, u, v)
        return x

    def best_noise(self, x):
        ll = self.L.loglike_all(self.M.vis(x, self.u, self.v))
        k = int(np.argmax(ll))
        return ll[k], k

    def polish(self, x, rounds=4):
        ll, k = self.best_noise(x)
        for _ in range(rounds):
            x = self.lm(x, k, nit=40)
            new, k = self.best_noise(x)
            if new - ll < 0.01:
                break
            ll = new
        return new, x, k

    def add(self, x):
        """Coarse optimisation; full polish only if it could matter."""
        ll, _ = self.best_noise(x)
        if self.modes and ll < self.modes[0][0] - 60:
            return
        m = self.polish(x)
        if not any(abs(m[0] - q[0]) < 0.02 for q in self.modes):
            self.modes = sorted(self.modes + [m], key=lambda t: -t[0])[:12]

    def restarts(self, n):
        kh, kl = self.L.f_index(0.3), self.L.f_index(0.06)
        for _ in range(n):
            self.add(self.lm(self.lm(self.draw(), kh, 12), kl, 15))
        return self

    def hops(self, n):
        ig = self.n - 4 * self.M.ng
        for _ in range(n):
            # Usually improve the best mode, sometimes a runner-up.
            j = 0 if self.rng.random() < 0.7 else self.rng.integers(min(4, len(self.modes)))
            x, y = self.modes[j][1].copy(), self.draw()
            c = self.rng.integers(self.M.ng + 1)
            s = slice(0, ig) if c == self.M.ng else slice(ig + 4 * c, ig + 4 * c + 4)
            x[s] = y[s]
            k = self.L.f_index(self.rng.choice([0.3, 0.1, 0.04]))
            self.add(self.lm(self.lm(x, k, 12), self.L.f_index(0.04), 15))
        return self

    def run(self, restarts=80, hops=120, init=()):
        for x in init:
            x = np.asarray(x, float)[:self.n]
            self.add(x)
            # A solution from elsewhere may start far down the slope, so anneal it too.
            self.add(self.lm(self.lm(x, self.L.f_index(0.1), 12), self.L.f_index(0.04), 15))
        return self.restarts(restarts).hops(hops)

    def result(self):
        ll, x, k = self.modes[0]
        x = x.copy()
        x[self.per] = np.mod(x[self.per], self.M.hi[self.per])
        return dict(model=self.M.name, params=dict(zip(self.M.names, [*x.tolist(), float(np.log(self.L.f_grid[k]))])),
                    lnl=float(ll), f=float(self.L.f_grid[k]), n=self.L.n, ndim=self.M.ndim,
                    bic=float(self.M.ndim * np.log(self.L.n) - 2 * ll))


def maximum_likelihood(L, model, restarts=80, hops=120, seed=0, init=()):
    return Search(L, model, seed).run(restarts, hops, init).result()


def _sort_gaussians(x, model):
    """Relabel the interchangeable nuisance Gaussians so that x1 < x2 < ..."""
    x = x.copy()
    if model.ng > 1:
        i = model.ndim - 1 - 4 * model.ng
        g = x[i:i + 4 * model.ng].reshape(-1, 4)
        x[i:i + 4 * model.ng] = g[np.argsort(g[:, 1])].ravel()
    return x


class Mixture:
    """Mixture of multivariate Student-t distributions (heavy tails, nu = 6)."""

    def __init__(self, mu, cov, nu=6.0):
        self.mu, self.cov, self.nu = list(mu), list(cov), nu
        self.K, self.nd = len(mu), len(mu[0])
        self.pi = np.full(self.K, 1 / self.K)

    def components(self, X):
        """ln of each weighted component density at every row of X."""
        nu, nd = self.nu, self.nd
        out = np.empty((len(X), self.K))
        for c in range(self.K):
            ch = np.linalg.cholesky(self.cov[c])
            z = np.linalg.solve(ch, (X - self.mu[c]).T)
            out[:, c] = (gammaln((nu + nd) / 2) - gammaln(nu / 2) - nd / 2 * np.log(nu * np.pi)
                         - np.log(np.diag(ch)).sum() - (nu + nd) / 2 * np.log1p((z ** 2).sum(0) / nu))
        return out + np.log(self.pi)

    def logpdf(self, X):
        return logsumexp(self.components(X), 1)

    def draw(self, rng, m):
        comp = rng.choice(self.K, m, p=self.pi)
        X = np.empty((m, self.nd))
        for c in range(self.K):
            i = np.flatnonzero(comp == c)
            t = rng.standard_normal((len(i), self.nd)) / np.sqrt(rng.chisquare(self.nu, len(i)) / self.nu)[:, None]
            X[i] = self.mu[c] + t @ np.linalg.cholesky(self.cov[c]).T
        return X

    def adapt(self, X, logtarget, floor):
        """One step of population Monte Carlo (Cappe et al. 2008): move towards the target."""
        parts = self.components(X)
        lq = logsumexp(parts, 1)
        lw = logtarget - lq
        w = np.exp(lw - logsumexp(lw))
        ess = 1 / (w ** 2).sum()
        w = np.minimum(w, 10 / np.sqrt(len(X)))        # truncation keeps this stable in high dimension
        R = np.exp(parts - lq[:, None]) * (w / w.sum())[:, None]
        for c in range(self.K):
            s = R[:, c].sum()
            self.pi[c] = max(s, 0.01)
            if s > 0 and s ** 2 / (R[:, c] ** 2).sum() > 2 * self.nd:
                self.mu[c] = R[:, c] @ X / s
                dX = X - self.mu[c]
                self.cov[c] = (R[:, c] * dX.T) @ dX / s + floor
        self.pi /= self.pi.sum()
        return ess


def evidence(L: ClosureLikelihood, model: Model, restarts=80, hops=120, init=(), n=4000, iters=10,
             particles=2000, moves=20, seed=0):
    """Evidence Z and posterior samples, by sequential Monte Carlo from a fitted start.

    1. The global search supplies the likelihood modes.
    2. A Student-t mixture q is centred on them, with Gauss-Newton covariances, and
       adapted towards the posterior.
    3. Particles drawn from q are carried to the posterior through the distributions
       q^(1-t) (L pi)^t, t = 0 -> 1 (Del Moral et al. 2006).  Each step reweights,
       resamples and then moves the particles by Metropolis updates.  The product of the
       mean weights estimates Z.
    """
    rng = np.random.default_rng(seed)
    u, v, nd = L.d.u, L.d.v, model.ndim
    S = Search(L, model, seed).run(restarts, hops, init)
    width, top = model.hi - model.lo, S.modes[0][0]
    dlf = np.log(L.f_grid[1] / L.f_grid[0])
    ref, mu, cov = None, [], []
    for ll, x, k in S.modes[:8]:
        if ll < top - 25:
            continue
        x = _sort_gaussians(np.append(x, np.log(L.f_grid[k])), model)
        ref = x if ref is None else ref
        for i in model.periodic:
            x[i] = ref[i] + (x[i] - ref[i] + width[i] / 2) % width[i] - width[i] / 2
        if any(np.all(np.abs(x - m) < 0.01 * width) for m in mu):
            continue
        J = L.jacobian(*model.vis_jac(x, u, v), k)
        C = np.zeros((nd, nd))
        # A weak prior term keeps poorly constrained directions finite.
        C[:-1, :-1] = np.linalg.inv(J.T @ J + np.diag((3.5 / width[:-1]) ** 2))
        C[-1, -1] = 0.5 / L.n + dlf ** 2
        mu.append(x)
        cov.append(C)
    q = Mixture(mu, cov)
    lo, hi = model.lo.copy(), model.hi.copy()
    for i in model.periodic:
        lo[i], hi[i] = ref[i] - width[i] / 2, ref[i] + width[i] / 2
    ig = nd - 1 - 4 * model.ng

    def target(X):
        """ln likelihood inside the prior box; Gaussians are ordered in x (they are interchangeable)."""
        out = np.full(len(X), -np.inf)
        ok = np.all((X >= lo) & (X <= hi), 1)
        if model.ng > 1:
            ok &= np.all(np.diff(X[:, ig + 1:nd - 1:4], axis=1) >= 0, 1)
        for j in np.flatnonzero(ok):
            out[j] = L.loglike(model.vis(X[j], u, v), L.f_index(np.exp(X[j, -1])))
        return out

    for _ in range(iters):
        X = q.draw(rng, n)
        ess = q.adapt(X, target(X), 1e-9 * np.diag(width ** 2))

    # Start: draws from q that fall inside the prior box.
    X = q.draw(rng, 6 * particles)
    lt = target(X)
    ok = np.isfinite(lt)
    logz = np.log(ok.mean()) - np.log(width).sum() + gammaln(model.ng + 1)      # ng! equivalent labellings
    X, lt = X[ok][:particles], lt[ok][:particles]
    lq, N = q.logpdf(X), len(X)
    chol = np.array([np.linalg.cholesky(c) for c in q.cov])
    t, scale, steps, acc = 0.0, 1.0, 0, []
    while t < 1:
        inc = lt - lq
        # Largest step in t that keeps 60% of the particles effective.
        a, b = 0.0, 1 - t
        frac = lambda d: (lambda w: w.sum() ** 2 / (w ** 2).sum() / N)(np.exp(d * (inc - inc.max())))
        if frac(b) < 0.6:
            for _ in range(40):
                m = (a + b) / 2
                a, b = (m, b) if frac(m) > 0.6 else (a, m)
            b = a
        logz += logsumexp(b * inc) - np.log(N)
        w = np.exp(b * inc - logsumexp(b * inc))
        i = np.searchsorted(np.cumsum(w), (rng.random() + np.arange(N)) / N).clip(0, N - 1)
        X, lt, lq = X[i], lt[i], lq[i]
        t, steps = (1.0 if t + b > 1 - 1e-9 else t + b), steps + 1
        for mv in range(moves * (3 if t == 1 else 1)):
            size = scale * np.exp(rng.normal(0, 0.7, N))[:, None]
            if mv % 2:              # random walk with the shape of one mixture component
                c = rng.choice(q.K, N, p=q.pi)
                step = np.einsum("nij,nj->ni", chol[c], rng.standard_normal((N, nd))) * 2.38 / np.sqrt(nd) * size
            else:                   # difference of two particles; full differences jump between modes
                i, j = rng.integers(0, N, (2, N))
                step = (X[i] - X[j]) * np.where(rng.random(N)[:, None] < 0.1, 1.0, 2.38 / np.sqrt(2 * nd) * size)
            Y = X + step
            ly = target(Y)
            g = np.isfinite(ly)
            lqy = np.full(N, -np.inf)
            lqy[g] = q.logpdf(Y[g])
            dl = np.full(N, -np.inf)
            dl[g] = t * (ly[g] - lt[g]) + (1 - t) * (lqy[g] - lq[g])
            h = np.log(rng.random(N)) < dl
            X[h], lt[h], lq[h] = Y[h], ly[h], lqy[h]
            acc.append(h.mean())
            scale *= np.exp(h.mean() - 0.25)
    for i in model.periodic:
        X[:, i] %= model.hi[i]
    return dict(model=model.name, names=model.names, logz=float(logz), samples=X, lnl_max=float(top), modes=q.K,
                ess_start=float(ess), steps=steps, accept=float(np.mean(acc)))


def nested(L: ClosureLikelihood, model: Model, nlive=300, dlogz=0.5, seed=0):
    """Static nested sampling with dynesty: an independent check of ``evidence``."""
    import dynesty
    u, v = L.d.u, L.d.v

    def loglike(p):
        return L.loglike(model.vis(p, u, v), L.f_index(np.exp(p[-1])))

    rs = np.random.default_rng(seed)
    s = dynesty.NestedSampler(loglike, model.prior, model.ndim, nlive=nlive, sample="rwalk",
                              periodic=model.periodic or None, rstate=rs)
    s.run_nested(dlogz=dlogz, print_progress=False)
    r = s.results
    return dict(model=model.name, names=model.names, logz=float(r.logz[-1]), logzerr=float(r.logzerr[-1]),
                samples=r.samples_equal(rstate=rs), ncall=int(np.sum(r.ncall)))
