"""Command line pipeline.  Every job is cached in results/, so runs can be resumed.

    umbra fetch        download the public data (7 MB) and verify checksums
    umbra deep         best fits of 27 source models to every night (global search)
    umbra share1       search again from the best solutions of other nights and smaller models
    umbra share2       ... and once more
    umbra beyond       even larger models for the richest night
    umbra variants     repeat the comparison with calibrated amplitudes, or without one telescope
    umbra gainprior    ... and with half or twice the assumed errors of the station gains
    umbra fit          Bayesian evidences and posteriors
    umbra robust       drop telescopes, bands, phases or amplitudes and refit
    umbra power        what would this analysis say if the source had no ring?
    umbra coverage     are the quoted diameter errors large enough?
    umbra reliability  how often does the global search miss the true solution?
    umbra calibrate    Kerr ray tracing -> ratio of ring diameter to GM/Dc^2
    umbra image        non-parametric posterior images, real and synthetic
    umbra summary      combine everything into results/summary.json
    umbra figures      draw the figures
    umbra paper        write the numbers and tables of the paper
    umbra all          everything above, in order
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # parallelism is across jobs instead

import argparse
import json
import time
from multiprocessing import get_context

import numpy as np

from .data import EPOCHS, JOINT, ROOT, fetch, load_epoch
from .closure import ClosureLikelihood
from .models import Model
from . import fit, imaging, kerr, synth

RES = ROOT / "results"
REF = "2017-04-11"      # best coverage of 2017

# The complexity ladder: "ring2+1" is a ring with 2 azimuthal modes plus 1 Gaussian.
# Both families are extended until more components no longer improve the BIC.
RINGS = ["ring1+0", "ring2+0", "ring1+1", "ring2+1", "ring3+1", "ring2+2", "ring3+2", "ring2+3", "ring3+3",
         "ring2+4", "ring3+4", "ring2+5", "ring3+5"]
NULLS = ["gauss+1", "gauss+2", "gauss+3", "gauss+4", "gauss+5", "gauss+6", "gauss+7",
         "disk+0", "disk+1", "disk+2", "disk+3", "disk+4", "disk+5", "disk+6"]
# Rings refitted when many fits are needed (robustness, calibration).
RING_SET = ["ring1+1", "ring2+1", "ring3+1", "ring2+2", "ring3+2", "ring2+3", "ring3+3"]
# The four independent data sets: consecutive nights of 2017 are combined.
INDEPENDENT = (*JOINT, "2018-04-21", "2018-04-25")
# Models for which the search is tested on simulated data.
RELIABILITY = ("gauss+5", "ring3+3", "disk+4", "gauss+4", "ring2+3", "disk+3", "ring3+2", "ring2+2")
NIGHT_2018, STATIONS_2018 = "2018-04-21", ["AA", "AP", "AZ", "GL", "JC", "LM", "PV", "SM"]


def mk(tag) -> Model:
    c, g = tag.split("+")
    return Model(c, int(g))


def _write(path, fill):
    """Write next to the target and rename, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    with open(tmp, "wb") as f:
        fill(f)
    os.replace(tmp, path)


def _save(path, obj):
    _write(path, lambda f: f.write((json.dumps(obj, indent=1) + "\n").encode()))


def _save_arrays(path, **arrays):
    _write(path, lambda f: np.savez_compressed(f, **arrays))


def _vec(tag, r):
    return np.array([r["params"][k] for k in mk(tag).names])


def deep_best(ep, tag):
    """Best result of the deep search for one night and model."""
    rs = [json.loads(p.read_text()) for p in (RES / "deep").glob(f"{ep}_{tag}_*.json")]
    return max(rs, key=lambda q: q["lnl"])


def look(tag, p):
    """Diameter and bright side as seen in the image of a whole model, extra blobs included.

    In flexible models a blob on top of the ring can trade off with the ring's own
    brightness asymmetry, so the ring parameters alone do not say which side is bright.
    """
    return imaging.ring_features(synth.render(mk(tag), p, n=80, pix=2.0), 2.0)


def fitted(ep, d, tags=RINGS):
    """Visibilities of the best fit of one family to a night."""
    t = _best({t: deep_best(ep, t) for t in tags}, tags)
    return mk(t).vis(_vec(t, deep_best(ep, t)), d.u, d.v)


def winners(tags, sets=(*EPOCHS, *JOINT)):
    """Models of one family that have the lowest BIC on at least one data set."""
    best = {min(tags, key=lambda t: deep_best(e, t)["bic"]) for e in sets}
    return [t for t in tags if t in best]


def window(ep, tags, width=30):
    """Models within `width` in BIC of the best of their family: the rest carry no weight."""
    b = {t: deep_best(ep, t)["bic"] for t in tags if mk(t).ng}
    return [t for t in b if b[t] - min(b.values()) < width]


def _fits(L, tags, restarts, hops, seed, init=None):
    init = init or {}
    return {t: fit.maximum_likelihood(L, mk(t), restarts, hops, seed, init.get(t, ())) for t in tags}


def _best(fits, tags):
    return min(tags, key=lambda t: fits[t]["bic"])


# --- jobs ------------------------------------------------------------------------
def job_deep(a):
    ep, tag, s = a
    M = mk(tag)
    r = fit.maximum_likelihood(ClosureLikelihood(load_epoch(ep)), M, restarts=120, hops=120 + 120 * M.ng, seed=300 + s)
    _save(RES / "deep" / f"{ep}_{tag}_{s}.json", dict(epoch=ep, tag=tag, seed=s, **r))


def _deep_jobs():
    # Three independent searches, or one where `share` does most of the work.
    seeds = lambda t: 3 if 1 <= mk(t).ng <= 4 else 1
    J = [(e, t, s) for e in (*EPOCHS, *JOINT) for t in RINGS + NULLS for s in range(seeds(t))]
    return sorted(J, key=lambda j: -mk(j[1]).ndim)


def job_share(a):
    """Second search, started from what worked elsewhere (the same rules for both families).

    Starting points are the best solutions of the same model on every other night, and of
    the next smaller model on this night plus one random Gaussian.  A source that explains
    several nights, ring or not, is therefore found on all of them.
    """
    ep, tag, rnd = a
    M, rng = mk(tag), np.random.default_rng(900 + rnd)
    init = [_vec(tag, deep_best(e, tag)) for e in (*EPOCHS, *JOINT)]
    small = f"{M.core}+{M.ng - 1}"
    if small in RINGS + NULLS:
        x = _vec(small, deep_best(ep, small))
        for _ in range(12):
            new = [rng.uniform(.02, .4), *rng.uniform(-50, 50, 2), rng.uniform(5, 50)]
            init.append(np.r_[x[:-1], new, x[-1]])
    r = fit.maximum_likelihood(ClosureLikelihood(load_epoch(ep)), M, restarts=0, hops=80 * M.ng, seed=900 + rnd, init=init)
    _save(RES / "deep" / f"{ep}_{tag}_share{rnd}.json", dict(epoch=ep, tag=tag, seed=f"share{rnd}", **r))


def _share_jobs(rnd):
    # Smaller models first, because each one seeds the next.
    return [(e, t, rnd) for t in sorted((t for t in RINGS + NULLS if mk(t).ng), key=lambda t: mk(t).ndim) for e in (*EPOCHS, *JOINT)]


def job_beyond(a):
    """One step beyond the ladder on 21 April 2018, where larger models still improve."""
    tag, seed = a
    M, rng = mk(tag), np.random.default_rng(seed)
    x = _vec(f"{M.core}+{M.ng - 1}", deep_best(NIGHT_2018, f"{M.core}+{M.ng - 1}"))
    init = [np.r_[x[:-1], rng.uniform(.02, .4), rng.uniform(-50, 50, 2), rng.uniform(5, 50), x[-1]] for _ in range(20)]
    r = fit.maximum_likelihood(ClosureLikelihood(load_epoch(NIGHT_2018)), M, restarts=60, hops=120 * M.ng, seed=seed, init=init)
    _save(RES / "beyond" / f"{tag}_{seed}.json", dict(epoch=NIGHT_2018, tag=tag, seed=seed, **r))


def job_variant(a):
    """Repeat the ring / no-ring comparison with different information.

    "calibrated": use calibrated amplitudes with priors on the station gains instead of
    closure amplitudes.  "no-XX": remove one telescope from 21 April 2018.
    """
    ep, tag, var = a
    M = mk(tag)
    d = load_epoch(ep, drop_station=var[3:] if var.startswith("no-") else None)
    L = ClosureLikelihood(d, use="calibrated" if var == "calibrated" else "both")
    init = [_vec(tag, deep_best(e, tag)) for e in (*EPOCHS, *JOINT)]
    r = fit.maximum_likelihood(L, M, restarts=40, hops=60 * M.ng, seed=5, init=init)
    _save(RES / "variants" / f"{ep}_{var}_{tag}.json", dict(epoch=ep, tag=tag, variant=var, **r))


def _variant_jobs():
    V = [(e, "calibrated") for e in (*JOINT, *EPOCHS)] + [(NIGHT_2018, f"no-{s}") for s in STATIONS_2018]
    return [(e, t, v) for t in sorted((t for t in RINGS + NULLS if mk(t).ng), key=lambda t: -mk(t).ndim) for e, v in V]


def calibrated_best(ep, tag):
    return json.loads((RES / "variants" / f"{ep}_calibrated_{tag}.json").read_text())


def job_gainprior(a):
    """Does the calibrated comparison depend on how far the station gains are trusted?"""
    ep, tag, scale = a
    M = mk(tag)
    L = ClosureLikelihood(load_epoch(ep), use="calibrated", gain_scale=scale)
    init = [_vec(tag, calibrated_best(e, tag)) for e in (*EPOCHS, *JOINT)]
    r = fit.maximum_likelihood(L, M, restarts=20, hops=40 * M.ng, seed=6, init=init)
    _save(RES / "gainprior" / f"{ep}_{scale:g}_{tag}.json", dict(epoch=ep, tag=tag, scale=scale, **r))


def _gainprior_jobs(width=30):
    # Only models that come close to the best of their family in the calibrated fits.
    J = []
    for e in INDEPENDENT:
        for S in (RINGS, NULLS):
            b = {t: calibrated_best(e, t)["bic"] for t in S if mk(t).ng}
            J += [(e, t, s) for t in b if b[t] - min(b.values()) < width for s in (0.5, 2.0)]
    return sorted(J, key=lambda j: -mk(j[1]).ndim)


def job_fit(a):
    """Two independent evidence runs: their difference shows the real error on ln Z."""
    ep, tag = a
    L, M = ClosureLikelihood(load_epoch(ep)), mk(tag)
    init = [_vec(tag, deep_best(ep, tag))]
    runs = [fit.evidence(L, M, restarts=20, hops=30 * M.ng, init=init, seed=s) for s in (1, 2)]
    S = np.concatenate([r.pop("samples") for r in runs])
    seen = [look(tag, x) for x in S[::20]] if tag in RINGS else []
    _save_arrays(RES / "fit" / f"{ep}_{tag}.npz", samples=S.astype("f4"),
                 **{f"image_{k}": np.array([q[k] for q in seen]) for k in ("d", "pa")})
    lz = np.array([r["logz"] for r in runs])
    _save(RES / "fit" / f"{ep}_{tag}.json",
          dict(epoch=ep, tag=tag, n=L.n, ndim=M.ndim, logz=float(np.logaddexp(*lz) - np.log(2)), logz_runs=lz.tolist(),
               mean=S.mean(0).tolist(), std=S.std(0).tolist(), names=M.names, lnl_max=max(r["lnl_max"] for r in runs),
               **{k: [r[k] for r in runs] for k in ("steps", "accept", "ess_start", "modes")}))


def job_robust(a):
    """Refit after removing a station, all bands but one, or one class of closure."""
    ep, var = a
    kind, _, val = var.partition(":")
    kw = {"station": lambda: dict(drop_station=val), "band": lambda: dict(band=int(val)),
          "snr": lambda: dict(min_snr=float(val))}.get(kind, dict)()
    L = ClosureLikelihood(load_epoch(ep, **kw), use=val if kind == "only" else "both")
    warm = lambda tags: {t: [_vec(t, deep_best(ep, t))] for t in tags}
    F = _fits(L, RING_SET, 30, 60, 11, warm(RING_SET))
    b = _best(F, RING_SET)
    q = look(b, _vec(b, F[b]))
    out = dict(epoch=ep, variant=var, n=L.n, best=b, d=F[b]["params"]["d"], d_image=q["d"], pa_image=q["pa"])
    if kind == "band":          # does each frequency band prefer a ring on its own?
        R, N = winners(RINGS), winners(NULLS)
        F |= _fits(L, N, 60, 240, 11, warm(N))
        F |= _fits(L, R, 60, 240, 11, warm(R))
        out["dbic"] = F[_best(F, N)]["bic"] - F[_best(F, R)]["bic"]
    _save(RES / "robust" / f"{ep}_{var.replace(':', '-')}.json", out)


def _variants(ep):
    st = ["AA", "AP", "AZ", "JC", "PV", "SM"] + (["LM"] if ep != "2018-04-25" else []) + (["GL"] if ep[:4] == "2018" else [])
    return ([f"station:{s}" for s in st] + [f"band:{b}" for b in range(len(EPOCHS[ep][1]))]
            + ["only:phase", "only:amplitude", "snr:2", "snr:6"])


def flow_image(rng):
    """Ray-traced image of a random accretion flow: screen brightness, pixel size in GM/c^2."""
    par = dict(a=float(rng.uniform(-.94, .94)), p=float(rng.uniform(2, 5)), h=float(rng.uniform(.1, .6)), fk=float(rng.uniform(0, 1)))
    half, n = 18.0, 96
    img = kerr.trace(kerr.Flow(**par), inc_deg=17.0, half=half, n=n)
    # Toy turbulence: multiply by a log-normal field (rms 0-0.6, scale 2-6 GM/c^2).
    rms, ell = float(rng.uniform(0, .6)), float(rng.uniform(2, 6))
    k = np.fft.fftfreq(n, 2 * half / n)
    flt = np.exp(-2 * (np.pi * ell / 2.355) ** 2 * (k[:, None] ** 2 + k[None] ** 2))
    fld = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * flt).real
    return img * np.exp(rms * fld / fld.std()), 2 * half / n, dict(turb_rms=rms, turb_scale=ell, **par)


def job_power(a):
    """Simulate a data set with a known source and compare the two families again.

    truth = "null": the best ring-free fit to the real data, i.e. the impostor most able to
    fool us.  truth = "hole": a ray-traced black hole (those whose image is not a narrow ring,
    unlike M87*, are discarded later).  Only models that win on some real data set are
    refitted.  The impostor's parameters are also given to the search, so its
    own family is never under-fitted.  Every data set is judged twice: from closures alone
    and with calibrated amplitudes, for station gains drawn from their prior.
    """
    ep, truth, i = a
    d = load_epoch(ep)
    fams = dict(ring=winners(RINGS, INDEPENDENT), null=winners(NULLS, INDEPENDENT))
    rng = np.random.default_rng(1000 + i)
    B = {q: deep_best(ep, q) for S in fams.values() for q in S}
    t = _best(B, fams["null" if truth == "null" else "ring"])
    real = V = mk(t).vis(_vec(t, B[t]), d.u, d.v)
    par = dict(truth_model=t)
    if truth == "hole":
        img, pix, par = flow_image(rng)
        par["theta_g"] = float(rng.uniform(3.4, 4.0))
        V = synth.image_vis(img, pix * par["theta_g"], d.u, d.v, pa=rng.uniform(0, 2 * np.pi))
    sim = synth.repeat_night(d, V, real, f=B[t]["f"], seed=1000 + i)
    tags = [q for S in fams.values() for q in S]
    known = {t: [_vec(t, B[t])]} if truth == "null" else {}
    F, G = {}, {}
    L, C = ClosureLikelihood(sim), ClosureLikelihood(sim, use="calibrated")
    for q in tags:
        F |= _fits(L, [q], 100, 100 * mk(q).ng, i, known)
        G |= _fits(C, [q], 20, 30 * mk(q).ng, i, {q: [_vec(q, F[q]), *known.get(q, [])]})
    dbic = lambda F: F[_best(F, fams["null"])]["bic"] - F[_best(F, fams["ring"])]["bic"]
    r, q = (_best(F, fams[k]) for k in ("ring", "null"))
    _save(RES / "power" / f"{ep}_{truth}_{i:02d}.json",
          dict(epoch=ep, truth=truth, i=i, dbic=dbic(F), dbic_calibrated=dbic(G), best_ring=r, best_null=q,
               bic={k: v["bic"] for k, v in F.items()}, d=F[r]["params"]["d"],
               w_over_d=F[r]["params"]["w"] / F[r]["params"]["d"], **par))


def job_coverage(i):
    rng = np.random.default_rng(7000 + i)
    d, M = load_epoch(REF), Model("ring1", 1)
    p = np.array([rng.uniform(30, 55), rng.uniform(5, 20), rng.uniform(.05, .35), rng.uniform(0, 2 * np.pi),
                  rng.uniform(.1, .5), rng.uniform(-40, 40), rng.uniform(-40, 40), rng.uniform(15, 50), np.log(.02)])
    L = ClosureLikelihood(synth.repeat_night(d, M.vis(p, d.u, d.v), fitted(REF, d), f=.02, seed=i))
    r = fit.evidence(L, M, restarts=60, hops=80, seed=i)
    x = r["samples"][:, 0]
    _save(RES / "coverage" / f"{i:03d}.json", dict(i=i, d_true=p[0], rank=float((x < p[0]).mean()),
                                                   mean=float(x.mean()), std=float(x.std()), logz=r["logz"]))


def job_reliability(a):
    """Known random source -> does the search reach at least the true likelihood?"""
    tag, i = a
    rng = np.random.default_rng(100 + i)
    d, M = load_epoch(REF), mk(tag)
    p = M.prior(rng.uniform(.12, .88, M.ndim))
    p[-1] = np.log(.02)
    for j, n in enumerate(M.names):
        p[j] = {"g": rng.uniform(.1, .5), "x": rng.uniform(-40, 40), "y": rng.uniform(-40, 40),
                "A": rng.uniform(.05, .35)}.get(n[0], p[j])
    L = ClosureLikelihood(synth.repeat_night(d, M.vis(p, d.u, d.v), fitted(REF, d), f=.02, seed=i))
    truth = fit.Search(L, M).best_noise(p[:-1])[0]
    r = fit.maximum_likelihood(L, M, 120, 120 + 120 * M.ng, seed=i)          # one seed of `deep`
    _save(RES / "reliability" / f"{tag}_{i:02d}.json", dict(tag=tag, i=i, lnl_true=float(truth), lnl_found=r["lnl"]))


def job_calibrate(i):
    """Ray-trace a random accretion flow, observe it with the EHT, fit it like the data."""
    rng = np.random.default_rng(4000 + i)
    img, pix, par = flow_image(rng)
    theta = float(rng.uniform(3.0, 4.2))
    ep = list(EPOCHS)[i % len(EPOCHS)]
    d = load_epoch(ep)
    V = synth.image_vis(img, pix * theta, d.u, d.v, pa=rng.uniform(0, 2 * np.pi))
    F = _fits(ClosureLikelihood(synth.observe(d, V, f=.02, seed=i)), RING_SET, 30, 50, i)
    t = _best(F, RING_SET)
    b, P = F[t], F[t]["params"]
    seen = look(t, _vec(t, F[t]))
    _save(RES / "calibration" / f"{i:03d}.json", dict(
        i=i, epoch=ep, theta_g=theta, **par, best=t, alpha=P["d"] / theta, alpha_image=seen["d"] / theta,
        f=b["f"], w_over_d=P["w"] / P["d"], A1=P["A1"], alpha_by_model={t: r["params"]["d"] / theta for t, r in F.items()}))


def job_image(a):
    name, chain = a
    d = load_epoch(name if name in EPOCHS else REF)
    if name not in EPOCHS:          # "sim-ring" / "sim-null": known truth, REF coverage
        tags = RINGS if name == "sim-ring" else NULLS
        V = fitted(REF, d, tags)
        d = synth.repeat_night(d, V, V, f=.02, seed=77)
    im = imaging.Imager(ClosureLikelihood(d))
    r = im.sample(im.map(starts=4, seed=chain), seed=chain)
    X = r["images"][::2]
    feats = [imaging.ring_features(x, im.pix) for x in X]
    _save_arrays(RES / "image" / f"{name}_{chain}.npz", images=(X * X[0].size).astype("f2"), pix=im.pix, lp=r["lp"],
                 accept=r["accept"], eps=r["eps"], **{k: np.array([q[k] for q in feats]) for k in feats[0]})


_slow_first = lambda jobs: sorted(jobs, key=lambda j: not str(j[0]).startswith("2018-04-21"))
STAGES = {
    "deep": (job_deep, _deep_jobs, lambda a: f"{a[0]}_{a[1]}_{a[2]}.json"),
    "share1": (job_share, lambda: _share_jobs(1), lambda a: f"{a[0]}_{a[1]}_share{a[2]}.json"),
    "share2": (job_share, lambda: _share_jobs(2), lambda a: f"{a[0]}_{a[1]}_share{a[2]}.json"),
    "beyond": (job_beyond, lambda: [(t, i) for i in (1, 2) for t in ("gauss+8", "ring2+6", "ring3+6")], lambda a: f"{a[0]}_{a[1]}.json"),
    "variants": (job_variant, _variant_jobs, lambda a: f"{a[0]}_{a[2]}_{a[1]}.json"),
    "gainprior": (job_gainprior, _gainprior_jobs, lambda a: f"{a[0]}_{a[2]:g}_{a[1]}.json"),
    "fit": (job_fit, lambda: sorted(((e, t) for e in (*JOINT, *EPOCHS) for S in (RINGS, NULLS) for t in window(e, S)), key=lambda a: -mk(a[1]).ndim),
            lambda a: f"{a[0]}_{a[1]}.json"),
    "robust": (job_robust, lambda: _slow_first([(e, v) for e in EPOCHS for v in _variants(e)]), lambda a: f"{a[0]}_{a[1].replace(':', '-')}.json"),
    "power": (job_power, lambda: [(e, t, i) for i in range(12) for e in INDEPENDENT for t in ("null", "hole") if t == "hole" or i < 8], lambda a: f"{a[0]}_{a[1]}_{a[2]:02d}.json"),
    "coverage": (job_coverage, lambda: list(range(100)), lambda i: f"{i:03d}.json"),
    "reliability": (job_reliability, lambda: [(t, i) for t in RELIABILITY for i in range(20)], lambda a: f"{a[0]}_{a[1]:02d}.json"),
    "calibrate": (job_calibrate, lambda: list(range(300)), lambda i: f"{i:03d}.json"),
    "image": (job_image, lambda: [(n, c) for c in range(3) for n in (*EPOCHS, "sim-ring", "sim-null")], lambda a: f"{a[0]}_{a[1]}.npz"),
}
FOLDER = {"calibrate": "calibration", "share1": "deep", "share2": "deep"}


def _timed(args):
    fn, a, out = args
    t = time.time()
    if not out.exists():        # another process may share the work
        fn(a)
    return a, time.time() - t


def run_stage(name, workers):
    fn, jobs, path = STAGES[name]
    folder = RES / FOLDER.get(name, name)
    jobs = jobs()
    todo = [(fn, j, folder / path(j)) for j in jobs if not (folder / path(j)).exists()]
    print(f"[{name}] {len(jobs) - len(todo)} cached, {len(todo)} to run", flush=True)
    if todo:
        with get_context("spawn").Pool(min(workers, len(todo))) as pool:
            for k, (a, dt) in enumerate(pool.imap_unordered(_timed, todo), 1):
                print(f"[{name}] {k}/{len(todo)} {a} {dt:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(prog="umbra", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="+", choices=["fetch", *STAGES, "summary", "figures", "paper", "all"])
    ap.add_argument("-j", "--workers", type=int, default=2, help="parallel jobs (default 2, which keeps a laptop cool)")
    a = ap.parse_args()
    stages = ["fetch", *STAGES, "summary", "figures", "paper"] if "all" in a.stage else a.stage
    for s in stages:
        if s == "fetch":
            fetch()
        elif s == "summary":
            from .summary import summarise
            summarise()
        elif s == "figures":
            from .figures import draw_all
            draw_all()
        elif s == "paper":
            from .paper import write_paper
            write_paper()
        else:
            run_stage(s, a.workers)


if __name__ == "__main__":
    main()
