"""Combine all stages into one file of numbers, results/summary.json."""
from __future__ import annotations

import json

import numpy as np

from .cli import INDEPENDENT, NIGHT_2018, NULLS, REF, RES, RINGS, STATIONS_2018, _best, _vec, deep_best, look, mk
from .closure import GAIN_SIGMA, ClosureLikelihood, gain_sigma, implied_gains
from .data import EPOCHS, JOINT, load_epoch
from .imaging import ring_features
from .models import UAS
from .synth import render
from .systematics import measure

KM_MSUN = 1.476625           # G Msun / c^2 in km
KM_MPC = 3.0856776e19
DIST = (16.8, 0.8)           # Mpc, EHT Paper VI

# Independent masses: value, +err, -err [1e9 Msun] at the distance [Mpc] each paper
# assumed.  They are compared through GM/Dc^2, which does not depend on distance.
LITERATURE = {
    "Gas disk (Walsh+ 2013)": (3.5, 0.9, 0.7, 17.9),
    "Stars, axisymmetric (Gebhardt+ 2011)": (6.6, 0.4, 0.4, 17.9),
    "Stars, JWST + Keck (Liepold+ 2026)": (5.38, 0.13, 0.13, 16.8),
}
# Published EHT values of GM/Dc^2 [uas]: these use the same or overlapping data.
EHT_THETA = {"EHT 2019 (Paper VI)": (3.8, 0.4, 0.4), "EHT 2025 (2017+2018)": (3.62, 0.41, 0.34)}

PAIRS = [("2017-04-05", "2017-04-06"), ("2017-04-06", "2017-04-05"), ("2017-04-10", "2017-04-11"),
         ("2017-04-11", "2017-04-10"), ("2018-04-21", "2018-04-25"), ("2018-04-25", "2018-04-21")]
ALL = (*EPOCHS, *JOINT)


def theta_g(m9, D):
    """Angular gravitational radius GM/Dc^2 in uas for a mass in 1e9 Msun."""
    return m9 * 1e9 * KM_MSUN / (D * KM_MPC) / UAS


def load(stage):
    return [json.loads(p.read_text()) for p in sorted((RES / stage).glob("*.json"))]


def circ(a):
    """Circular mean and standard deviation [deg] of angles in radians."""
    z = np.mean(np.exp(1j * np.asarray(a)))
    return float(np.degrees(np.angle(z)) % 360), float(np.degrees(np.sqrt(-2 * np.log(max(abs(z), 1e-9)))))


pct = lambda x: [float(v) for v in np.percentile(x, [2.5, 16, 50, 84, 97.5])]


def margin(bic, kmax=99):
    """(best ring-free BIC) - (best ring BIC), and the two winning models."""
    r, q = (min((t for t in S if t in bic and mk(t).ndim <= kmax), key=bic.get) for S in (RINGS, NULLS))
    return dict(dbic=bic[q] - bic[r], ring=r, null=q)


def ladder(out):
    """Best fit of every source model to every data set: does a ring win at any complexity?"""
    out["ladder"], same, gain = {}, [], []
    low = {}
    for r in load("deep_floor_0.1pct"):
        low.setdefault(r["epoch"], {}).setdefault(r["tag"], []).append(r["bic"])
    for e in ALL:
        B = {t: deep_best(e, t) for t in RINGS + NULLS}
        bic = {t: b["bic"] for t, b in B.items()}
        m = margin(bic)
        L = ClosureLikelihood(load_epoch(e))
        chi2 = {}
        for fam in ("ring", "null"):
            b = B[m[fam]]
            x = L.residuals(mk(m[fam]).vis(_vec(m[fam], b), L.d.u, L.d.v), L.f_index(b["f"]))
            chi2[fam] = float(x @ x / (L.n - b["ndim"]))
        out["ladder"][e] = dict(
            n=L.n, models={t: dict(k=b["ndim"], lnl=b["lnl"], bic=b["bic"], f=b["f"]) for t, b in B.items()},
            best_ring=m["ring"], best_null=m["null"], dbic=m["dbic"], chi2=chi2,
            w_over_d=B[m["ring"]]["params"]["w"] / B[m["ring"]]["params"]["d"],
            # The same comparison if models may have at most 13, 17, 21 or 25 parameters ...
            dbic_kmax={k: margin(bic, k)["dbic"] for k in (13, 17, 21, 25)},
            # ... and, for 21, with the noise floor lowered from 1% to 0.1% (an earlier version's fits, if present):
            dbic_low_floor=margin({t: min(x) for t, x in low[e].items()}, 21)["dbic"] if e in low else None)
        for t in RINGS + NULLS:
            R = [(p.stem.rsplit("_", 1)[1], json.loads(p.read_text())["lnl"]) for p in (RES / "deep").glob(f"{e}_{t}_*.json")]
            x = sorted((v for s, v in R if "share" not in s), reverse=True)
            if len(x) > 1:
                same.append(x[0] - x[1] < 0.5)
            if mk(t).ng:
                gain.append(B[t]["lnl"] - x[0])
    # Do independent searches agree?  How much does sharing solutions between nights add?
    out["search"] = dict(n=len(same), repeated=int(sum(same)), n_shared=len(gain), improved=int(sum(g > 1 for g in gain)),
                         improvement_max=float(max(gain)))
    # One step beyond the ladder on the richest night.
    b = {r["tag"]: r["bic"] for r in sorted(load("beyond"), key=lambda r: -r["bic"])}
    out["beyond"] = dict(bic=b, ladder={k: out["ladder"][NIGHT_2018]["models"][out["ladder"][NIGHT_2018][f"best_{k}"]]["bic"] for k in ("ring", "null")})
    lo = {k: min([v for t, v in b.items() if t.startswith("ring") == (k == "ring")] + [out["beyond"]["ladder"][k]]) for k in ("ring", "null")}
    out["beyond"]["dbic"] = lo["null"] - lo["ring"]
    out["total_dbic"] = float(sum(out["ladder"][e]["dbic"] for e in INDEPENDENT))


def _nx(a, b):
    """Peak normalised cross-correlation of two images, over all shifts."""
    a, b = ((x - x.mean()) / x.std() for x in (a, b))
    return float(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real.max() / a.size)


def shapes(out):
    """What do the winning models look like, and are they the same source on every night?"""
    out["shapes"] = {}
    for fam in ("ring", "null"):
        img = {}
        for e in INDEPENDENT:
            t = out["ladder"][e][f"best_{fam}"]
            img[e] = render(mk(t), _vec(t, deep_best(e, t)), n=80, pix=2.0, blur=15)
            q = ring_features(img[e], 2.0)
            out["shapes"].setdefault(e, {})[fam] = dict(model=t, d=q["d"], pa=float(np.degrees(q["pa"])), depth=q["depth"], scatter=q["scatter"])
        a, b, c, _ = (img[e] for e in INDEPENDENT)
        out["shapes"][f"similarity_{fam}"] = dict(within_2017=_nx(a, b), to_2018=max(_nx(a, c), _nx(b, c)))


def variants(out):
    """Ring / no-ring margin with calibrated amplitudes, and without each telescope."""
    B = {}
    for r in load("variants"):
        B.setdefault((r["epoch"], r["variant"]), {})[r["tag"]] = r["bic"]
    out["calibrated"] = {e: margin(B[e, "calibrated"]) for e in ALL}
    out["total_dbic_calibrated"] = float(sum(out["calibrated"][e]["dbic"] for e in INDEPENDENT))
    out["leave_out"] = {s: margin(B[NIGHT_2018, f"no-{s}"]) for s in STATIONS_2018}
    # Calibrated comparison if station gains are known half or twice as well as assumed.
    G = {}
    for r in load("gainprior"):
        G.setdefault(r["epoch"], {}).setdefault(r["scale"], {})[r["tag"]] = r["bic"]
    out["gain_prior"] = {e: {f"{s:g}": margin(b)["dbic"] for s, b in sorted(G[e].items())} for e in INDEPENDENT}


def gains(out):
    """Station gains implied by the closure-only best fits, which never saw the calibration."""
    out["gains"] = {}
    for e in INDEPENDENT:
        d = load_epoch(e)
        out["gains"][e] = {}
        for fam in ("ring", "null"):
            t = out["ladder"][e][f"best_{fam}"]
            g = implied_gains(d, mk(t).vis(_vec(t, deep_best(e, t)), d.u, d.v))
            good = np.concatenate([v for v, s in zip(g.values(), gain_sigma(list(g))) if s == GAIN_SIGMA])
            out["gains"][e][fam] = dict(rms_good=float(np.sqrt(np.mean(good ** 2))), median={s: float(np.median(v)) for s, v in g.items()},
                                        scatter={s: float(np.std(v)) for s, v in g.items()})


def band_gains(out):
    """How much do station gains differ between frequency bands?  Rms over stations of ln(gain)."""
    out["band_gains"] = {}
    for e in EPOCHS:
        src = next((k for k, v in JOINT.items() if e in v), e)
        t = out["ladder"][src]["best_ring"]
        G = []
        for b in range(len(EPOCHS[e][1])):
            d = load_epoch(e, band=b)
            g = implied_gains(d, mk(t).vis(_vec(t, deep_best(src, t)), d.u, d.v))
            G.append({s: np.median(v) for s, v in g.items()})
        M = np.array([[g[s] for s in sorted(set.intersection(*map(set, G)))] for g in G])
        out["band_gains"][e] = float(np.sqrt(np.mean(M.var(0, ddof=1))))


def prediction(out):
    """Fit one night, predict another.  Only the noise level is re-estimated."""
    L = {e: ClosureLikelihood(load_epoch(e)) for e in EPOCHS}
    out["prediction"] = []
    for a, b in PAIRS:
        row = dict(train=a, test=b, n=L[b].n)
        for fam, S in (("ring", RINGS), ("null", NULLS)):
            t = min(S, key=lambda t: deep_best(a, t)["bic"])        # chosen on the training night only
            ll = L[b].loglike_all(mk(t).vis(_vec(t, deep_best(a, t)), L[b].d.u, L[b].d.v))
            row[fam] = dict(model=t, lnl=float(ll.max()), f=float(L[b].f_grid[int(np.argmax(ll))]))
        row["dlnl"] = row["ring"]["lnl"] - row["null"]["lnl"]
        out["prediction"].append(row)


def bayes_factor(logz, width=1.0):
    """ln B of rings against ring-free models, averaged over each family.

    `width` asks what ln B would be if the prior ranges of all additional Gaussians were
    `width` times as wide.  Each Gaussian has four uniform parameters, so the evidence of
    a model with g of them scales as width^(-4g), if the ranges still contain the posterior.
    Models outside the BIC window were not run: their share of the average is negligible.
    """
    fam = lambda S: np.logaddexp.reduce([logz[t] - 4 * mk(t).ng * np.log(width) for t in S if t in logz]) - np.log(len(S))
    return float(fam(RINGS) - fam(NULLS))


def evidences(out):
    """Bayes factors of all data sets, and how well the evidence runs repeat."""
    Z, runs = {}, []
    for r in load("fit"):
        Z.setdefault(r["epoch"], {})[r["tag"]] = r["logz"]
        runs.append(abs(np.subtract(*r["logz_runs"])))
    out["evidence"] = {}
    for e in ALL:
        out["evidence"][e] = dict(logz=Z[e], ln_b=bayes_factor(Z[e]), ln_b_width={f"{w:g}": bayes_factor(Z[e], w) for w in (0.5, 2)})
    out["total_ln_b"] = float(sum(out["evidence"][e]["ln_b"] for e in INDEPENDENT))
    # Repeatability of ln Z between two independent runs, over all models and nights:
    out["evidence_repeat"] = dict(n=len(runs), median=float(np.median(runs)), p90=float(np.percentile(runs, 90)), max=float(max(runs)))
    # Bayesian prediction, p(b | a) = Z(a, b) / Z(a).  It averages over everything night a
    # leaves undetermined, instead of trusting a single best fit.
    for r in out["prediction"]:
        j = next((k for k, v in JOINT.items() if {r["train"], r["test"]} == set(v)), None)
        if j:
            r["dlnl_bayes"] = out["evidence"][j]["ln_b"] - out["evidence"][r["train"]]["ln_b"]


def posteriors(out, rng, n=20000):
    """Evidence-weighted average over the ring models: diameter and bright side.

    Two definitions of the diameter are carried through to the mass, each with its own
    calibration.  "ring" is the parameter d, the diameter of the ring before blurring.  It
    is the definition behind published EHT diameters and is quoted as the result.  "image"
    is the diameter of peak brightness in the image of the whole model, as a check.
    """
    out["epochs"], draws = {}, {}
    for e in ALL:
        T = [t for t in RINGS if t in out["evidence"][e]["logz"]]
        lz = np.array([out["evidence"][e]["logz"][t] for t in T])
        w = np.exp(lz - lz.max())
        w /= w.sum()
        Z = {t: np.load(RES / "fit" / f"{e}_{t}.npz") for t in T}
        d, di, pa = [], [], []
        for t, k in zip(T, rng.multinomial(n, w)):
            d.append(rng.choice(Z[t]["samples"][:, 0], k))
            i = rng.integers(0, len(Z[t]["image_d"]), k)
            di.append(Z[t]["image_d"][i])
            pa.append(Z[t]["image_pa"][i])
        d, di, pa = map(np.concatenate, (d, di, pa))
        out["epochs"][e] = dict(
            d_ring=float(d.mean()), d_ring_std=float(d.std()), d_ring_models={t: float(Z[t]["samples"][:, 0].mean()) for t in T},
            d_image=float(di.mean()), d_image_std=float(di.std()), d_image_models={t: float(Z[t]["image_d"].mean()) for t in T},
            pa=circ(pa)[0], pa_std=circ(pa)[1], pa_models={t: circ(Z[t]["image_pa"])[0] for t in T},
            weights=dict(zip(T, w.round(4).tolist())))
        draws[e] = dict(ring=d, image=di)
    E = {e: out["epochs"][e] for e in INDEPENDENT}
    yr = {}
    for y in ("2017", "2018"):
        V = [v for k, v in E.items() if k.startswith(y)]
        yr[y] = dict(d=float(np.mean([v["d_ring"] for v in V])), pa=circ(np.radians([v["pa"] for v in V]))[0])
    yr["d_ratio"] = yr["2018"]["d"] / yr["2017"]["d"]
    yr["pa_shift"] = (yr["2018"]["pa"] - yr["2017"]["pa"] + 180) % 360 - 180
    out["years"] = yr
    out["diameter"] = {}
    for k in ("image", "ring"):
        # Model-form error of one data set: scatter of the diameter between ring models.
        m = float(np.sqrt(np.mean([np.var(list(v[f"d_{k}_models"].values()), ddof=1) for v in E.values()])))
        out["diameter"][k] = dict(model_error=m, **persistence({e: draws[e][k] for e in E}, m))


def persistence(draws, model_error):
    """Hierarchical model: nightly diameters scatter by s around a persistent value d0.

    d_night ~ N(d0, s^2), with d0 uniform on 10-90 uas and s log-uniform on 0.1-25 uas.
    Each night enters through its posterior, widened by the model-form error.  ln B
    compares this with "no persistent size", i.e. an independent uniform diameter on
    every night.
    """
    d0, s = np.linspace(20, 70, 1001), np.geomspace(0.1, 25, 60)
    lnp = np.zeros((len(s), len(d0)))
    for x in draws.values():
        h, edges = np.histogram(x, bins=np.linspace(10, 90, 801), density=True)
        c = 0.5 * (edges[1:] + edges[:-1])
        use = h > 0
        var = s[:, None, None] ** 2 + model_error ** 2
        # integral of p(d | data) / prior * N(d | d0, s^2 + model error^2), prior = 1/80
        g = np.exp(-0.5 * (c[use] - d0[None, :, None]) ** 2 / var) / np.sqrt(2 * np.pi * var)
        lnp += np.log(80 * (g @ h[use]) * (edges[1] - edges[0]) + 1e-300)
    lnb = float(np.logaddexp.reduce(lnp, axis=None) - np.log(len(s)) + np.log((d0[1] - d0[0]) / 80))
    p = np.exp(lnp - lnp.max())
    pd, ps = p.sum(0) / p.sum(), p.sum(1) / p.sum()
    q = lambda x, w: [float(np.interp(a, np.cumsum(w), x)) for a in (.025, .16, .5, .84, .975)]
    mean = float(pd @ d0)
    return dict(mean=mean, error=float(np.sqrt(pd @ (d0 - mean) ** 2)), scatter=q(s, ps), ln_b_persistent=lnb)


def robustness(out):
    R = load("robust")
    dev = lambda p, a, b: np.array([r[a] - out["epochs"][r["epoch"]][b] for r in R if r["variant"].startswith(p)])
    out["robust"] = {}
    for k, p in (("drop one station", "station"), ("one band only", "band"), ("S/N cut", "snr")):
        x, y = dev(p, "d", "d_ring"), dev(p, "d_image", "d_image")
        out["robust"][k] = dict(n=len(x), rms=float(np.sqrt(np.mean(x ** 2))), median=float(np.median(np.abs(x))), max=float(np.abs(x).max()),
                                rms_image=float(np.sqrt(np.mean(y ** 2))), median_image=float(np.median(np.abs(y))))
    for k in ("phase", "amplitude"):
        out["robust"][f"{k}s only"] = {r["epoch"]: r["d"] for r in R if r["variant"] == f"only:{k}"}
    out["robust"]["single-band dbic"] = {f"{r['epoch']} band {r['variant'][5:]}": r["dbic"] for r in R if r["variant"].startswith("band")}
    out["robust"]["all"] = [dict(epoch=r["epoch"], variant=r["variant"], n=r["n"], d=r["d"], d_image=r["d_image"], pa=float(np.degrees(r["pa_image"]))) for r in R]


def mass(out, rng, N=200000):
    """Diameter -> GM/Dc^2 -> mass, through the ray-traced calibration factor alpha."""
    C = load("calibration")
    # Keep simulated flows that look like M87*: a ring, i.e. fractional width < 0.5.
    ring = [c for c in C if c["w_over_d"] < 0.5]
    out["alpha"], out["theta_g"], out["mass"] = dict(n_all=len(C), n_ring=len(ring)), {}, {}
    for k, field in (("image", "alpha_image"), ("ring", "alpha")):         # the quoted result ("ring") last
        al = np.array([c[field] for c in ring])
        q = np.percentile(al, [16, 50, 84])
        out["alpha"][k] = dict(median=float(q[1]), lo=float(q[1] - q[0]), hi=float(q[2] - q[1]),
                               median_all=float(np.median([c[field] for c in C])))
        D = out["diameter"][k]
        # The model-form error may be common to all nights, so it is not averaged down.
        dd = rng.normal(D["mean"], np.hypot(D["error"], D["model_error"]), N)
        th = dd / rng.choice(al, N)             # calibration scatter shared by all nights
        out["theta_g"][k] = pct(th)
        out["mass"][k] = pct(th * UAS * rng.normal(*DIST, N) * KM_MPC / KM_MSUN / 1e9)
    out["literature"] = {}
    for k, v in LITERATURE.items():
        t, hi, lo = (theta_g(x, v[3]) for x in v[:3])
        z = rng.standard_normal(N)
        x = t + np.where(z > 0, hi, lo) * z
        p = float(np.mean(x > th))
        out["literature"][k] = dict(theta_g=t, hi=hi, lo=lo, p_two_sided=2 * min(p, 1 - p))
    out["eht"] = {k: dict(zip(("theta_g", "hi", "lo"), v)) for k, v in EHT_THETA.items()}
    # Turned around: if the JWST + Keck mass is right, which flows make the ring this big?
    tj = out["literature"]["Stars, JWST + Keck (Liepold+ 2026)"]
    a_need = dd / rng.normal(tj["theta_g"], tj["hi"], N)
    w = np.exp(-0.5 * ((al - a_need.mean()) / a_need.std()) ** 2)
    w /= w.sum()
    inv = dict(alpha_needed=pct(a_need), ess=float(1 / (w ** 2).sum()), quantile=float(np.mean(al < a_need.mean())))
    for k in ("a", "p", "h", "fk"):
        x = np.array([c[k] for c in ring])
        m = float(w @ x)
        inv[k] = dict(prior_mean=float(x.mean()), prior_std=float(x.std()), mean=m, std=float(np.sqrt(w @ (x - m) ** 2)),
                      corr_with_alpha=float(np.corrcoef(x, al)[0, 1]))
    inv["p_retrograde"] = float(w @ np.array([c["a"] < 0 for c in ring]))
    inv["prior_retrograde"] = float(np.mean([c["a"] < 0 for c in ring]))
    out["jwst_inversion"] = inv


def validation(out):
    P = load("power")
    out["power"] = {}
    for e in INDEPENDENT:
        # Simulated black holes must look like M87*: the same cut as for the mass calibration.
        g = lambda t, key: [r[key] for r in P if r["epoch"] == e and r["truth"] == t and (t == "null" or r["w_over_d"] < 0.5)]
        out["power"][e] = {}
        for k, key, obs in (("closures", "dbic", out["ladder"][e]["dbic"]), ("calibrated", "dbic_calibrated", out["calibrated"][e]["dbic"])):
            hole, null = g("hole", key), g("null", key)
            out["power"][e][k] = dict(data=obs, hole=hole, null=null,
                                      false_ring=int(sum(x > 0 for x in null)), false_ring_as_strong=int(sum(x >= obs for x in null)),
                                      ring_found=int(sum(x > 0 for x in hole)), hole_as_weak=int(sum(x <= obs for x in hole)))
    C = load("coverage")
    r = np.array([c["rank"] for c in C])
    z = np.array([(c["mean"] - c["d_true"]) / c["std"] for c in C])
    out["coverage"] = dict(n=len(r), in68=float(np.mean(abs(r - .5) < .34)), in95=float(np.mean(abs(r - .5) < .475)),
                           error_scale=float(np.percentile(np.abs(z), 68.3)),     # by how much the errors would have to grow
                           rank=sorted(r.tolist()))
    R = load("reliability")
    out["reliability"] = {t: dict(n=sum(q["tag"] == t for q in R), missed=sum(q["tag"] == t and q["lnl_found"] < q["lnl_true"] - 1 for q in R))
                          for t in sorted({q["tag"] for q in R})}
    out["images"] = {}
    for n in (*EPOCHS, "sim-ring", "sim-null"):
        C = [np.load(p) for p in sorted((RES / "image").glob(f"{n}_*.npz"))]
        D = np.array([c["d"] for c in C])
        W, B = D.var(1, ddof=1).mean(), D.mean(1).var(ddof=1)
        dep = np.concatenate([c["depth"] for c in C])
        sc = np.concatenate([c["scatter"] for c in C])
        out["images"][n] = dict(d=pct(D), pa=circ(np.concatenate([c["pa"] for c in C]))[0], depth=pct(dep), scatter=pct(sc),
                                p_ring=float(np.mean((dep > .5) & (sc < .25))), chains=len(C), rhat_d=float(np.sqrt(1 + B / W)),
                                chain_d=D.mean(1).tolist())
    for n, S in (("sim-ring", RINGS), ("sim-null", NULLS)):
        t = _best({t: deep_best(REF, t) for t in S}, S)
        q = look(t, _vec(t, deep_best(REF, t)))
        out["images"][n]["truth"] = dict(model=t, d=q["d"], pa=float(np.degrees(q["pa"])), depth=q["depth"], scatter=q["scatter"])


def summarise():
    rng = np.random.default_rng(0)
    out = {"systematics": measure()}
    ladder(out)
    shapes(out)
    variants(out)
    gains(out)
    band_gains(out)
    prediction(out)
    evidences(out)
    posteriors(out, rng)
    robustness(out)
    mass(out, rng)
    validation(out)
    (RES / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", RES / "summary.json")
