"""All figures, drawn only from files in results/ (and the raw data for Fig. 1)."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter

from . import kerr, synth
from .cli import INDEPENDENT, NULLS, REF, RES, RINGS, _best, _vec, deep_best, mk
from .closure import ClosureLikelihood
from .data import EPOCHS, ROOT, load_epoch
from .summary import load

FIG = ROOT / "figures"
# Colour follows the entity everywhere: blue circle = ring, orange square = no ring.
BLUE, ORANGE, INK, INK2, GRID, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RING, NULL = dict(color=BLUE, marker="o"), dict(color=ORANGE, marker="s")
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8, "savefig.dpi": 170, "savefig.bbox": "tight"})


def signed(x):
    return f"{x:+.0f}".replace("-", "−")


def nice(e):
    """'2017-04-05+06' -> '5+6 Apr 2017'"""
    d = "+".join(str(int(x)) for x in e[8:].split("+"))
    return f"{d} Apr {e[:4]}"


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def sky(ax, img, pix, title="", half=60, size=8.5):
    h = img.shape[0] * pix / 2
    ax.imshow(img / img.max(), origin="lower", extent=(h, -h, -h, h), cmap="afmhot", interpolation="bicubic", vmin=0)
    ax.set(xlim=(half, -half), ylim=(-half, half), xticks=[], yticks=[])
    ax.set_title(title, fontsize=size)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def scalebar(ax, half=60):
    ax.plot([half - 8, half - 48], [-half + 9] * 2, color="white", lw=2)
    ax.text(half - 28, -half + 12, "40 µas", color="white", ha="center", fontsize=7.5)


def fig1_data(S):
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.6), gridspec_kw=dict(wspace=.52))
    t = np.linspace(0, 2 * np.pi, 200)
    for a, e in zip(ax, (REF, "2018-04-21")):
        d = load_epoch(e)
        g = (d.s1 == "GL") | (d.s2 == "GL")
        for m, c in ((~g, BLUE), (g, ORANGE)):
            a.plot(np.r_[d.u[m], -d.u[m]] / 1e9, np.r_[d.v[m], -d.v[m]] / 1e9, ".", ms=2.5, color=c)
        a.plot(5.157 * np.cos(t), 5.157 * np.sin(t), color=INK2, lw=.8, ls="--")
        a.set(aspect="equal", xlabel="u (Gλ)", xlim=(9.5, -9.5), ylim=(-9.5, 9.5), title=nice(e), xticks=(-8, 0, 8), yticks=(-8, 0, 8))
    ax[0].set_ylabel("v (Gλ)")
    ax[1].legend(handles=[Line2D([], [], marker="o", ls="", color=ORANGE, ms=4, label="Greenland Telescope"),
                          Line2D([], [], color=INK2, lw=.8, ls="--", label="40 µas fringes")],
                 loc="upper center", bbox_to_anchor=(.5, -.24), ncol=1, handletextpad=.4)
    d = load_epoch(REF)
    L = ClosureLikelihood(d)
    t = S["ladder"][REF]["best_ring"]
    b = deep_best(REF, t)
    V = mk(t).vis(_vec(t, b), d.u, d.v)
    sd = np.degrees(np.sqrt(abs(L.T) @ ((d.sig / abs(d.vis)) ** 2 + b["f"] ** 2)))
    mod = np.degrees(L.T @ np.angle(V))
    obs = np.degrees(L.cp)
    mod = obs + (mod - obs + 180) % 360 - 180
    ax[2].errorbar(obs, mod, xerr=sd, fmt="o", ms=2.5, color=BLUE, elinewidth=.5)
    ax[2].plot([-180, 180], [-180, 180], color=AXIS, lw=1, zorder=0)
    ax[2].set(aspect="equal", xlim=(-190, 190), ylim=(-190, 190), xticks=(-180, 0, 180), yticks=(-180, 0, 180),
              xlabel="observed closure phase (°)", ylabel="ring model (°)", title=f"Fit, {nice(REF)}")
    save(fig, "fig1_data")


def fig2_ladder(S):
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.9), sharex=True, gridspec_kw=dict(wspace=.36, hspace=.42))
    for ax, e in zip(axes.flat, (*INDEPENDENT, *(e for e in EPOCHS if e not in INDEPENDENT))):
        v = S["ladder"][e]
        B = v["models"]
        lo = min(b["bic"] for b in B.values())
        for tags, st in ((NULLS, NULL), (RINGS, RING)):
            k = sorted({B[t]["k"] for t in tags})
            y = [min(B[t]["bic"] for t in tags if B[t]["k"] == q) - lo for q in k]
            ax.plot(k, np.array(y) + 10, lw=1.6, ms=4, mec="white", mew=.5, **st)
        ax.set(yscale="log", ylim=(8, 9000), xticks=(5, 15, 25), title=nice(e))
        ax.set_yticks([10, 110, 1010], ["0", "100", "1000"])
        ax.minorticks_off()
        ax.text(.97, .96, f"ring ahead by {v['dbic']:.0f}", transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK2)
    for a in axes[1]:
        a.set_xlabel("free parameters")
    for a in axes[:, 0]:
        a.set_ylabel("ΔBIC (lower is better)")
    fig.legend(handles=[Line2D([], [], lw=1.8, ms=5, label="with a ring", **RING), Line2D([], [], lw=1.8, ms=5, label="without (Gaussians, disks)", **NULL)],
               loc="upper left", bbox_to_anchor=(.115, 1.0), ncol=2)
    save(fig, "fig2_ladder")


def fig3_shapes(S):
    fig, ax = plt.subplots(2, 4, figsize=(6.6, 3.5), gridspec_kw=dict(wspace=.05, hspace=.06))
    for j, e in enumerate(INDEPENDENT):
        for i, key in enumerate(("best_ring", "best_null")):
            t = S["ladder"][e][key]
            sky(ax[i, j], synth.render(mk(t), _vec(t, deep_best(e, t)), blur=12), 1., nice(e) if i == 0 else "", size=9)
    for a, s in zip(ax[:, 0], ("with a ring", "without a ring")):
        a.set_ylabel(s, color=INK2, fontsize=9)
    scalebar(ax[0, 0])
    save(fig, "fig3_shapes")


NAMES = dict(AA="ALMA", AP="APEX", AZ="SMT", GL="Greenland", JC="JCMT", LM="LMT", PV="IRAM 30 m", SM="SMA")


def fig4_tiebreakers(S):
    """Which information separates the ring from its best impostor?"""
    fig, ax = plt.subplots(1, 2, figsize=(7.8, 2.7), gridspec_kw=dict(wspace=.56))
    E = list(INDEPENDENT)
    for i, e in enumerate(E):
        x = S["ladder"][e]["dbic"], S["calibrated"][e]["dbic"]
        g = [*S["gain_prior"][e].values(), x[1]]
        ax[0].plot([min(g), max(g)], [i, i], color=INK, lw=6, alpha=.18, solid_capstyle="round", zorder=1)
        ax[0].plot(x, [i, i], color=AXIS, lw=1.5, zorder=1)
        ax[0].plot(x[0], i, "o", color=BLUE, ms=7, mec="white")
        ax[0].plot(x[1], i, "D", color=INK, ms=6, mec="white")
        ax[0].text(max(*x, *g) + 8, i, f"{signed(x[0])}  →  {signed(x[1])}", va="center", fontsize=8, color=INK2)
    ax[0].set(yticks=range(4), yticklabels=[nice(e) for e in E], ylim=(3.6, -.6), xlabel="ΔBIC in favour of a ring")
    ax[0].legend(handles=[Line2D([], [], ls="", marker="o", ms=6, color=BLUE, label="closures only"),
                          Line2D([], [], ls="", marker="D", ms=5, color=INK, label="with amplitude calibration")],
                 loc="lower left", bbox_to_anchor=(-.05, 1), ncol=2, columnspacing=1, handletextpad=.2)
    full = S["ladder"]["2018-04-21"]["dbic"]
    L = sorted(S["leave_out"].items(), key=lambda q: q[1]["dbic"])
    for i, (k, v) in enumerate(L):
        ax[1].plot([full, v["dbic"]], [i, i], color=AXIS, lw=1.5, zorder=1)
        ax[1].plot(v["dbic"], i, "o", color=BLUE, ms=7, mec="white")
    ax[1].axvline(full, color=INK, lw=1.1, ls="--")
    ax[1].set(yticks=range(len(L)), yticklabels=["without " + NAMES[k] for k, _ in L], ylim=(len(L) - .4, -.6),
              xlabel="ΔBIC in favour of a ring", title="21 Apr 2018, one telescope removed")
    for a in ax:
        a.axvline(0, color=AXIS, lw=1.2, zorder=0)
        a.grid(axis="y", visible=False)
    lo, hi = ax[0].get_xlim()
    ax[0].set_xlim(min(lo, -5), hi + .45 * (hi - lo))
    save(fig, "fig4_tiebreakers")


def _posterior_mean(name):
    C = [np.load(p) for p in sorted((RES / "image").glob(f"{name}_*.npz"))]
    return np.concatenate([c["images"] for c in C]).mean(0), float(C[0]["pix"])


def fig6_images(S):
    fig, ax = plt.subplots(2, 5, figsize=(7.4, 3.2), gridspec_kw=dict(wspace=.05, hspace=.2))
    for a, e in zip(list(ax[0, :3]) + list(ax[1, :3]), EPOCHS):
        img, pix = _posterior_mean(e)
        sky(a, img, pix, nice(e))
        q = np.radians(S["epochs"][e]["pa"])
        a.annotate("", xy=(38 * np.sin(q), 38 * np.cos(q)), xytext=(52 * np.sin(q), 52 * np.cos(q)), arrowprops=dict(arrowstyle="-|>", color="white", lw=1.2))
    scalebar(ax[0, 0])
    for i, (n, tags) in enumerate((("sim-ring", RINGS), ("sim-null", NULLS))):
        t = _best({t: deep_best(REF, t) for t in tags}, tags)
        sky(ax[i, 3], synth.render(mk(t), _vec(t, deep_best(REF, t)), blur=12), 1., ("Test: true ring", "Test: true non-ring")[i])
        img, pix = _posterior_mean(n)
        sky(ax[i, 4], img, pix, "recovered")
    save(fig, "fig6_images")


# Published position angles of the bright side, ranges over methods (EHT 2025b, Table 3).
EHT_PA = {"2017-04-05": (150, 200), "2017-04-11": (150, 183), "2018-04-21": (209, 222)}


def fig7_epochs(S):
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw=dict(wspace=.24))
    E = {e: S["epochs"][e] for e in EPOCHS}
    ax[0].axhspan(43.3, 44.5, color="#d4d4d4", lw=0, zorder=0)
    for i, (e, v) in enumerate(E.items()):
        for a, x, sd, m in ((ax[0], v["d_ring"], v["d_ring_std"], v["d_ring_models"]), (ax[1], v["pa"], v["pa_std"], v["pa_models"])):
            q = np.array(list(m.values()))
            if a is ax[1]:
                q = x + (q - x + 180) % 360 - 180
            a.plot([i, i], [min(q.min(), x), max(q.max(), x)], color=BLUE, lw=6, alpha=.22, solid_capstyle="round")
            a.errorbar(i, x, sd, fmt="o", color=BLUE, ms=5.5)
        ax[0].errorbar(i + .22, v["d_image"], v["d_image_std"], fmt="o", color=BLUE, mfc="white", ms=4, elinewidth=1)
        if e in EHT_PA:
            ax[1].bar(i, EHT_PA[e][1] - EHT_PA[e][0], bottom=EHT_PA[e][0], width=.62, color="#d4d4d4", zorder=0)
    ax[0].set(title="Ring diameter (µas)")
    ax[1].set(title="Direction of the bright side (° East of North)")
    lo, hi = ax[0].get_ylim()
    ax[0].set_ylim(min(lo, 38), max(hi, 48))
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=5.5, color=BLUE, label="ring before blurring"),
                          Line2D([], [], ls="", marker="o", ms=4, color=BLUE, mfc="white", label="peak in the image"),
                          Line2D([], [], lw=6, color="#d4d4d4", label="published by the EHT")], loc="lower left", bbox_to_anchor=(.115, .96), ncol=3, columnspacing=1.5, handletextpad=.5)
    for a in ax:
        a.axvline(3.5, color=AXIS, lw=1)
        a.set(xticks=range(6), xlim=(-.5, 5.5))
        a.grid(axis="x", visible=False)
        a.set_xticklabels([f"{int(e[-2:])} Apr\n{e[:4]}" for e in E], fontsize=8)
    save(fig, "fig7_epochs")


def fig5_validation(S):
    """Known truth: how often is each analysis right, and where do the real data fall?"""
    fig = plt.figure(figsize=(8.2, 2.7))
    g = fig.add_gridspec(1, 5, width_ratios=[1.3, .04, 1.3, .2, 1], wspace=.14)
    ax = [fig.add_subplot(g[i]) for i in (0, 2, 4)]
    rng = np.random.default_rng(0)
    f = lambda x: np.sign(x) * np.log10(1 + np.abs(x) / 10)
    tk = np.array([-1000, -100, -10, 0, 10, 100, 1000])
    for a, k, title in zip(ax, ("closures", "calibrated"), ("Closures alone", "With amplitude calibration")):
        for i, v in enumerate(S["power"].values()):
            for key, st, dy in (("null", NULL, .2), ("hole", RING, -.2)):
                x = np.array(v[k][key])
                a.plot(f(x), i + dy + rng.uniform(-.06, .06, len(x)), ls="", ms=4.5, mec="white", mew=.5, alpha=.85, **st)
            a.plot(f(v[k]["data"]), i, marker="|", ms=17, mew=2.2, color=INK)
        a.set(xticks=f(tk), yticks=range(4), yticklabels=[], ylim=(3.6, -.6), xlabel="ΔBIC in favour of a ring", title=title)
        a.set_xticklabels([str(t).replace("-", "−") if abs(t) != 10 else "" for t in tk], fontsize=8)
        a.axvline(0, color=INK2, lw=1, zorder=0)
    ax[0].set_yticklabels([nice(e) for e in S["power"]])
    lim = [min(a.get_xlim()[0] for a in ax[:2]), max(a.get_xlim()[1] for a in ax[:2])]
    for a in ax[:2]:
        a.set_xlim(lim)
    fig.legend(handles=[Line2D([], [], ls="", ms=5, label="simulated black hole", **RING), Line2D([], [], ls="", ms=5, label="simulated impostor", **NULL),
                        Line2D([], [], ls="", marker="|", ms=11, mew=2, color=INK, label="M87* data")],
               loc="lower left", bbox_to_anchor=(.115, .96), ncol=3, columnspacing=1.2, handletextpad=.3)
    r = np.array(S["coverage"]["rank"])
    ax[2].plot([0, 1], [0, 1], color=AXIS, lw=1)
    ax[2].plot(r, (np.arange(len(r)) + .5) / len(r), color=BLUE, lw=2)
    ax[2].set(aspect="equal", anchor="E", xlabel="rank of true diameter", ylabel="fraction of simulations", title="Error bars")
    save(fig, "fig5_validation")


def fig8_kerr(S):
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.05), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.5], wspace=.1))
    th = 3.6
    for a, sp in zip(ax, (0.0, 0.9)):
        im = kerr.trace(kerr.Flow(a=sp), half=16, n=200, steps=900)
        pix = 32 / 200 * th
        sky(a, im ** .6, pix, f"Ray-traced, spin {sp:g}", half=50)
        al, be = kerr.critical_curve(sp, np.radians(17))
        a.plot(-al * th, be * th, color="#84b9f3", lw=1, ls="--")
    sky(ax[2], gaussian_filter(im, 15 / 2.355 / pix), pix, "at EHT resolution", half=50)
    x = [c["alpha"] for c in load("calibration") if c["w_over_d"] < .5]
    ax[3].hist(x, bins=np.arange(np.floor(min(x)), max(x) + .5, .5), color=BLUE, ec="white", lw=.7)
    top = ax[3].get_ylim()[1] * 1.25
    j = S["jwst_inversion"]["alpha_needed"]
    ax[3].axvspan(j[1], j[3], color=ORANGE, alpha=.2, lw=0, zorder=0)
    ax[3].axvline(2 * np.sqrt(27), color=INK, lw=1.1, ls="--")
    ax[3].text(2 * np.sqrt(27) - .15, top * .98, "photon\nring", fontsize=7, va="top", ha="right")
    ax[3].text(j[3] + .15, top * .98, "needed for\nJWST mass", fontsize=7, va="top")
    ax[3].set(yticks=[], ylim=(0, top), xlabel="α = ring diameter / (GM/Dc²)", title="Simulated flows")
    ax[3].spines["left"].set_visible(False)
    save(fig, "fig8_kerr")


def fig9_mass(S):
    fig, ax = plt.subplots(figsize=(4.3, 3.3))
    rows = []
    for k, name in (("ring", "This work"), ("image", "This work (peak in the image)")):
        q = S["theta_g"][k]
        rows.append((name, q[2], q[2] - q[1], q[3] - q[2], BLUE))
    q = S["theta_g"]["ring"]
    rows += [(k, v["theta_g"], v["lo"], v["hi"], INK2) for k, v in (*S["eht"].items(), *S["literature"].items())]
    ax.axvspan(q[1], q[3], color=BLUE, alpha=.12, lw=0)
    for i, (_, x, lo, hi, c) in enumerate(rows):
        ax.errorbar(x, i, xerr=[[lo], [hi]], fmt="o", color=c, ms=6.5, lw=2)
    ax.axhline(3.5, color=AXIS, lw=1)
    ax.set(yticks=range(len(rows)), ylim=(len(rows) - .5, -.5), xlabel="GM/Dc² (µas), 68% intervals")
    ax.set_yticklabels([r[0].replace(" (", "\n(") for r in rows], fontsize=8)
    ax.grid(axis="y", visible=False)
    top = ax.secondary_xaxis("top", functions=(lambda t: t * 1.7018, lambda m: m / 1.7018))
    top.set_xlabel("black-hole mass at 16.8 Mpc (10⁹ M☉)")
    save(fig, "fig9_mass")


def draw_all():
    S = json.loads((RES / "summary.json").read_text())
    for f in (fig1_data, fig2_ladder, fig3_shapes, fig4_tiebreakers, fig5_validation, fig6_images, fig7_epochs, fig8_kerr, fig9_mass):
        f(S)
        print("drew", f.__name__)
