"""Write the numbers and tables of the paper from results/summary.json.

Results quoted in paper/main.tex are LaTeX macros defined here, so that the text cannot
drift away from the results.
"""
from __future__ import annotations

import json

import numpy as np

from .cli import INDEPENDENT, NULLS, RES, RINGS, mk
from .data import EPOCHS, ROOT

# LaTeX macro names cannot contain digits, so data sets are spelled out.
WORD = {"2017-04-05": "Five", "2017-04-06": "Six", "2017-04-10": "Ten", "2017-04-11": "Eleven", "2018-04-21": "TwentyOne",
        "2018-04-25": "TwentyFive", "2017-04-05+06": "FiveSix", "2017-04-10+11": "TenEleven"}
STATION = dict(AA="Alma", AP="Apex", AZ="Smt", GL="Greenland", JC="Jcmt", LM="Lmt", PV="Pico", SM="Sma")


def night(e):
    """'2017-04-05+06' -> '5+6 April 2017'"""
    return "+".join(str(int(x)) for x in e[8:].split("+")) + f" April {e[:4]}"


def model(t):
    """'gauss+5' -> readable name"""
    core, g = t.split("+")
    name = {"gauss": "Gaussian", "disk": "disk"}.get(core, f"ring ($m={core[-1]}$)")
    return f"{name} + {g}G"


def num(x, nd=0):
    s = f"{x:.{nd}f}"
    return "0" if float(s) == 0 and nd == 0 else s.replace("-", "$-$")


def pm(q, nd=1):
    """Median and 68% interval from percentiles (2.5, 16, 50, 84, 97.5)."""
    return rf"{q[2]:.{nd}f}^{{+{q[3] - q[2]:.{nd}f}}}_{{-{q[2] - q[1]:.{nd}f}}}"


def numbers(S):
    N = {}
    for k, name in (("phase", "Phase"), ("amplitude", "Amp")):
        f = [100 * v[k]["f"] for v in S["systematics"].values() if k in v]
        N[f"Triv{name}Lo"], N[f"Triv{name}Hi"] = num(min(f), 1), num(max(f), 1)
    # --- models and search
    N["NRingAll"], N["NNullAll"] = len(RINGS), len(NULLS)
    N["NModels"] = len(RINGS) + len(NULLS)
    N["NgMax"], N["KMax"] = max(mk(t).ng for t in RINGS + NULLS), max(mk(t).ndim for t in RINGS + NULLS)
    N["KRingMax"] = max(mk(t).ndim for t in RINGS)
    R = S["reliability"].values()
    N["RelMissed"], N["RelN"], N["RelFam"] = sum(r["missed"] for r in R), sum(r["n"] for r in R), len(R)
    q = S["search"]
    N["SearchSame"], N["SearchN"], N["ShareImproved"], N["ShareN"], N["ShareMax"] = q["repeated"], q["n"], q["improved"], q["n_shared"], num(q["improvement_max"])
    q = S["evidence_repeat"]
    N["ZrepMed"], N["ZrepNinety"] = num(q["median"], 1), num(q["p90"], 1)
    # --- ring against no ring
    for e, v in S["ladder"].items():
        w = WORD[e]
        N["Bic" + w], N["LnB" + w], N["Cal" + w] = num(v["dbic"]), num(S["evidence"][e]["ln_b"]), num(S["calibrated"][e]["dbic"])
        N["Low" + w] = "--" if v["dbic_low_floor"] is None else num(v["dbic_low_floor"])
        N["LnBHalf" + w], N["LnBDouble" + w] = (num(S["evidence"][e]["ln_b_width"][k]) for k in ("0.5", "2"))
        for k, name in ((13, "Kthirteen"), (17, "Kseventeen"), (21, "Ktwentyone")):
            N[name + w] = num(v["dbic_kmax"][str(k)])
    for e, v in S["gain_prior"].items():
        N["CalHalf" + WORD[e]], N["CalDouble" + WORD[e]] = num(v["0.5"]), num(v["2"])
    N["TotalBic"], N["TotalLnB"], N["TotalCal"] = num(S["total_dbic"]), num(S["total_ln_b"]), num(S["total_dbic_calibrated"])
    N["Beyond"], N["BeyondK"] = num(S["beyond"]["dbic"]), max(mk(t).ndim for t in S["beyond"]["bic"])
    chi = [x for e in INDEPENDENT for x in S["ladder"][e]["chi2"].values()]
    N["ChiLo"], N["ChiHi"] = num(min(chi), 2), num(max(chi), 2)
    N["WidthMax"] = num(max(v["w_over_d"] for v in S["ladder"].values()), 2)
    for k, v in S["leave_out"].items():
        N["No" + STATION[k]] = num(v["dbic"])
    # All telescopes except the two whose removal costs most, Greenland and Pico Veleta.
    two, rest = ([v["dbic"] for k, v in S["leave_out"].items() if (k in ("GL", "PV")) == q] for q in (True, False))
    assert max(two) < min(rest), "the text says that these two telescopes matter most"
    N["NoOtherLo"], N["NoOtherHi"] = num(min(rest)), num(max(rest))
    for fam, name in (("ring", "Ring"), ("null", "Null")):
        q = S["shapes"][f"similarity_{fam}"]
        N["Sim" + name + "A"], N["Sim" + name + "B"] = num(q["within_2017"], 2), num(q["to_2018"], 2)
        N["Depth" + name] = num(S["shapes"]["2018-04-21"][fam]["depth"], 2)
        N["Dlook" + name] = num(S["shapes"]["2018-04-21"][fam]["d"])
    for key, name in (("dlnl", "Pred"), ("dlnl_bayes", "PredAvg")):
        x = [r[key] for r in S["prediction"] if key in r]
        N[name + "Lo"], N[name + "Hi"] = num(min(x)), num(max(x))
    # Station gains implied by the closure-only fits, rms over the well-calibrated stations [%]
    for e, v in S["gains"].items():
        N["GainRing" + WORD[e]], N["GainNull" + WORD[e]] = (num(100 * v[k]["rms_good"]) for k in ("ring", "null"))
    # ... and how far the poorly calibrated telescopes were measured too faint [%]
    for e, v in S["gains"].items():
        for x, name in (("LM", "LmtLow"), ("GL", "GltLow")):
            if x in v["ring"]["median"]:
                N[name + WORD[e]] = num(100 * (1 - np.exp(v["ring"]["median"][x])))
    for y, name in (("2017", "A"), ("2018", "B")):
        x = [100 * v for e, v in S["band_gains"].items() if e.startswith(y)]
        N["BandGainLo" + name], N["BandGainHi" + name] = num(min(x), 1), num(max(x), 1)
    # --- simulations
    P = S["power"]
    N["NImpostor"], N["NHole"] = (sum(len(v["closures"][k]) for v in P.values()) for k in ("null", "hole"))
    # "Imp..." and "Hole...": closures alone.  "CalImp..." and "CalHole...": with calibrated amplitudes.
    for k, pre in (("closures", ""), ("calibrated", "Cal")):
        tot = lambda key: sum(v[k][key] for v in P.values())
        N[pre + "ImpAsRing"], N[pre + "ImpAsStrong"], N[pre + "HoleAsRing"] = tot("false_ring"), tot("false_ring_as_strong"), tot("ring_found")
        for e, v in P.items():
            for key, name in (("null", "Imp"), ("hole", "Hole")):
                x = v[k][key]
                N[f"{pre}{name}Med{WORD[e]}"], N[f"{pre}{name}Lo{WORD[e]}"], N[f"{pre}{name}Hi{WORD[e]}"] = num(np.median(x)), num(min(x)), num(max(x))
        x = [m for v in P.values() for m in v[k]["null"]]
        N[pre + "ImpAsNull"], N[pre + "ImpMin"], N[pre + "ImpMax"] = sum(m < 0 for m in x), num(min(x)), num(max(x))
    assert N["ImpAsStrong"] == N["CalImpAsStrong"] == N["CalImpAsRing"] == 0, "the text says that no impostor passes as M87*"
    C = S["coverage"]
    N["CovN"], N["CovA"], N["CovB"], N["CovScale"] = C["n"], num(100 * C["in68"]), num(100 * C["in95"]), num(C["error_scale"], 1)
    # --- images
    I = {e: S["images"][e] for e in EPOCHS}
    N["ImgDlo"], N["ImgDhi"] = num(min(v["d"][2] for v in I.values())), num(max(v["d"][2] for v in I.values()))
    for e, v in I.items():
        N["Pring" + WORD[e]] = num(100 * v["p_ring"])
        N["ImgChainLo" + WORD[e]], N["ImgChainHi" + WORD[e]] = num(min(v["chain_d"])), num(max(v["chain_d"]))
    clear = [100 * v["p_ring"] for e, v in I.items() if e not in ("2017-04-05", "2018-04-25")]
    assert min(clear) > 90, "the text says that four nights show a clear ring"
    N["PringClear"] = num(min(clear))
    N["PringSimRing"], N["PringSimNull"] = num(100 * S["images"]["sim-ring"]["p_ring"]), num(100 * S["images"]["sim-null"]["p_ring"])
    # --- diameter, rotation, mass
    # The quoted diameter is the ring parameter d; "Img" is the size of the ring in the image.
    D = S["diameter"]["ring"]
    N["Dmean"], N["Derr"], N["Dmodel"], N["Dscat"], N["LnBpersist"] = num(D["mean"], 1), num(D["error"], 1), num(D["model_error"], 1), pm(D["scatter"]), num(D["ln_b_persistent"], 1)
    Q = S["diameter"]["image"]
    N["DmeanImg"], N["DtotalImg"], N["LnBpersistImg"] = num(Q["mean"], 1), num(np.hypot(Q["error"], Q["model_error"]), 1), num(Q["ln_b_persistent"], 1)
    N["Dtotal"] = num(np.hypot(D["error"], D["model_error"]), 1)
    N["DtotalWide"] = num(np.hypot(D["error"] * S["coverage"]["error_scale"], D["model_error"]), 1)
    for e, v in S["epochs"].items():
        N["D" + WORD[e]], N["Derr" + WORD[e]] = num(v["d_ring"], 1), num(v["d_ring_std"], 1)
        N["PA" + WORD[e]], N["PAerr" + WORD[e]] = num(v["pa"]), num(v["pa_std"])
        N["PAlo" + WORD[e]], N["PAhi" + WORD[e]] = num(min(v["pa_models"].values())), num(max(v["pa_models"].values()))
    Y = S["years"]
    N["PAA"], N["PAB"], N["PAshift"], N["Dratio"] = num(Y["2017"]["pa"]), num(Y["2018"]["pa"]), num(Y["pa_shift"]), num(Y["d_ratio"], 2)
    A = S["alpha"]
    N["NCal"], N["NCalRing"] = A["n_all"], A["n_ring"]
    for k, name in (("ring", ""), ("image", "Img")):
        a = A[k]
        N["Alpha" + name] = rf"{a['median']:.1f}^{{+{a['hi']:.1f}}}_{{-{a['lo']:.1f}}}"
        N["ThetaG" + name], N["Mass" + name] = pm(S["theta_g"][k], 2), pm(S["mass"][k])
        N["MassPlain" + name] = num(S["mass"][k][2], 1)
    for k, name in (("Gas disk (Walsh+ 2013)", "Gas"), ("Stars, axisymmetric (Gebhardt+ 2011)", "Axi"), ("Stars, JWST + Keck (Liepold+ 2026)", "Jwst")):
        N["Theta" + name], N["P" + name] = num(S["literature"][k]["theta_g"], 2), f"{S['literature'][k]['p_two_sided']:.2g}"
    J = S["jwst_inversion"]
    N["AlphaNeeded"], N["AlphaQuantile"], N["PRetro"], N["PRetroPrior"] = pm(J["alpha_needed"]), num(100 * J["quantile"]), num(100 * J["p_retrograde"]), num(100 * J["prior_retrograde"])
    N["FkNeeded"], N["FkPrior"] = num(J["fk"]["mean"], 2), num(J["fk"]["prior_mean"], 2)
    N["PNeeded"], N["PPrior"] = num(J["p"]["mean"], 1), num(J["p"]["prior_mean"], 1)
    B = S["robust"]
    for k, name in (("drop one station", "Station"), ("one band only", "Band"), ("S/N cut", "Snr")):
        N["Rob" + name], N["RobMed" + name], N["RobImg" + name], N["RobN" + name] = num(B[k]["rms"], 1), num(B[k]["median"], 1), num(B[k]["rms_image"], 1), B[k]["n"]
    # The largest change after removing a telescope.  The text names this case and its few closures.
    change = lambda r: abs(r["d"] - S["epochs"][r["epoch"]]["d_ring"])
    w = max((r for r in B["all"] if r["variant"].startswith("station")), key=change)
    assert (w["epoch"], w["variant"]) == ("2018-04-25", "station:AA"), "the text names this case"
    N["RobWorst"], N["RobWorstN"], N["RobWorstOf"] = num(change(w)), w["n"], S["ladder"][w["epoch"]]["n"]
    b = list(B["single-band dbic"].values())
    N["BandN"], N["BandRing"] = len(b), sum(x > 0 for x in b)
    return N


def table_ladder(S):
    """Table 1: the comparison for every data set."""
    rows = []
    for group in (INDEPENDENT, [e for e in EPOCHS if e not in INDEPENDENT]):
        for e in group:
            v = S["ladder"][e]
            k = lambda t: v["models"][t]["k"]
            rows.append(" & ".join([night(e), str(v["n"]), f"{model(v['best_ring'])} ({k(v['best_ring'])})", f"{model(v['best_null'])} ({k(v['best_null'])})",
                                    f"{v['chi2']['ring']:.2f}", f"{v['chi2']['null']:.2f}", num(v["dbic"]), num(S["evidence"][e]["ln_b"]), num(S["calibrated"][e]["dbic"])]) + r" \\")
        rows.append(r"\hline")
    return "\n".join(rows[:-1])


def table_prediction(S):
    rows = []
    for r in S["prediction"]:
        rows.append(" & ".join([night(r["train"]), night(r["test"]), num(r["dlnl"]), num(r["dlnl_bayes"]) if "dlnl_bayes" in r else r"\nodata"]) + r" \\")
    return "\n".join(rows)


def write_paper():
    S = json.loads((RES / "summary.json").read_text())
    out = ROOT / "paper"
    out.mkdir(exist_ok=True)
    N = numbers(S)
    head = "% Generated by `umbra paper` from results/summary.json. Do not edit.\n"
    (out / "numbers.tex").write_text(head + "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in N.items()))
    (out / "table_ladder.tex").write_text(head + table_ladder(S) + "\n")
    (out / "table_prediction.tex").write_text(head + table_prediction(S) + "\n")
    print("wrote", len(N), "numbers and 2 tables to", out)
