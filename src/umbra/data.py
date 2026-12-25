"""Download, parse and scan-average the public EHT M87 visibilities.

Conventions
-----------
* u, v are in wavelengths; angles on the sky are in micro-arcseconds (uas).
* V(u,v) = integral I(x,y) exp[-2 pi i (u x + v y)] with x = East, y = North.
"""
from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CHECKSUMS = ROOT / "data" / "checksums.json"
BASE = "https://raw.githubusercontent.com/eventhorizontelescope/{repo}/HEAD/csv/{name}"

# Epoch label -> (repository, list of files).  Bands are kept separate until the
# likelihood, where they are fitted jointly.
EPOCHS = {
    "2017-04-05": ("2019-D01-01", [f"SR1_M87_2017_095_{b}_hops_netcal_StokesI.csv" for b in ("lo", "hi")]),
    "2017-04-06": ("2019-D01-01", [f"SR1_M87_2017_096_{b}_hops_netcal_StokesI.csv" for b in ("lo", "hi")]),
    "2017-04-10": ("2019-D01-01", [f"SR1_M87_2017_100_{b}_hops_netcal_StokesI.csv" for b in ("lo", "hi")]),
    "2017-04-11": ("2019-D01-01", [f"SR1_M87_2017_101_{b}_hops_netcal_StokesI.csv" for b in ("lo", "hi")]),
    "2018-04-21": ("2024-D01-01", [f"L2V1_M87_2018_111_b{b}_hops_netcal_10s_StokesI.csv" for b in (1, 2, 3, 4)]),
    "2018-04-25": ("2024-D01-01", [f"L2V1_M87_2018_115_b{b}_hops_netcal_10s_StokesI.csv" for b in (1, 2, 3, 4)]),
}

# Consecutive nights fitted with one source model.  A day is only about 3 GM/c^3 for M87*,
# so the source barely changes, while the Fourier coverage improves a lot.
JOINT = {"2017-04-05+06": ("2017-04-05", "2017-04-06"), "2017-04-10+11": ("2017-04-10", "2017-04-11")}

# The 2018 release uses different station codes; map both onto the 2017 ones.
ALIAS = {"AX": "AP", "MG": "AZ", "MM": "JC", "SW": "SM"}
# Co-located pairs: their baselines are too short to resolve the compact source
# and are dominated by arcsecond-scale jet emission.
INTRASITE = ({"AA", "AP"}, {"JC", "SM"})


@dataclass
class Vis:
    """Complex visibilities. ``scan`` indexes blocks that share station gains."""
    t: np.ndarray      # hours UTC
    s1: np.ndarray
    s2: np.ndarray
    u: np.ndarray
    v: np.ndarray
    vis: np.ndarray    # Jy, complex
    sig: np.ndarray    # Jy, thermal, per real/imag component
    scan: np.ndarray
    night: np.ndarray = None
    band: np.ndarray = None

    def __post_init__(self):
        for k in ("night", "band"):
            if getattr(self, k) is None:
                setattr(self, k, np.zeros(len(self.u), int))

    def __len__(self):
        return len(self.u)

    def select(self, m) -> "Vis":
        return Vis(*(getattr(self, k)[m] for k in self.__dataclass_fields__))


def fetch(verbose=True) -> None:
    """Download the 7 MB of CSV files used here and verify SHA-256 checksums."""
    known = json.loads(CHECKSUMS.read_text()) if CHECKSUMS.exists() else {}
    for repo, names in EPOCHS.values():
        for name in names:
            dst = RAW / repo / name
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                with urllib.request.urlopen(BASE.format(repo=repo, name=name), timeout=60) as r:
                    dst.write_bytes(r.read())
            digest = hashlib.sha256(dst.read_bytes()).hexdigest()
            if known.setdefault(name, digest) != digest:
                raise RuntimeError(f"checksum mismatch for {name}")
            if verbose:
                print(f"ok  {name}")
    CHECKSUMS.write_text(json.dumps(known, indent=1, sort_keys=True) + "\n")


def read_csv(path) -> Vis:
    rows = []
    with open(path) as f:
        for r in csv.reader(f):
            if r and not r[0].startswith("#"):
                rows.append(r)
    s1 = np.array([ALIAS.get(r[1].strip(), r[1].strip()) for r in rows])
    s2 = np.array([ALIAS.get(r[2].strip(), r[2].strip()) for r in rows])
    x = np.array([[float(r[i]) for i in (0, 3, 4, 5, 6, 7)] for r in rows])
    vis = x[:, 3] * np.exp(1j * np.deg2rad(x[:, 4]))
    # The released files define baseline 1-2 as (x1 - x2)/lambda, for which the
    # Fourier kernel is exp(+2 pi i ...) (see ftmatrix() in eht-imaging).  Negating
    # (u, v) restores the exp(-2 pi i ...) kernel used here.  Omitting this step
    # rotates every reconstructed image by exactly 180 degrees.
    return Vis(x[:, 0], s1, s2, -x[:, 1], -x[:, 2], vis, x[:, 5], np.zeros(len(rows), int))


def scan_average(d: Vis, gap_s=100.0) -> Vis:
    """Coherently average each baseline within a scan (a gap > gap_s starts a new one)."""
    times = np.unique(d.t)
    edges = np.concatenate([[0], np.cumsum(np.diff(times) * 3600 > gap_s)])
    scan = edges[np.searchsorted(times, d.t)]
    out = []
    for s in np.unique(scan):
        for a, b in sorted(set(zip(d.s1[scan == s], d.s2[scan == s]))):
            m = (scan == s) & (d.s1 == a) & (d.s2 == b)
            w = 1 / d.sig[m] ** 2
            avg = lambda q: np.sum(w * q[m]) / w.sum()
            out.append((avg(d.t), a, b, avg(d.u), avg(d.v), avg(d.vis), w.sum() ** -0.5, s))
    c = list(zip(*out))
    return Vis(*(np.array(k) for k in c))


def is_intrasite(d: Vis) -> np.ndarray:
    return np.array([{a, b} in INTRASITE for a, b in zip(d.s1, d.s2)])


def _stack(parts) -> Vis:
    """Concatenate data sets, keeping their scans (and so station gains) distinct."""
    col = {k: np.concatenate([getattr(p, k) for p in parts]) for k in Vis.__dataclass_fields__}
    scans, offset = [], 0
    for p in parts:
        scans.append(p.scan + offset)
        offset = scans[-1].max() + 1
    col["scan"] = np.concatenate(scans)
    return Vis(**col)


def load_epoch(epoch: str, min_snr=3.0, drop_intrasite=True, drop_station=None, band=None) -> Vis:
    """Scan-averaged data for one night (or JOINT pair), all bands stacked as separate scans."""
    if epoch in JOINT:
        parts = [load_epoch(e, min_snr, drop_intrasite, drop_station, band) for e in JOINT[epoch]]
        for i, p in enumerate(parts):
            p.night[:] = i
        return _stack(parts)
    repo, names = EPOCHS[epoch]
    parts = [scan_average(read_csv(RAW / repo / n)) for n in (names if band is None else [names[band]])]
    for i, p in enumerate(parts):
        p.band[:] = i
    d = _stack(parts)
    keep = np.abs(d.vis) / d.sig > min_snr
    if drop_intrasite:
        keep &= ~is_intrasite(d)
    if drop_station:
        keep &= (d.s1 != drop_station) & (d.s2 != drop_station)
    return d.select(keep)
