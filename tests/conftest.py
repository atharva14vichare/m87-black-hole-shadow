import numpy as np
import pytest

from umbra.data import Vis


@pytest.fixture(scope="session")
def toy():
    """Seven-station synthetic array, 6 scans: tests need no downloaded data."""
    rng = np.random.default_rng(3)
    st = ["AA", "AP", "AZ", "JC", "LM", "PV", "SM"]
    pos = dict(zip(st, rng.normal(0, 3e9, (7, 2))))
    rows = []
    for s in range(6):
        c, q = np.cos(s * 0.2), np.sin(s * 0.2)
        for i in range(7):
            for j in range(i + 1, 7):
                du = pos[st[i]] - pos[st[j]]
                rows.append((s, st[i], st[j], c * du[0] + q * du[1], -q * du[0] + c * du[1], 1.0, 1e-5, s))
    k = list(zip(*rows))
    return Vis(*(np.array(x) for x in k))
