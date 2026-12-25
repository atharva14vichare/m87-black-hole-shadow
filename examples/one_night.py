"""Quick demo: fit one night of EHT data with a ring and without one.

    python examples/one_night.py                      11 April 2017, one extra Gaussian each
    python examples/one_night.py 2018-04-21 3         another night, three extra Gaussians

Give both models more Gaussians and watch the source without a ring catch up.
"""
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

from umbra import fit, imaging, synth
from umbra.closure import ClosureLikelihood
from umbra.data import ROOT, load_epoch
from umbra.models import Model

night = sys.argv[1] if len(sys.argv) > 1 else "2017-04-11"
extra = int(sys.argv[2]) if len(sys.argv) > 2 else 1

L = ClosureLikelihood(load_epoch(night))
print(f"{night}: {len(L.d)} visibilities -> {L.ncp} closure phases + {L.nca} closure amplitudes")

bic = []
fig, axes = plt.subplots(1, 2, figsize=(7, 3.8))
for ax, model, name in zip(axes, (Model("ring2", extra), Model("gauss", extra)), ("with a ring", "without a ring")):
    t = time.time()
    best = fit.maximum_likelihood(L, model, restarts=60, hops=100 * extra, seed=1)
    p = np.array([best["params"][k] for k in model.names])
    img = synth.render(model, p, n=128, pix=1.0, blur=12)
    seen = imaging.ring_features(img, 1.0)
    bic.append(best["bic"])
    print(f"{name:15s} {model.ndim:2d} parameters   ln L = {best['lnl']:7.1f}   BIC = {best['bic']:7.1f}   ({time.time() - t:.0f} s)")
    if model.core != "gauss":
        print(f"{'':15s} diameter {seen['d']:.1f} uas, bright side {np.degrees(seen['pa']):.0f} deg East of North")
    ax.imshow(img, origin="lower", extent=(64, -64, -64, 64), cmap="afmhot")
    ax.set(title=name, xlabel="East (µas)", ylabel="North (µas)")

print(f"BIC difference in favour of the ring: {bic[1] - bic[0]:.0f}")
fig.tight_layout()
out = ROOT / "figures" / "one_night.png"
fig.savefig(out, dpi=130)
print("wrote", out)
