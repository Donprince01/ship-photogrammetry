"""How far does a network's surface lie from points it never saw?  A quick look before a mesh exists: the value of the distance field at the
held-back points (every 10th of tools_ship_points.py) is about their distance to its surface.
usage (PYTHONPATH=.): python analysis/ship_net_points.py <label>=<run folder> [...]"""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import tools_ship_points as SP  # noqa: E402
from ship_edges import Outer  # noqa: E402
torch.set_num_threads(4)
z = np.load("work-rs-data2/ship-points/p3/points.npz"); X, sd = z["X"], z["sd"].max(1); k = (np.arange(len(X)) % 10 == 0) & (sd < .08) & (z["n_sc"] >= 2) & (z["n_ph"] >= 5); X = X[k].astype(np.float64); R = {}; t0 = time.time()
for a in sys.argv[1:]: lab, f = a.split("=", 1); R[lab] = np.asarray(Outer(f).sdf(X), float).reshape(-1)
print(f"{len(X)} held-back points ({time.time() - t0:.0f} s); distance to the surface 50/90 % (cm), inside the solid by over 10 cm (%)"); print(f"{'':14s}{'points':>7s}  " + "".join(f"{l:>26s}" for l in R))
for n, b in [("everything", None)] + list({**SP.RECESS, **SP.AREAS}.items()):
    i = np.ones(len(X), bool) if b is None else ((X >= np.array(b)[::2]) & (X <= np.array(b)[1::2])).all(1)
    if i.sum() >= 15: print(f"{n:14s}{i.sum():7d}  " + "".join(f"{100 * np.median(np.abs(d[i])):12.1f}{100 * np.percentile(np.abs(d[i]), 90):7.1f}{100 * (d[i] < -.1).mean():6.0f}%" for d in R.values()))
