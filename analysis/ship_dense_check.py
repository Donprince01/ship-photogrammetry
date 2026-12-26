"""How far does a run's surface lie from the dense checked points (tools_ship_dense.py), area by area?  (25 Dec 2026)

These points line up within 2-4 cm (the held-back points of p3 scatter by 7-20 cm), so they show smaller mistakes than ship_ray_check.py. For runs that
trained on them it only shows how well they were followed; --held-from <first set> keeps just the points that are new against that set.

usage (PYTHONPATH=.): python analysis/ship_dense_check.py <label>=<run folder>[:model file] [...] [--points folder] [--least 6] [--held-from folder]"""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import tools_shipsdf as T  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--points", default="work-rs-data2/ship-points/dense"); ap.add_argument("--least", type=int, default=6); ap.add_argument("--held-from"); ap.add_argument("--dev", default="cpu"); o = ap.parse_args()
T.DEV = o.dev; torch.set_num_threads(3)
q = np.load(Path(o.points) / "points.npz"); X, npn, zone, Z = q["X"], q["n_ph"], q["zone"], [str(v) for v in q["zones"]]; k = npn >= o.least
if o.held_from:                                       # not within 15 cm of a point the run trained on
    from tools_ship_dense import pairs
    i, _ = pairs(np.load(Path(o.held_from) / "points.npz")["X"], X, .15); m = np.ones(len(X), bool); m[i] = False; k &= m
X, zone = X[k], zone[k]; D = []
for a in o.runs:
    l, _, f = a.partition("="); f, _, mf = f.partition(":"); p = Path(f) / (mf or "model.pt"); ck = torch.load(p, map_location=o.dev, weights_only=False); m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]); m.load_state_dict(ck["model"]); m = m.to(o.dev).eval(); m.asym_on = True
    with torch.no_grad(): D.append((l, np.concatenate([(m.sdf((torch.tensor(b, dtype=torch.float32, device=o.dev) - T.CENTER.to(o.dev)) / T.SCALE) * T.SCALE).cpu().numpy() for b in np.array_split(X, max(1, len(X) // 40000))])))
print(f"{len(X)} dense points agreed on by {o.least}+ photos; share within 5 / 10 / 20 cm of the surface | median distance, + = the surface lies too deep (cm)"); print(" " * 26 + "".join(f"{l:40s}" for l, _ in D))
f = lambda s: f"{100 * (abs(s) < .05).mean():3.0f} {100 * (abs(s) < .1).mean():3.0f} {100 * (abs(s) < .2).mean():3.0f} % | {100 * np.median(s):+5.1f}, {100 * np.median(abs(s)):4.1f}"
for n, j in [("everything", np.ones(len(X), bool))] + [(z, zone == i) for i, z in enumerate(Z)]:
    if j.sum() > 30: print(f"{n:14s}{j.sum():7d}     " + "".join(f"{f(s[j]):40s}" for _, s in D))
