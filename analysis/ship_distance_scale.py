"""Does the network's distance mean metres? (26 Dec 2026)  Points on the smooth outside of the ship are moved outward and inward by known amounts; prints what the network
says there.  usage: python analysis/ship_distance_scale.py run36 run37 [--n 6000]"""
import argparse, sys, time
import numpy as np, torch
sys.path[:0] = [".", "analysis"]
import tools_shipsdf as T; T.DEV = "cpu"
from ship_views import Net
p = argparse.ArgumentParser(); p.add_argument("runs", nargs="+"); p.add_argument("--n", type=int, default=6000); o = p.parse_args(); t0 = time.time(); S = "work-rs-data2/shipsdf/"; ds = [-.15, -.08, -.04, 0, .02, .04, .08, .12, .2, .3]
A = {"bow": (88, 101, -9, 9, 7, 15.5), "port side": (45, 80, 7, 12, 6, 15), "stbd side": (45, 80, -12, -7, 6, 15), "house": (40, 62, -8, 8, 17, 24), "stern": (-2, 4, -9, 9, 5.5, 8)}
print("cm moved outward: " + "".join(f"{100 * d:+7.0f}" for d in ds))
for r in o.runs:
    z = np.load(S + r + "/sdf_open_fine.npz"); V, F = z["V"].astype(np.float64), z["F"]; rng = np.random.default_rng(0); m = Net(S + r, "cpu", .2)
    for k, b in A.items():
        C = V[F[:, 0]]; i = np.flatnonzero(((C > np.array(b[0::2])) & (C < np.array(b[1::2]))).all(1)); i = rng.choice(i, min(o.n, len(i)), False); a, c, d = (V[F[i, j]] for j in range(3)); N = np.cross(c - a, d - a); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); M = (a + c + d) / 3
        q = [m.sdf(torch.tensor(M + N * x, dtype=torch.float32)).detach().numpy() for x in ds]; s = np.sign(np.median(q[-3])); print(f"{r} {k:10s}      " + "".join(f"{100 * s * np.median(v):+7.1f}" for v in q))
print(f"({time.time() - t0:.0f} s)")
