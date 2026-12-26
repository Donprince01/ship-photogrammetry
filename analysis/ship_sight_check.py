"""How deep do lines of sight cut into a trained run before they reach their checked point?  (25 Dec 2026)

A line from a photo to a point it shows must be free up to just before the point. Lines are only good to a few cm sideways, so brushing an edge says little;
what counts is how many cut deeper than 4 or 8 cm into something solid: a plate that is not there in reality. Two sets: the lines the runs are trained with
(--sight-npz) and lines to the held-back points (every 10th of ship-points/p3, never trained on). Works on the network, no mesh, ~7 s a run on the processor.
usage (PYTHONPATH=.): python analysis/ship_sight_check.py <label>=<run folder>[:<model file>] ... [--n 9000]"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "."); sys.path.insert(0, "analysis")
import tools_shipsdf as T, tools_ship_points as SP


def lines(cams, n, r):
    """X, C, how far before the point the line has to be free (m), for both sets"""
    cen = lambda names: np.array([-np.asarray(cams[str(q)]["R"]).T @ np.asarray(cams[str(q)]["t"]) if str(q) in cams else [np.nan] * 3 for q in names])
    z = np.load("work-rs-data2/shipsdf/run36_inputs/sight_run36.npz"); X, p, m, c = z["X"], z["photo"], z["m"], cen(z["names"]); k = r.permutation(np.flatnonzero(np.isfinite(c[p, 0])))[:n]; yield "trained with", X[k], c[p[k]], m[k]
    z = np.load("work-rs-data2/ship-points/p3/points.npz"); X, op, oc, c = z["X"], z["op"], z["oc"], cen(z["names"]); t = (np.arange(len(X)) % 10 == 0) & (z["sd"].max(1) < .05) & (z["n_sc"] >= 2) & (z["n_ph"] >= 5); k = r.permutation(np.flatnonzero(t[op] & np.isfinite(c[oc, 0])))[:n]; yield "held back", X[op[k]], c[oc[k]], np.full(len(k), .3)


@torch.no_grad()
def deepest(N, X, C, m):
    """how deep below the surface each line gets (m, 0 = free) and how close it passes to something solid"""
    L = (X - C).norm(dim=1); d = (X - C) / L[:, None]; near, _, _ = T.ray_box(C, d, N.lo, N.hi); s = torch.maximum(near + .05, L - 12); e = .02
    g = torch.stack([N.sdf(X + e * v) - N.sdf(X - e * v) for v in torch.eye(3)], 1); sin = (g / g.norm(dim=1, keepdim=True).clamp(min=1e-9) * d).sum(1).abs(); end = L - m / sin.clamp(min=.2); on, low = s < end, torch.full_like(s, 9.)
    for _ in range(500):
        i = torch.nonzero(on).squeeze(1)
        if not len(i): break
        v = N.sdf(C[i] + d[i] * s[i, None]); low[i] = torch.minimum(low[i], v); s[i] += (v.abs() * .8).clamp(min=.02, max=1.); on[i] &= s[i] < end[i]
    return low.numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--n", type=int, default=9000); ap.add_argument("--threads", type=int, default=4); o = ap.parse_args(); torch.set_num_threads(o.threads); T.DEV = "cpu"; from ship_views import Net
    S = [(a, *(torch.tensor(np.asarray(v), dtype=torch.float32) for v in b)) for a, *b in lines({c["name"]: c for c in SP.cameras()}, o.n, np.random.default_rng(5))]; Z = {**SP.RECESS, **SP.AREAS}; R = {}
    for r in o.runs:
        l, _, f = r.partition("="); t = time.time(); N = Net(f, "cpu", .2); R[l] = [deepest(N, X, C, m) for _, X, C, m in S]; print(f"{l}: {time.time() - t:.0f} s", flush=True)
    for j, (a, X, C, m) in enumerate(S):
        X = X.numpy(); print(f"\nlines {a}: {len(X)}; share that cuts deeper than 2 / 4 / 8 cm into something solid"); print(" " * 22 + "".join(f"{l:^24s}" for l in R))
        for nam, b in [("everything", None)] + list(Z.items()):
            q = np.ones(len(X), bool) if b is None else ((X > np.array(b).reshape(3, 2)[:, 0]) & (X < np.array(b).reshape(3, 2)[:, 1])).all(1)
            if q.sum() >= 40: print(f"{nam:15s} {q.sum():5d} " + "".join("{:^24s}".format(" / ".join(f"{100 * (v[j][q] < -t).mean():4.1f}" for t in (.02, .04, .08)) + " %") for v in R.values()))


if __name__ == "__main__": main()
