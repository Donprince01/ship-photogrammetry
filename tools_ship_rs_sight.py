"""RealityScan's checked surface as proof of open space (25 Dec 2026).

tools_ship_air.py counts the lines of sight to the matched points. The matched points are sparse on plain paint, so the space in front
of plain walls (inside a recess, above the stern roller) stays unproven. The points of RealityScan's surface that agree with the matched
points around them (tools_ship_rs.py dense) are the same kind of proof: every photo that sees such a point looks through empty space.
This finds, for each of them, the photos that see it: nothing of RealityScan's own surface in front of it, inside the ship's mask, not
at a grazing angle, sharp enough. Writes a point set that tools_ship_air.py can read.

usage (PYTHONPATH=.): python tools_ship_rs_sight.py --ties <ties file> --rows a:b[,c:d] --mesh <mesh npz> --out work-rs-data2/ship-points/rsx"""
import argparse, time
from pathlib import Path

import numpy as np

import tools_ship_points as SP
import tools_ship_rs_depth as RD


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ties", required=True); p.add_argument("--rows", required=True); p.add_argument("--mesh", default="work-rs-data2/ship-rs/v_base/ship_rs_nolid.npz"); p.add_argument("--out", required=True); p.add_argument("--tol", type=float, default=.06, help="m a point may lie behind the surface in front of it"); p.add_argument("--slant", type=float, default=.3, help="cosine between the surface's normal and the view"); p.add_argument("--px", type=float, default=12., help="pixels per metre"); o = p.parse_args(); t0 = time.time()
    z = np.load(o.ties); X, N = z["X"], z["n"]; r = np.concatenate([np.arange(*[int(v) if v else d for v, d in zip(q.split(":"), (0, len(X)))]) for q in o.rows.split(",")]); X, N = X[r].astype(np.float64), N[r].astype(np.float64); cams = SP.cameras(); op, oc = [], []
    see = RD.seen(cams, X, np.zeros(0, int), np.zeros(0, int), o.mesh, o.tol, cell_m=.06)
    for i, k in enumerate(see):
        if not len(k): continue
        c = cams[i]; C = -np.asarray(c["R"]).T @ np.asarray(c["t"]); d = C - X[k]; L = np.linalg.norm(d, axis=1); g = (np.abs((d * N[k]).sum(1)) / L > o.slant) & (c["fx"] / L > o.px); op.append(k[g]); oc.append(np.full(int(g.sum()), i))
    op, oc = np.concatenate(op), np.concatenate(oc); out = Path(o.out); out.mkdir(parents=True, exist_ok=True); n = np.bincount(op, minlength=len(X)); np.savez(out / "points.npz", X=X, sd=np.full((len(X), 3), .05), n_ph=n, n_sc=n, op=op, oc=oc, names=np.array([c["name"] for c in cams])); print(f"{len(X)} points of RealityScan's checked surface, {len(op)} lines of sight, photos per point 10/50/90% {np.percentile(n, [10, 50, 90])} ({time.time() - t0:.0f} s)")


if __name__ == "__main__": main()
