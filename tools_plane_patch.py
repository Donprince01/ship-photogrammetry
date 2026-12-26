"""Rebuild one flat wall of a mesh from control points (for glass / poorly matched areas).

    python tools_plane_patch.py <in.obj> <out.obj> <ba-points.csv> "53,54,11,12" [--margin 0.3] [--front 2.5] [--back 3.0]

The plane goes through the given BA points (least squares). Vertices inside the points' rectangle on that
plane (grown by --margin m) and within --front m in front of / --back m behind it are moved onto it; the move
fades out over the next rings of vertices. The OBJ is RealityScan Y-up (BA = x, -z, y); only 'v' lines change.
"""
import argparse, csv
from pathlib import Path

import numpy as np

from tools_flatten_planes import load_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", type=Path); ap.add_argument("out", type=Path); ap.add_argument("points", type=Path)
    ap.add_argument("labels"); ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--front", type=float, default=2.5); ap.add_argument("--back", type=float, default=3.0)
    ap.add_argument("--fade-rings", type=int, default=25)
    o = ap.parse_args()
    P = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(o.points, encoding="utf-8"))}
    Q = np.array([P["point " + l.strip()] for l in o.labels.split(",")])
    c = Q.mean(0); _, s, vt = np.linalg.svd(Q - c); n = vt[2]
    if n @ (np.array([0, 0, 0]) - c) < 0: pass
    u, w = vt[0], vt[1]
    print("plane normal", n.round(3), "point residuals mm", np.round((Q - c) @ n * 1000))
    lines, V, F, vlines = load_obj(o.inp)
    X = np.c_[V[:, 0], -V[:, 2], V[:, 1]]
    a, b, d = (X - c) @ u, (X - c) @ w, (X - c) @ n
    qa, qb = (Q - c) @ u, (Q - c) @ w
    inside = (a > qa.min() - o.margin) & (a < qa.max() + o.margin) & (b > qb.min() - o.margin) & (b < qb.max() + o.margin)
    sel = inside & (d > -o.back) & (d < o.front)
    # the side facing the cameras is unknown here; front/back are symmetric enough for a wall: use max of both
    disp = np.zeros_like(X); disp[sel] = -d[sel, None] * n
    fixed = sel.copy()
    E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; E = np.r_[E, E[:, ::-1]]
    deg = np.bincount(E[:, 0], minlength=len(X)).astype(float)
    for _ in range(o.fade_rings):
        sm = np.zeros_like(X); np.add.at(sm, E[:, 0], disp[E[:, 1]])
        nd = 0.85 * sm / np.maximum(deg, 1)[:, None]
        disp[~fixed] = nd[~fixed]
    X2 = X + disp
    print(f"moved {sel.sum()} vertices onto the plane, move median {np.median(np.abs(d[sel]))*1000:.0f} mm, max {np.abs(d[sel]).max()*1000:.0f} mm")
    V2 = np.c_[X2[:, 0], X2[:, 2], -X2[:, 1]]
    for i, li in enumerate(vlines):
        parts = lines[li].split()
        lines[li] = b"v %.6f %.6f %.6f" % tuple(V2[i]) + (b" " + b" ".join(parts[4:]) if len(parts) > 4 else b"")
    o.out.write_bytes(b"\n".join(lines)); print("wrote", o.out)


if __name__ == "__main__":
    main()
