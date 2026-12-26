"""Rebuild the aft superstructure block (glass, astern-only: the mesh there is a made-up slanted sheet).

    python tools_patch_aft_block.py <in.obj> <out.obj> <ba-points.csv> <extra-points.json>

Three flat pieces from control points (BA frame):
  W1 lower aft window wall  : plane through 11, 12, 53, 54, 77, 78 (up to the deck)
  D  deck above it          : height from 77/78 (linear across the ship), from W1 forward to W2
  W2 bridge aft wall        : plane through 9, 10, 79, 80 (from the deck up to just above 79/80)
Every vertex inside the block's box goes to the nearest piece; the move fades out outside the box.
OBJ is RealityScan Y-up (BA = x, -z, y); only 'v' lines change.
"""
import csv, json, sys
import numpy as np
from tools_flatten_planes import load_obj


def fit(Q):
    c = Q.mean(0); n = np.linalg.svd(Q - c)[2][2]
    if n[0] < 0: n = -n                                # normal points forward (+x)
    return c, n


def main(inp, out, pts_csv, extra_json, fade_rings=25):
    P = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(pts_csv, encoding="utf-8"))}
    P.update({k: np.array(v) for k, v in json.load(open(extra_json)).items()})
    g = lambda *ls: np.array([P[f"point {l}"] for l in ls])
    c1, n1 = fit(g(11, 12, 53, 54, 77, 78)); c2, n2 = fit(g(9, 10, 79, 80))
    p77, p78 = P["point 77"], P["point 78"]
    zdeck = lambda y: p78[2] + (y - p78[1]) / (p77[1] - p78[1]) * (p77[2] - p78[2])
    ys = g(9, 10, 11, 12, 53, 54, 77, 78, 79, 80)[:, 1]
    y0, y1 = ys.min() - 0.3, ys.max() + 0.3
    zlo = min(P["point 11"][2], P["point 12"][2]) - 0.25
    ztop = max(P["point 79"][2], P["point 80"][2]) + 0.15
    for k, (c, n) in {"W1": (c1, n1), "W2": (c2, n2)}.items():
        print(k, "normal", n.round(3), "lean from vertical %.1f deg" % np.degrees(np.arcsin(abs(n[2]))))
    print("deck z at port/stbd: %.2f / %.2f" % (zdeck(p77[1]), zdeck(p78[1])))
    lines, V, F, vlines = load_obj(inp)
    X = np.c_[V[:, 0], -V[:, 2], V[:, 1]]
    xw1 = lambda q: c1[0] - ((q[:, 1] - c1[1]) * n1[1] + (q[:, 2] - c1[2]) * n1[2]) / n1[0]   # x of W1 at (y, z)
    xw2 = lambda q: c2[0] - ((q[:, 1] - c2[1]) * n2[1] + (q[:, 2] - c2[2]) * n2[2]) / n2[0]
    box = (X[:, 1] > y0) & (X[:, 1] < y1) & (X[:, 2] > zlo) & (X[:, 2] < ztop) & (X[:, 0] > xw1(X) - 2.5) & (X[:, 0] < xw2(X) + 0.6)
    Q = X[box].copy()
    zd = zdeck(Q[:, 1])
    # candidates: W1 (clamped to below deck), D (clamped between walls), W2 (clamped to above deck)
    q1 = Q - ((Q - c1) @ n1)[:, None] * n1; q1[:, 2] = np.minimum(q1[:, 2], zd); q1[:, 0] = xw1(q1)
    q2 = Q - ((Q - c2) @ n2)[:, None] * n2; q2[:, 2] = np.maximum(q2[:, 2], zd); q2[:, 0] = xw2(q2)
    qd = Q.copy(); qd[:, 2] = zd; qd[:, 0] = np.clip(qd[:, 0], xw1(qd), xw2(qd))
    C = np.stack([q1, qd, q2]); d = np.linalg.norm(C - Q[None], axis=2); best = d.argmin(0)
    T = C[best, np.arange(len(Q))]
    disp = np.zeros_like(X); disp[box] = T - Q
    fixed = box.copy()
    E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; E = np.r_[E, E[:, ::-1]]
    deg = np.bincount(E[:, 0], minlength=len(X)).astype(float)
    for _ in range(fade_rings):
        sm = np.zeros_like(X); np.add.at(sm, E[:, 0], disp[E[:, 1]])
        nd = 0.85 * sm / np.maximum(deg, 1)[:, None]; disp[~fixed] = nd[~fixed]
    mv = np.linalg.norm(T - Q, axis=1)
    print(f"block: {box.sum()} vertices (W1 {np.sum(best==0)}, deck {np.sum(best==1)}, W2 {np.sum(best==2)}), "
          f"move median {np.median(mv):.2f} m, p90 {np.percentile(mv, 90):.2f} m")
    X2 = X + disp; V2 = np.c_[X2[:, 0], X2[:, 2], -X2[:, 1]]
    for i, li in enumerate(vlines):
        parts = lines[li].split()
        lines[li] = b"v %.6f %.6f %.6f" % tuple(V2[i]) + (b" " + b" ".join(parts[4:]) if len(parts) > 4 else b"")
    open(out, "wb").write(b"\n".join(lines)); print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:5])
