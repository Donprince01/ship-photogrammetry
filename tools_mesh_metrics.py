"""Accuracy and smoothness numbers for a ship mesh in a BA frame.

    python tools_mesh_metrics.py <ba-dir> <mesh.obj> [--yup] [--zmin 4.7] [--label name]

  points  distance from each control point (<ba-dir>/ba-points.csv) to the mesh surface: median, p90
  heli    helideck (inside the polygon of points 2, 23, 44-52, less 0.5 m): roughness = RMS about the best plane there,
          offset = mean height of the mesh above the plane of the control points
  aftdeck aft working deck floor (points 62-67, 26, 33, 34, 76): same
  hull    hull sides amidships (x 35-55 m, z 6-10 m, |y| > 7 m, port and starboard): RMS about a smooth
          quadratic surface y(x, z) fitted to the mesh there (bumps), and the fitted half-breadth at x 45, z 8
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from tools_sil_eval import read_obj

DEV = "cuda"


def samples(V, F, n, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    V = torch.as_tensor(V, dtype=torch.float32, device=DEV); F = torch.as_tensor(F, device=DEV)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = torch.cross(b - a, c - a, dim=1)
    area = 0.5 * cr.norm(dim=1)
    cdf = torch.cumsum(area.double(), 0); cdf = (cdf / cdf[-1]).float()
    pick = torch.searchsorted(cdf, torch.rand(n, device=DEV, generator=g)).clamp(max=len(F) - 1)
    u, v = torch.rand(n, device=DEV, generator=g), torch.rand(n, device=DEV, generator=g)
    flip = u + v > 1
    u, v = torch.where(flip, 1 - u, u), torch.where(flip, 1 - v, v)
    P = a[pick] + u[:, None] * (b[pick] - a[pick]) + v[:, None] * (c[pick] - a[pick])
    N = cr[pick] / (cr[pick].norm(dim=1, keepdim=True) + 1e-12)
    return P, N


def nearest(Q, P, chunk=2_000_000):
    # exact differences: the default matrix-product cdist computes |q|^2 + |p|^2 - 2 q.p in float32, which at ship
    # coordinates (~50-100 m) rounds small distances to steps of about 2 cm (fixed 2026-12-19)
    best = torch.full((len(Q),), float("inf"), device=DEV)
    for k in range(0, len(P), chunk):
        best = torch.minimum(best, torch.cdist(Q, P[k:k + chunk], compute_mode="donot_use_mm_for_euclid_dist").min(1).values)
    return best


def plane(X):
    m = X.mean(0); U, S, Vt = torch.linalg.svd(X - m, full_matrices=False)
    n = Vt[-1]
    return m, n if n[2] >= 0 else -n


def cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def in_hull_xy(P, Q, shrink):
    q = Q[:, :2].cpu().numpy()
    q = q[np.argsort(q[:, 0] + 1e-9 * q[:, 1])]
    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and cross2(h[-1] - h[-2], p - h[-2]) <= 0:
                h.pop()
            h.append(p)
        return h
    hull = np.array(half(q)[:-1] + half(q[::-1])[:-1])        # counter-clockwise
    inside = torch.ones(len(P), dtype=torch.bool, device=DEV)
    for k in range(len(hull)):
        a, b = hull[k], hull[(k + 1) % len(hull)]
        e = b - a; nrm = np.array([-e[1], e[0]]) / np.linalg.norm(e)   # inward normal (ccw)
        inside &= ((P[:, 0] - a[0]) * nrm[0] + (P[:, 1] - a[1]) * nrm[1]) > shrink
    return inside


def deck_metrics(P, pts, ids):
    Q = torch.tensor(np.array([pts[f"point {i}"] for i in ids if f"point {i}" in pts]), dtype=torch.float32, device=DEV)
    m0, n0 = plane(Q)
    # region: inside the convex polygon of the points (XY, shrunk 0.5 m), within 1 m of their plane
    d0 = (P - m0) @ n0
    sel = in_hull_xy(P, Q, 0.5) & (d0.abs() < 1.0)
    X = P[sel]
    if len(X) < 100:
        return dict(n=len(X))
    m1, n1 = plane(X)
    r = (X - m1) @ n1
    return dict(n=len(X), rough_cm=float(r.pow(2).mean().sqrt()) * 100, offset_cm=float(d0[sel].mean()) * 100,
                tilt_deg=float(torch.rad2deg(torch.acos(n1 @ n0).clamp(max=1))))


def hull_metrics(P, N):
    out = {}
    for side, sgn in (("port", 1), ("stbd", -1)):
        sel = (P[:, 0] > 35) & (P[:, 0] < 55) & (P[:, 2] > 6) & (P[:, 2] < 10) & (P[:, 1] * sgn > 7) & (N[:, 1] * sgn > 0.7)
        X = P[sel]
        if len(X) < 200:
            out[side] = dict(n=len(X)); continue
        x, z, y = X[:, 0] - 45, X[:, 2] - 8, X[:, 1] * sgn
        A = torch.stack([torch.ones_like(x), x, z, x * x, z * z, x * z], 1)
        w = torch.ones_like(y)
        for _ in range(4):                                    # robust (railings, fenders)
            c = torch.linalg.lstsq(A * w[:, None], (y * w)[:, None]).solution[:, 0]
            r = y - A @ c
            s = 1.4826 * r.abs().median() + 1e-4
            w = (r.abs() < 3 * s).float()
        r = r[w > 0]
        out[side] = dict(n=int((w > 0).sum()), rough_cm=float(r.pow(2).mean().sqrt()) * 100, halfbreadth_m=float(c[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ba"); ap.add_argument("mesh")
    ap.add_argument("--yup", action="store_true"); ap.add_argument("--zmin", type=float, default=4.7)
    ap.add_argument("--label", default="")
    o = ap.parse_args()
    V, F = read_obj(o.mesh, o.yup)
    F = F[V[F].mean(1)[:, 2] >= o.zmin]
    P, N = samples(V, F, 20_000_000)
    pts = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(Path(o.ba) / "ba-points.csv", encoding="utf-8"))
           if r["x"] not in ("", "nan")}
    Q = torch.tensor(np.array(list(pts.values())), dtype=torch.float32, device=DEV)
    d = nearest(Q, P).cpu().numpy()
    heli = deck_metrics(P, pts, [2, 23, 44, 45, 46, 47, 48, 49, 50, 51, 52])
    aft = deck_metrics(P, pts, [62, 63, 64, 65, 66, 67, 26, 33, 34, 76])
    hull = hull_metrics(P, N)
    f = lambda d_: " ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}" for k, v in d_.items())
    print(f"[{o.label}] points: median {np.median(d) * 100:.1f} cm, p90 {np.percentile(d, 90) * 100:.1f} cm (n {len(d)})")
    print(f"[{o.label}] helideck: {f(heli)}")
    print(f"[{o.label}] aft deck: {f(aft)}")
    for side, h in hull.items():
        print(f"[{o.label}] hull {side}: {f(h)}")


if __name__ == "__main__":
    main()
