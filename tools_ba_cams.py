"""Helpers: read BA seed cameras and photo-solved points; project; ray-plane."""
import csv
from pathlib import Path
import numpy as np


def quat(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def load(ba):
    ba = Path(ba)
    X = {r["point"]: np.array([float(r["x"]), float(r["y"]), float(r["z"])]) for r in csv.DictReader(open(ba / "ba-points.csv", encoding="utf-8"))}
    cams = {}
    for l in (ba / "seed/cameras.txt").read_text(encoding="utf-8").splitlines():
        p = l.split()
        if p and p[0] != "#": cams[p[0]] = (int(p[2]), int(p[3]), *map(float, p[4:8]))
    poses = {}
    for l in (ba / "seed/images.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        p = l.split()
        if len(p) >= 10 and p[0] != "#":
            poses[p[9].casefold()] = (quat(list(map(float, p[1:5]))), np.array(list(map(float, p[5:8]))), cams[p[8]])
    return X, poses


def project(pose, P):
    R, t, (w, h, f, cx, cy, k) = pose
    c = R @ P + t
    if c[2] <= 0: return None
    a, b = c[0] / c[2], c[1] / c[2]; r = 1 + k * (a * a + b * b)
    return np.array([f * a * r + cx - .5, f * b * r + cy - .5])


def ray(pose, u, v):
    """world ray (origin, direction) through click pixel (u, v); undistorts k1 by iteration"""
    R, t, (w, h, f, cx, cy, k) = pose
    x, y = (u + .5 - cx) / f, (v + .5 - cy) / f
    a, b = x, y
    for _ in range(20):
        r = 1 + k * (a * a + b * b); a, b = x / r, y / r
    d = R.T @ np.array([a, b, 1.]); C = -R.T @ t
    return C, d / np.linalg.norm(d)


def plane_hit(pose, u, v, n, d0):
    """intersection with plane n.X = d0"""
    C, d = ray(pose, u, v)
    s = (d0 - n @ C) / (n @ d)
    return C + s * d
