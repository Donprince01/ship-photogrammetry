"""Level a loose mesh piece on its dominant flat surface, for rough alignment in CloudCompare.

    python tools_level_piece.py <in.obj> <out.obj> [target_size_m] [flip]

Finds the largest plane (RANSAC on the vertices; for the helideck piece that is the
deck), rotates it to Z-up, centres the plane on the origin and scales the plane's
largest extent to target_size_m (default 20). Pass "flip" if the result is upside down.
The scale is only a starting point: CloudCompare's point-pair Align with "adjust scale"
fixes it. Textures stay valid (only v/vn lines change).
"""
import json
import sys
from pathlib import Path

import numpy as np

from step4_colmap import transform_obj


def vertices(obj):
    with open(obj, encoding="utf-8") as f:
        return np.array([l.split()[1:4] for l in f if l.startswith("v ")], dtype=float)


def ransac_plane(p, rounds=2000, tol_rel=0.01, seed=0):
    rng = np.random.default_rng(seed)
    tol = tol_rel * np.ptp(p, axis=0).max()
    best, best_n = None, 0
    for _ in range(rounds):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((p - a) @ n) < tol
        if inl.sum() > best_n:
            best, best_n = inl, inl.sum()
    q = p[best]
    centre = q.mean(axis=0)
    n = np.linalg.svd(q - centre)[2][2]          # refit on inliers
    return n, centre, best


def main(src, dst, target=20.0, flip=None):
    p = vertices(src)
    n, centre, inl = ransac_plane(p)
    # sign: most off-plane geometry (railings, bridge front, masts) sits above a deck
    off = (p[~inl] - centre) @ n
    if np.median(off) < 0:
        n = -n
    if flip == "flip":
        n = -n
    # rotation taking n to +Z (Rodrigues)
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(n, z), float(n @ z)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + vx + vx @ vx / (1 + c) if c > -0.999 else np.diag([1.0, -1.0, -1.0])
    deck = (p[inl] - centre) @ R.T
    s = float(target) / np.ptp(deck[:, :2], axis=0).max()
    report = {"rotation": R.tolist(), "scale": s, "translation": (-s * (R @ centre)).tolist()}
    transform_obj(Path(src), Path(dst), report)
    Path(dst).with_suffix(".level.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"plane inliers {inl.mean():.0%}, scale {s:.4f}, -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:])
