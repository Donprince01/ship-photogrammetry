"""Trimmed ICP of a photogrammetry OBJ onto a reference mesh OBJ (both in the same rough frame).

    python tools_icp.py <moving.obj> <reference.obj> <out.json> [scale] [keep]

Samples the reference surface by area (big flat Rhino faces have few vertices),
uses only moving vertices inside the reference's bounding box (+1 m) and below the
mast-noise height, and each round keeps the `keep` fraction (default 0.5) of closest
pairs: the photo model has no underwater hull, the Rhino model has less clutter.
`scale` (yes/no, default no) also solves a uniform scale. Writes a transform for
step4_colmap.transform_obj (rotation, scale, translation).
"""
import json
import sys

import cv2
import numpy as np


def read_obj(p):
    V, F = [], []
    with open(p, encoding="utf-8", errors="replace") as f:
        for l in f:
            if l.startswith("v "):
                V.append(l.split()[1:4])
            elif l.startswith("f "):
                idx = [int(t.split("/")[0]) - 1 for t in l.split()[1:]]
                F += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    return np.array(V, float), np.array(F)


def sample_surface(V, F, n, rng):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    pick = rng.choice(len(F), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[pick] + u[:, None] * (b[pick] - a[pick]) + v[:, None] * (c[pick] - a[pick])


def similarity(a, b, with_scale):
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A / len(a))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (A ** 2).sum(1).mean() if with_scale else 1.0
    return R, s, mb - s * R @ ma


def main(moving, reference, out, scale="no", keep=0.5):
    rng = np.random.default_rng(0)
    keep, with_scale = float(keep), scale == "yes"
    rv, rf = read_obj(reference)
    ref = sample_surface(rv, rf, 1_000_000, rng).astype(np.float32)
    mv, _ = read_obj(moving)
    lo, hi = ref.min(0) - 1, ref.max(0) + 1
    hi[2] = min(hi[2], np.percentile(ref[:, 2], 99))      # skip mast-top noise
    m = mv[np.all((mv > lo) & (mv < hi), axis=1)]
    m = m[rng.choice(len(m), min(80_000, len(m)), replace=False)]
    index = cv2.flann_Index(ref, dict(algorithm=1, trees=4))
    R, s, t = np.eye(3), 1.0, np.zeros(3)
    for it in range(40):
        cur = (s * (R @ m.T)).T + t
        nn, d2 = index.knnSearch(cur.astype(np.float32), 1, params=dict(checks=64))
        d = np.sqrt(d2[:, 0])
        sel = d <= np.quantile(d, keep)
        dR, ds, dt = similarity(cur[sel], ref[nn[sel, 0]].astype(float), with_scale)
        R, s, t = dR @ R, ds * s, ds * dR @ t + dt
        print(f"iter {it:2d}: median {np.median(d):.3f} m, kept-mean {d[sel].mean():.3f} m, scale {s:.4f}")
        if np.linalg.norm(dt) < 1e-4 and abs(ds - 1) < 1e-6 and np.allclose(dR, np.eye(3), atol=1e-7):
            break
    json.dump({"rotation": R.tolist(), "scale": s, "translation": t.tolist()}, open(out, "w"), indent=1)
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    print(f"ICP correction: rotation {ang:.2f} deg, shift {np.round(t, 3)} m, scale {s:.4f} -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
