"""Unwarp a photogrammetry mesh onto a reference model with a smooth deformation.

    python tools_unwarp.py <photo.obj> <reference.obj> <out.obj> [knots] [keep] [ref_scale] [rounds] [smooth]

Single-video reconstructions bend slowly along the ship (scale drift, sag, twist).
The reference (your Rhino model: flat sides, straight decks) says where those surfaces
really are. This fits a smooth displacement field

    d(p) = sum_k B_k(x) * (a_k + b_k*y + c_k*z)      (a, b, c are 3-vectors)

with cubic B-splines B_k along the ship (knots, default 8 over the length): per
station a shift, a shear/twist in the cross-section, and a local scale. It is solved
point-to-plane against the reference's nearest surface, trimmed to the `keep` closest
fraction (default 0.6, so cranes, mast noise and missing underwater hull don't pull),
with a smoothness penalty between neighbouring knots. Only low-frequency bending is
removed; windows, openings and other local detail are carried along unchanged.
The texture stays valid (only v lines change). ref_scale multiplies the reference
coordinates (1000 for a metre reference against a millimetre photo mesh).
"""
import sys

import cv2
import numpy as np

from tools_icp import read_obj, sample_surface


def bspline_basis(x, lo, hi, k):
    """Uniform cubic B-spline basis, k functions over [lo, hi]; returns (n, k)."""
    n_seg = k - 3
    u = np.clip((x - lo) / (hi - lo), 0, 1 - 1e-9) * n_seg
    seg = np.floor(u).astype(int)
    t = u - seg
    w = np.stack([(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3], 1) / 6
    B = np.zeros((len(x), k))
    for j in range(4):
        B[np.arange(len(x)), seg + j] = w[:, j]
    return B


def design(p, lo, hi, k, ys, zs):
    B = bspline_basis(p[:, 0], lo, hi, k)
    return np.concatenate([B, B * (p[:, 1:2] / ys), B * (p[:, 2:3] / zs)], 1)   # (n, 3k)


def displace(p, coef, lo, hi, k, ys, zs):
    return design(p, lo, hi, k, ys, zs) @ coef        # coef (3k, 3)


def main(photo, reference, out, knots=8, keep=0.6, ref_scale=1.0, rounds=20, smooth=3.0):
    knots, keep, ref_scale, rounds, smooth = int(knots), float(keep), float(ref_scale), int(rounds), float(smooth)
    rng = np.random.default_rng(0)
    rv, rf = read_obj(reference)
    rv = rv * ref_scale
    a, b, c = rv[rf[:, 0]], rv[rf[:, 1]], rv[rf[:, 2]]
    fn = np.cross(b - a, c - a)
    area = np.linalg.norm(fn, axis=1)
    ok = area > 0
    rf, fn, area = rf[ok], fn[ok] / area[ok, None], area[ok]
    pick = rng.choice(len(rf), 1_500_000, p=area / area.sum())
    u, v = rng.random(len(pick)), rng.random(len(pick))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    A0, B0, C0 = rv[rf[pick, 0]], rv[rf[pick, 1]], rv[rf[pick, 2]]
    ref = (A0 + u[:, None] * (B0 - A0) + v[:, None] * (C0 - A0)).astype(np.float32)
    ref_n = fn[pick]
    index = cv2.flann_Index(ref, dict(algorithm=1, trees=4))

    pv, _ = read_obj(photo)
    lo_r, hi_r = ref.min(0), ref.max(0)
    span = hi_r - lo_r
    sel = np.all((pv > lo_r - 0.01 * span) & (pv < hi_r + 0.01 * span), axis=1)
    pts = pv[sel][rng.choice(sel.sum(), min(60_000, sel.sum()), replace=False)]
    lo, hi = pv[:, 0].min(), pv[:, 0].max()
    ys, zs = max(abs(lo_r[1]), abs(hi_r[1])), span[2]
    k = knots
    D = design(pts, lo, hi, k, ys, zs)                 # fixed: field is a function of the original point
    coef = np.zeros((3 * k, 3))
    # smoothness: second differences between neighbouring knots, per block and axis
    S = np.zeros((3 * (k - 2), 3 * k))
    for blk in range(3):
        for i in range(k - 2):
            S[blk * (k - 2) + i, blk * k + i: blk * k + i + 3] = [1, -2, 1]
    # small ridge so blocks without data (e.g. no reference at the bow tip) stay put
    ridge = np.eye(3 * k) * 1e-3
    for it in range(rounds):
        cur = pts + D @ coef
        nn, d2 = index.knnSearch(cur.astype(np.float32), 1, params=dict(checks=64))
        nn = nn[:, 0]
        q, n = ref[nn].astype(float), ref_n[nn]
        dist = np.sqrt(d2[:, 0])
        lim = np.quantile(dist, keep)
        m = dist <= lim
        # residual along the normal: n . (p + D c - q) = 0 ; unknown: 9k numbers (coef flattened per axis)
        r = np.einsum("ij,ij->i", n[m], q[m] - pts[m])
        J = np.concatenate([D[m] * n[m, a_:a_ + 1] for a_ in range(3)], 1)      # (m, 9k)
        w = len(r) / (3 * k) * smooth
        lhs = J.T @ J
        for a_ in range(3):
            sl = slice(a_ * 3 * k, (a_ + 1) * 3 * k)
            lhs[sl, sl] += w * (S.T @ S) * (1 / (span[0] / k) ** 0) + ridge * len(r)
        x = np.linalg.solve(lhs, J.T @ r)
        new = x.reshape(3, 3 * k).T
        change = np.abs(D @ (new - coef)).max()
        coef = new
        print(f"round {it:2d}: median {np.median(dist):.3f}, kept-mean {dist[m].mean():.3f}, max change {change:.3f}")
        if change < 1e-3 * span[0] / 100:
            break
    disp_all = displace(pv, coef, lo, hi, k, ys, zs)
    print(f"displacement over the mesh: median {np.median(np.linalg.norm(disp_all, axis=1)):.3f}, "
          f"max {np.linalg.norm(disp_all, axis=1).max():.3f}")
    # write: same OBJ, moved v lines
    i = 0
    with open(photo, encoding="utf-8") as src, open(out, "w", encoding="utf-8") as dst:
        for line in src:
            if line.startswith("v "):
                f = line.split()
                p = pv[i] + disp_all[i]
                line = " ".join(["v", *(f"{c_:.4f}" for c_ in p), *f[4:]]) + "\n"
                i += 1
            dst.write(line)
    np.savez(str(out) + ".field.npz", coef=coef, lo=lo, hi=hi, k=k, ys=ys, zs=zs)
    print("->", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
