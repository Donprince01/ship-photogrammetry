"""Snap a flat deck of a photo mesh onto the matching plane of the Rhino hull.

    python tools_snap_deck.py <photo_mm.obj> <out_mm.obj> <x_min_m> <x_max_m> [tol_m]

The deck plane and footprint come from the hull (cc/turva_hull_rhino.obj): upward
faces (normal z > 0.98) between x_min and x_max at the most common height. Photo
vertices inside that footprint (0.25 m grid) and within tol_m (default 1.5) of the
plane get z = plane height; between tol_m and 1.6 x tol_m they are blended, so
railings and equipment further off stay. Only "v" lines change (same order), so the
texture, mtllib and faces are kept as they are.
"""
import sys

import cv2
import numpy as np

from tools_icp import read_obj


def main(src, dst, x_min, x_max, tol=1.5):
    x_min, x_max, tol = float(x_min), float(x_max), float(tol)
    H, HF = read_obj("cc/turva_hull_rhino.obj")
    c = H[HF].mean(1)
    n = np.cross(H[HF[:, 1]] - H[HF[:, 0]], H[HF[:, 2]] - H[HF[:, 0]])
    area = np.linalg.norm(n, axis=1) / 2
    n /= 2 * area[:, None] + 1e-12
    up = (c[:, 0] > x_min) & (c[:, 0] < x_max) & (n[:, 2] > 0.98)
    hist, edges = np.histogram(c[up, 2], bins=np.arange(-5, 30, 0.1), weights=area[up])
    zd = edges[np.argmax(hist)] + 0.05
    deck = up & (np.abs(c[:, 2] - zd) < 0.3)
    zd = np.average(c[deck, 2], weights=area[deck])
    # footprint: rasterise the deck triangles on a 0.25 m grid
    g, ox, oy = 0.25, x_min - 1, -15.0
    grid = np.zeros((int(30 / g), int((x_max - x_min + 2) / g)), np.uint8)
    for t in HF[deck]:
        pts = np.round(np.c_[(H[t, 0] - ox) / g, (H[t, 1] - oy) / g]).astype(np.int32)
        cv2.fillConvexPoly(grid, pts, 1)
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    print(f"deck plane z = {zd:.3f} m, footprint {grid.sum() * g * g:.0f} m2")
    V, _ = read_obj(src)                                 # mm
    P = V / 1000.0
    gx = ((P[:, 0] - ox) / g).astype(int)
    gy = ((P[:, 1] - oy) / g).astype(int)
    inside = (gx >= 0) & (gx < grid.shape[1]) & (gy >= 0) & (gy < grid.shape[0])
    inside[inside] = grid[gy[inside], gx[inside]] > 0
    d = np.abs(P[:, 2] - zd)
    w = np.clip((1.6 * tol - d) / (0.6 * tol), 0, 1) * inside
    before = P[w == 1, 2] - zd
    newz = P[:, 2] + w * (zd - P[:, 2])
    print(f"{(w == 1).sum()} vertices snapped, {((w > 0) & (w < 1)).sum()} blended; "
          f"they were off by median {np.median(np.abs(before)) * 1000:.0f} mm, max {np.abs(before).max() * 1000:.0f} mm")
    i = 0
    with open(src) as f, open(dst, "w") as o:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                p[3] = f"{newz[i] * 1000:.2f}"
                o.write(" ".join(p) + "\n")
                i += 1
            else:
                o.write(line)


if __name__ == "__main__":
    main(*sys.argv[1:])
