"""Replace a flat deck in a photo mesh by the hull's deck outline, and drop spikes.

    python tools_replace_deck.py <in_m.obj> <out_m.obj> <x_min_m> <x_max_m> [band_m] [grid_m]

in_m.obj: photo mesh in metres, Rhino frame (geometry only is used).
Deck plane and outline from the hull (tools_deck_ortho.deck_plane). Photo faces
whose centre lies inside the outline and within band_m (default 2.0) of the plane
are removed, then a grid surface (grid_m, default 0.25 m) filling the outline is
added on the plane. Spikes are dropped outside the deck only: faces with an edge
over 2.5 m, or whose centre lies more than 0.3 m outside the hull's half-breadth
(9.5 m) or beyond x 3.6..100.5. Writes geometry only (v / f); texture it afterwards
(RealityScan -importModel, see tools_rs_retexture.py).
"""
import sys

import cv2
import numpy as np

from tools_deck_ortho import deck_plane
from tools_icp import read_obj


def main(src, dst, x_min, x_max, band=2.0, grid=0.25):
    x_min, x_max, band, g = float(x_min), float(x_max), float(band), float(grid)
    zd, H, tris = deck_plane(x_min, x_max)
    lo = H[tris].reshape(-1, 3).min(0) - g
    hi = H[tris].reshape(-1, 3).max(0) + g
    nx, ny = int((hi[0] - lo[0]) / g) + 2, int((hi[1] - lo[1]) / g) + 2
    m = np.zeros((ny, nx), np.uint8)
    for t in tris:
        cv2.fillConvexPoly(m, np.round(np.c_[(H[t, 0] - lo[0]) / g, (H[t, 1] - lo[1]) / g]).astype(np.int32), 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    def inside(P):
        i = ((P[:, 0] - lo[0]) / g).astype(int)
        j = ((P[:, 1] - lo[1]) / g).astype(int)
        ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        r = np.zeros(len(P), bool)
        r[ok] = m[j[ok], i[ok]] > 0
        return r

    V, F = read_obj(src)
    C = V[F].mean(1)
    E = np.max([np.linalg.norm(V[F[:, a]] - V[F[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    on_deck = inside(C) & (np.abs(C[:, 2] - zd) < band)
    spike = (E > 2.5) | (np.abs(C[:, 1]) > 9.8) | (C[:, 0] < 3.6) | (C[:, 0] > 100.5)
    keep = ~on_deck & ~(spike & ~inside(C))
    print(f"deck z {zd:.3f} m: removed {on_deck.sum()} faces on the deck, {(spike & ~inside(C) & ~on_deck).sum()} spikes")
    F = F[keep]
    used = np.unique(F)
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    Vk, Fk = V[used], remap[F]
    # deck grid: vertex per grid corner, two triangles per cell inside the outline
    vid = -np.ones((ny + 1, nx + 1), int)
    gv, gf = [], []
    for j in range(ny):
        for i in range(nx):
            if not m[j, i]:
                continue
            k = []
            for (a, b) in ((j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)):
                if vid[a, b] < 0:
                    vid[a, b] = len(Vk) + len(gv)
                    gv.append((lo[0] + b * g, lo[1] + a * g, zd))
                k.append(vid[a, b])
            gf += [(k[0], k[1], k[2]), (k[0], k[2], k[3])]
    Vo = np.vstack([Vk, np.array(gv)])
    Fo = np.vstack([Fk, np.array(gf)])
    with open(dst, "w") as f:
        f.write("".join(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in Vo))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in Fo))
    print(f"deck grid {len(gf)} triangles ({m.sum() * g * g:.0f} m2); out {len(Fo)} faces -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:])
