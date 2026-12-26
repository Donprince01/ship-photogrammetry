"""Check a textured photo mesh's helideck: flatness and a top-down texture render.

    python tools_deck_check.py <piece.obj (m, Rhino frame)> <diffuse.png> <out.png>

Faces whose vertices all lie inside the hull's deck footprint (x 70..100) and within
1.5 m of the hull deck plane are taken as the deck. Prints the height of the mesh
over the plane: median and spread, port vs starboard, aft vs forward. Renders those
faces straight from above at 0.02 m pixels (same frame as tools_deck_ortho.py), with
the hull's centreline drawn in red for reference.
"""
import sys

import cv2
import numpy as np

from tools_deck_ortho import deck_plane

PX = 0.02


def read_textured(path):
    V, T, F = [], [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                V.append(list(map(float, line.split()[1:4])))
            elif line.startswith("vt "):
                T.append(list(map(float, line.split()[1:3])))
            elif line.startswith("f "):
                p = [q.split("/") for q in line.split()[1:4]]
                F.append([int(q[0]) - 1 for q in p] + [int(q[1]) - 1 for q in p])
    return np.array(V), np.array(T), np.array(F)


def main(obj, tex, out):
    zd, H, tris = deck_plane(70, 100)
    lo, hi = H[tris].reshape(-1, 3).min(0), H[tris].reshape(-1, 3).max(0)
    V, T, F = read_textured(obj)
    P = V[F[:, :3]]
    sel = ((P[:, :, 0] > lo[0]) & (P[:, :, 0] < hi[0]) & (np.abs(P[:, :, 1]) < hi[1] - 0.5)
           & (np.abs(P[:, :, 2] - zd) < 1.5)).all(1)
    D = F[sel]
    C = V[D[:, :3]].mean(1)
    dz = C[:, 2] - zd
    print(f"deck faces {sel.sum()}: height over hull deck plane median {np.median(dz) * 1000:+.0f} mm, "
          f"spread (IQR) {np.subtract(*np.percentile(dz, [75, 25])) * 1000:.0f} mm")
    for name, m in (("port (y>2)", C[:, 1] > 2), ("stbd (y<-2)", C[:, 1] < -2),
                    ("aft x<80", C[:, 0] < 80), ("fwd x>88", C[:, 0] > 88)):
        print(f"  {name:12s} median {np.median(dz[m]) * 1000:+.0f} mm ({m.sum()} faces)")
    img = cv2.imread(tex)
    th, tw = img.shape[:2]
    w, h = int((hi[0] - lo[0]) / PX) + 1, int((2 * hi[1]) / PX) + 1
    top = np.full((h, w, 3), 128, np.uint8)
    for f in D[np.argsort(V[D[:, :3]].mean(1)[:, 2])]:
        dst = np.c_[(V[f[:3], 0] - lo[0]) / PX, (hi[1] - V[f[:3], 1]) / PX].astype(np.float32)
        src = np.c_[T[f[3:], 0] * tw, (1 - T[f[3:], 1]) * th].astype(np.float32)
        x0, y0 = np.floor(dst.min(0)).astype(int)
        x1, y1 = np.ceil(dst.max(0)).astype(int) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 <= x0 or y1 <= y0:
            continue
        M = cv2.getAffineTransform(src, (dst - [x0, y0]).astype(np.float32))
        patch = cv2.warpAffine(img, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(m, np.round(dst - [x0, y0]).astype(np.int32), 1)
        top[y0:y1, x0:x1][m > 0] = patch[m > 0]
    yc = int(round(hi[1] / PX))
    cv2.line(top, (0, yc), (w - 1, yc), (0, 0, 255), 1)
    cv2.imwrite(out, top)
    print("->", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
