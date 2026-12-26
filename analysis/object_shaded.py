"""Shaded views of one or more meshes under each other (starboard, port, top, from astern), to compare object runs by eye.

usage (PYTHONPATH=.): python analysis/object_shaded.py <out.jpg> <x0,x1,y0,y1,z0,z1> <px per m> <views: s,p,t,a> label=mesh.obj [...]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools_sil_eval import read_obj  # noqa: E402

# view: right, up, towards the eye (BA frame: x bow, y port, z up)
VIEW = {"s": ((1, 0, 0), (0, 0, 1), (0, -1, 0)), "p": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
        "t": ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "a": ((0, -1, 0), (0, 0, 1), (-1, 0, 0)), "f": ((0, 1, 0), (0, 0, 1), (1, 0, 0))}
NAME = {"s": "starboard side", "p": "port side", "t": "top", "a": "from astern", "f": "from the bow"}


def shade(V, F, box, ppm, view):
    lo, hi = np.array(box[0::2], float), np.array(box[1::2], float)
    c = V[F].mean(1); F = F[((c >= lo) & (c <= hi)).all(1)]
    r, u, e = (np.array(a, float) for a in VIEW[view])
    T = V[F]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(n, axis=1); n = n / np.maximum(A, 1e-12)[:, None]
    k = np.maximum(1, np.ceil(0.5 * A * ppm * ppm * 4)).astype(int); i = np.repeat(np.arange(len(F)), k)       # 4 samples per pixel
    rng = np.random.default_rng(0); a, b = rng.random(len(i)), rng.random(len(i)); f = a + b > 1; a[f], b[f] = 1 - a[f], 1 - b[f]
    P = T[i, 0] + a[:, None] * (T[i, 1] - T[i, 0]) + b[:, None] * (T[i, 2] - T[i, 0])
    q = np.array([lo, hi]); x = P @ r; y = P @ u; z = P @ e
    x0, y1 = min(q @ r), max(q @ u); W, H = int(np.ceil(abs((hi - lo) @ np.abs(r)) * ppm)), int(np.ceil(abs((hi - lo) @ np.abs(u)) * ppm))
    ix, iy = ((x - x0) * ppm).astype(int).clip(0, W - 1), ((y1 - y) * ppm).astype(int).clip(0, H - 1); j = iy * W + ix
    o = np.lexsort((z, j)); j, i = j[o], i[o]; last = np.r_[j[1:] != j[:-1], True]; j, i = j[last], i[last]     # nearest sample per pixel
    im = np.full((H * W, 3), 245, np.uint8); L = np.array(e) * 0.75 + np.array(u) * 0.55 + np.array(r) * 0.35; L /= np.linalg.norm(L)
    front = (n[i] @ e) > 0; s = np.clip(np.abs(n[i] @ L), 0, 1) * 190 + 40
    im[j] = np.where(front[:, None], np.c_[s, s, s], np.c_[s * 0.55, s * 0.55, s]).astype(np.uint8)              # back faces red
    return im.reshape(H, W, 3)


def main():
    out, box, ppm, views = sys.argv[1], [float(v) for v in sys.argv[2].split(",")], float(sys.argv[3]), sys.argv[4].split(",")
    rows = []
    for a in sys.argv[5:]:
        lab, p = a.split("=", 1); V, F = read_obj(p); V, F = np.asarray(V, float), np.asarray(F, int)
        for v in views:
            t = cv2.medianBlur(shade(V, F, box, ppm, v), 3); cv2.putText(t, f"{lab}: {NAME[v]}", (8, 20), 0, 0.55, (0, 0, 200), 1, cv2.LINE_AA); rows.append(t)
    w = max(t.shape[1] for t in rows)
    cv2.imwrite(out, np.vstack([cv2.copyMakeBorder(t, 0, 4, 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(60,) * 3) for t in rows]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
