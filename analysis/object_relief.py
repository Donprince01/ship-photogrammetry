"""Relief maps of an object's sides: how far the outermost surface lies outside (red) or inside (blue) a measured plane.
Shows which plates are really flat before they are straightened (tools_shipsdf_object.py mesh, "flats" in object.json).

usage (PYTHONPATH=.): python analysis/object_relief.py <out.jpg> <s|p|t> <plane value> <a0,a1,b0,b1> <px per m> <scale cm> label=mesh.obj [...]
   s/p: starboard / port face at y = value over x, z;  t: top face at z = value over x, y"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools_sil_eval import read_obj  # noqa: E402

out, side, val = sys.argv[1], sys.argv[2], float(sys.argv[3]); a0, a1, b0, b1 = (float(v) for v in sys.argv[4].split(",")); ppm, sc = float(sys.argv[5]), float(sys.argv[6]); W, H = int((a1 - a0) * ppm), int((b1 - b0) * ppm); rows = []
for t in sys.argv[7:]:
    k, f = t.split("=", 1); V, F = read_obj(f, yup=False); V = np.asarray(V, float); ax = (0, 2) if side in "sp" else (0, 1); d = {"s": -(V[:, 1] - val), "p": V[:, 1] - val, "t": V[:, 2] - val}[side]
    c = V[F].mean(1); m = (c[:, ax[0]] > a0) & (c[:, ax[0]] < a1) & (c[:, ax[1]] > b0) & (c[:, ax[1]] < b1) & (np.abs(d[F].mean(1)) < 0.6); T = V[F[m]]; D = d[F[m]]; ar = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2; n = np.maximum(1, np.ceil(ar * ppm * ppm * 4)).astype(int); i = np.repeat(np.arange(len(T)), n); r = np.random.default_rng(0).random((len(i), 2)); s = r.sum(1) > 1; r[s] = 1 - r[s]; w = np.c_[1 - r.sum(1), r]
    P = np.einsum("nk,nkj->nj", w, T[i]); q = (w * D[i]).sum(1); u = ((P[:, ax[0]] - a0) * ppm).astype(int).clip(0, W - 1); v = ((b1 - P[:, ax[1]]) * ppm).astype(int).clip(0, H - 1); Z = np.full(H * W, -9.0); np.maximum.at(Z, v * W + u, q); Z = Z.reshape(H, W); ok = Z > -8; x = np.clip(Z * 100 / sc, -1, 1); im = np.full((H, W, 3), 60, np.uint8)
    im[ok] = np.stack([255 * (1 - np.maximum(x, 0)), 255 * (1 - np.abs(x)), 255 * (1 + np.minimum(x, 0))], -1)[ok].astype(np.uint8)
    for g in range(int(np.ceil(a0)), int(a1) + 1): cv2.line(im, (int((g - a0) * ppm), H - 8), (int((g - a0) * ppm), H - 1), (0, 0, 0), 1); cv2.putText(im, str(g), (int((g - a0) * ppm) + 2, H - 2), 0, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    for g in np.arange(np.ceil(b0 * 2) / 2, b1, 0.5): cv2.line(im, (0, int((b1 - g) * ppm)), (7, int((b1 - g) * ppm)), (0, 0, 0), 1); cv2.putText(im, f"{g:.1f}", (9, int((b1 - g) * ppm) + 4), 0, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(im, f"{k}: {'starboard' if side == 's' else 'port' if side == 'p' else 'top'} face against {val:.3f}; red = {sc:.0f} cm outside, blue = {sc:.0f} cm inside", (60, 14), 0, 0.45, (0, 0, 0), 1, cv2.LINE_AA); rows += [im, np.full((5, W, 3), 0, np.uint8)]
cv2.imwrite(out, np.vstack(rows), [1, 90]); print(out, np.vstack(rows).shape)
