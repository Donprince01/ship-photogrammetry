"""Is there lens distortion left in the photos? (2026-12-24) Misses of the ship-wide solve per shot against the distance from the picture's centre.

usage (PYTHONPATH=.): python analysis/ship_lens_check.py <tools_ship_ba.py solve>.npz"""
import sys
from collections import defaultdict

import numpy as np

import tools_ship_ba as B

z = np.load(sys.argv[1]); z = {k: z[k] for k in z.files}; names = [str(n) for n in z["names"]]; sc = np.array([B.scene_of(n) for n in names]); k = z["kind"] == 0; ph, pt = z["ph"][k], z["pt"][k]; X = z["X"][pt]; q = np.einsum("nij,nj->ni", z["R"][ph], X - z["C"][ph]); u = z["f"][ph] * q[:, :2] / q[:, 2:] + z["c"][ph]; r = u - z["uv"][k]; e = np.linalg.norm(r, axis=1); g = (e < 3) & (q[:, 2] > 0.3)
wh = z["wh"][ph].astype(float); p = (z["uv"][k] - wh / 2) / (np.hypot(*wh.T) / 2)[:, None]; rr = np.linalg.norm(p, axis=1); rows = []
for s in np.unique(sc):
    m = g & (sc[ph] == s)
    if m.sum() < 400:
        continue
    A = np.zeros((2 * m.sum(), 6)); P, R2 = p[m], (p[m] ** 2).sum(1); A[0::2, 0] = P[:, 0]; A[1::2, 0] = P[:, 1]; A[0::2, 1] = P[:, 0] * R2; A[1::2, 1] = P[:, 1] * R2; A[0::2, 2] = 1; A[1::2, 3] = 1; A[0::2, 4] = -P[:, 1]; A[1::2, 4] = P[:, 0]; A[0::2, 5] = P[:, 0]; A[1::2, 5] = -P[:, 1]; b = r[m].ravel(); x = np.linalg.lstsq(A, b, rcond=None)[0]; x0 = np.linalg.lstsq(A[:, [0, 2, 3, 4, 5]], b, rcond=None)[0]
    rows.append((x[1] * np.quantile(np.sqrt(R2), .98) ** 3, s, len(set(ph[m])), int(m.sum()), np.sqrt(np.mean(b ** 2)), np.sqrt(np.mean((b - A[:, [0, 2, 3, 4, 5]] @ x0) ** 2)), np.sqrt(np.mean((b - A @ x) ** 2)), np.quantile(np.sqrt(R2), .98)))
rows.sort(key=lambda t: -abs(t[0])); print("shot, photos, details | bend at the outer details (px) | miss rms (px): now, with a shift/turn/zoom of the whole shot, with a lens bend as well | how far out the details reach (1 = corner)")
for t in rows[:22]:
    print(f"  {t[1][:46]:46s} {t[2]:3d} {t[3]:6d} | {t[0]:+5.2f} | {t[4]:.2f}  {t[5]:.2f}  {t[6]:.2f} | {t[7]:.2f}")
print(f"{len(rows)} shots; median size of the bend {np.median([abs(t[0]) for t in rows]):.2f} px")
