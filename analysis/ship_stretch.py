"""How does the ship's shape change with a new camera set? (2026-12-24) Matched details measured with the solved cameras (tools_ship_ba.py dense)
against the place the same details have on the run's mesh, in slices along the ship.

usage (PYTHONPATH=.): python analysis/ship_stretch.py <folder of the round> <solve name>"""
import sys
from pathlib import Path

import numpy as np

O, name = Path(sys.argv[1]), sys.argv[2]; z = np.load(O / f"{name}_points.npz"); z = {k: z[k] for k in z.files}; X, sd = z["X"], z["sd"]; key = lambda uv: np.round(uv[:, 0] * 8).astype(np.int64) * (1 << 24) + np.round(uv[:, 1] * 8).astype(np.int64)
by = np.argsort(z["oc"], kind="stable"); oc = z["oc"][by]; L = np.full((len(oc), 3), np.nan)          # the same details on the mesh, with the cameras this round started from
for i in np.unique(oc):
    f = np.load(O / "feat" / f"{i}.npz"); kf = key(f["uv"].astype(np.float64)); o = np.argsort(kf); q = by[np.searchsorted(oc, i):np.searchsorted(oc, i, side="right")]; kq = key(z["ouv"][q].astype(np.float64)); j = np.minimum(np.searchsorted(kf[o], kq), len(o) - 1); hit = kf[o][j] == kq; L[q[hit]] = f["X"][o[j[hit]]]
okL = np.isfinite(L[:, 0]); od = np.flatnonzero(okL)[np.argsort(z["op"][okL], kind="stable")]; cut = np.flatnonzero(np.diff(z["op"][od])) + 1; grp = np.split(od, cut); acc = [[] for _ in range(len(X))]
for g_ in grp:
    acc[z["op"][g_[0]]] = L[g_]
n = np.array([len(a) for a in acc]); m = np.array([np.median(a, 0) if len(a) else [np.nan] * 3 for a in acc]); g = (n >= 3) & (sd.max(1) < 0.12) & (z["scenes"] >= 2); d = X[g] - m[g]; P = m[g]; k = np.linalg.norm(d, axis=1) < 1.0; d, P = d[k], P[k]
print(f"{len(d)} details measured to 12 cm or better in every direction and also on the mesh")
print("moves of the ship's surface from the old model to the new measurements (cm, median), by place along the ship")
for x0 in range(0, 96, 8):
    s = (P[:, 0] >= x0) & (P[:, 0] < x0 + 8)
    if s.sum() >= 8:
        port, st = s & (P[:, 1] > 2), s & (P[:, 1] < -2); v = lambda q: "/".join(f"{100 * a:+5.1f}" for a in np.median(d[q], 0)) if q.sum() >= 5 else "      -       "
        print(f"  x {x0:2d}-{x0 + 8:2d} m ({s.sum():4d}): x/y/z {v(s)}   port {v(port)}   starboard {v(st)}")
w = np.ones(len(d)); a, b = P, P + d
for _ in range(20):
    ma, mb = np.average(a, 0, w), np.average(b, 0, w); A, B = a - ma, b - mb; U, S, Vt = np.linalg.svd((B * w[:, None]).T @ A); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ D @ Vt; s = (S * np.diag(D)).sum() / (w * (A ** 2).sum(1)).sum(); r = B - s * A @ R.T; w = 1 / (1 + (np.linalg.norm(r, axis=1) / 0.10) ** 2) ** 2
rv = np.degrees([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2; c = np.array([48.0, 0, 11]); mv = s * R @ (c - ma) + mb - c
print(f"best rigid move of the whole ship: x {100 * mv[0]:+.1f}, y {100 * mv[1]:+.1f}, z {100 * mv[2]:+.1f} cm at midship, turn {rv[0]:+.2f}/{rv[1]:+.2f}/{rv[2]:+.2f} deg, scale {s:.4f}; what is left (cm, 25/50/75/90 %): " + " / ".join(f"{100 * v:.1f}" for v in np.quantile(np.linalg.norm(r, axis=1), [.25, .5, .75, .9])))
