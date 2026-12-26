"""Where does the crane (solved on its own, align4) sit when the same details are measured with a ship-wide camera set? (2026-12-24)

usage (PYTHONPATH=.): python analysis/crane_vs_ship_cameras.py <tools_ship_ba.py solve>.npz [align name, default align4]"""
import json
import sys
from pathlib import Path

import numpy as np

q = np.load(sys.argv[1]); al = sys.argv[2] if len(sys.argv) > 2 else "align4"; D = Path("work-rs-data2/objects/dreggen"); t = np.load(D / f"{al}_tracks.npz", allow_pickle=True); at = {str(n): i for i, n in enumerate(q["names"])}
m = np.load(D / "tracks_matches.npz"); nm = [str(n) for n in m["names"]]; ph = np.searchsorted(m["start"], t["feature"], side="right") - 1; pt, uv, X0 = t["point"], m["uv"][t["feature"]].astype(float), t["X"]; N = len(X0)   # tracks_matches belongs to the last solve
k = np.array([nm[i] in at for i in ph]); ci = np.array([at.get(n, -1) for n in nm])[ph[k]]; pt, uv = pt[k], uv[k]


def tri(R, C, f, c, X):
    ray = np.c_[(uv - c) / f, np.ones(len(uv))]; d = np.einsum("nji,nj->ni", R, ray); d /= np.linalg.norm(d, axis=1)[:, None]; P = np.eye(3)[None] - np.einsum("ni,nj->nij", d, d)
    for _ in range(10):
        z = np.einsum("ni,ni->n", X[pt] - C, d); m = np.maximum(z, 1) / f[:, 0]; e = np.linalg.norm(np.einsum("nij,nj->ni", P, X[pt] - C), axis=1) / m; w = 1 / (1 + (e / 3) ** 2) ** 2 / m ** 2
        A = np.stack([np.bincount(pt, v, N) for v in (P * w[:, None, None]).reshape(-1, 9).T], 1).reshape(N, 3, 3) + np.eye(3) * 1e-3; b = np.stack([np.bincount(pt, v, N) for v in (np.einsum("nij,nj->ni", P, C) * w[:, None]).T], 1) + 1e-3 * X; X = np.linalg.solve(A, b[..., None])[..., 0]
    e = np.linalg.norm(np.einsum("nij,nj->ni", P, X[pt] - C), axis=1); sd = np.sqrt(np.linalg.eigvalsh(np.linalg.inv(A))[:, -1]); return X, e, sd


X, e, sd = tri(q["R"][ci], q["C"][ci], q["f"][ci], q["c"][ci], X0.copy()); n = np.bincount(pt, minlength=N); med = lambda v: " / ".join(f"{100 * x:.1f}" for x in np.quantile(v, [.25, .5, .75, .9])); g = (n >= 4) & (sd < 0.06)
print(f"{N} crane details, {k.sum()} places in {len(set(ci))} photos; miss with the ship cameras 25/50/75/90 %: {med(e)} cm")
a, b = X0[g], X[g]; w = np.ones(len(a))                                                    # robust similarity: ship = s R crane + t
for _ in range(15):
    ma, mb = np.average(a, 0, w), np.average(b, 0, w); A, B = a - ma, b - mb; U, S, Vt = np.linalg.svd((B * w[:, None]).T @ A); R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt; s = (S * [1, 1, np.sign(np.linalg.det(U @ Vt))]).sum() / (w * (A ** 2).sum(1)).sum(); r = np.linalg.norm(B - s * A @ R.T, axis=1); w = 1 / (1 + (r / 0.04) ** 2) ** 2
c = np.array([27.0, -7.8, 11.5]); mv = s * R @ (c - ma) + mb - c; rv = np.degrees([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
print(f"{g.sum()} well measured in both: the crane moves by x {100 * mv[0]:+.1f}, y {100 * mv[1]:+.1f}, z {100 * mv[2]:+.1f} cm, turns {rv[0]:+.2f} / {rv[1]:+.2f} / {rv[2]:+.2f} deg about x / y / z, scale {s:.4f}; left over 25/50/75/90 %: {med(r)} cm")
json.dump(dict(s=float(s), R=R.tolist(), t=(mb - s * R @ ma).tolist(), move_cm=(100 * mv).tolist(), align=al, cameras=sys.argv[1]), open(D / f"{al}_to_ship.json", "w"), indent=1)
