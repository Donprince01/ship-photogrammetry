"""RealityScan's own matched details as a point set of ours (25 Dec 2026): its COLMAP export (made with our cameras locked) -> ship-points/<out>/points.npz.
Every point is worked out again from its photos with our cameras (robust, 0.7 px + 2.5 cm of camera error), so sd and err mean the same as in the other sets.
  python tools_ship_points_rs.py <folder with images.txt and points3D.txt> <out>"""
import sys, time
from pathlib import Path

import numpy as np

import tools_ship_points as SP

src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); SP.init(out); G = SP.G; ix = {n: i for i, n in enumerate(G["names"])}; OC, UV, ID, t0 = [], [], [], time.time(); L = [l for l in open(src / "images.txt", encoding="utf-8") if not l.startswith("#")]
for a, b in zip(L[::2], L[1::2]):
    n = a.split(" ", 9)[9].strip(); n = n.replace("\\", "/").split("/")[-1]
    if n not in ix: print("unknown photo", n); continue
    v = np.array(b.split(), float).reshape(-1, 3)
    if len(v): OC.append(np.full(len(v), ix[n])); UV.append(v[:, :2]); ID.append(v[:, 2].astype(np.int64))
oc, uv, pid = np.concatenate(OC), np.concatenate(UV), np.concatenate(ID); k = pid >= 0; oc, uv, pid = oc[k], uv[k], pid[k]; ids, op = np.unique(pid, return_inverse=True); n = len(ids); wh = G["wh"][oc]; print(f"{n} points, {len(op)} observations in {len(OC)} photos; pixels outside their photo: {((uv < -1) | (uv > wh + 1)).any(1).sum()}")
r = np.random.default_rng(0); s = np.isin(op, r.choice(n, min(n, 15000), replace=False)); u, q = np.unique(op[s], return_inverse=True); best = None
for d in (-.5, 0, .5): e = SP.solve_points(q, oc[s], uv[s] + d, len(u), cam_cm=.5)[2]; print(f"   pixel shift {d:+.1f}: error {np.median(e):.3f} px (median)"); best = min(best or (9e9, 0), (float(np.median(e)), d))
uv = uv + best[1]; X, sd, err, k_in = SP.solve_points(op, oc, uv, n); col = np.zeros((n, 3), np.uint8); idx = np.searchsorted(ids, [int(l.split(" ", 1)[0]) for l in open(src / "points3D.txt", encoding="utf-8") if l[0] != "#"]); rgb = np.array([l.split(" ", 7)[4:7] for l in open(src / "points3D.txt", encoding="utf-8") if l[0] != "#"], int); ok = (idx < n); col[idx[ok]] = rgb[ok][:, ::-1]
o, c, w = op[k_in], oc[k_in], uv[k_in]; n_ph = np.bincount(o, minlength=n); p2 = np.unique(np.c_[o, np.unique(G["sc"], return_inverse=True)[1][c]], axis=0); n_sc = np.bincount(p2[:, 0], minlength=n)
keep = (n_ph >= 2) & np.isfinite(X).all(1) & (sd.max(1) < .5) & (X[:, 0] > -5) & (X[:, 0] < 100) & (abs(X[:, 1]) < 12) & (X[:, 2] > 3) & (X[:, 2] < 45); new = np.cumsum(keep) - 1; j = keep[o]
np.savez(out / "points.npz", X=X[keep], sd=sd[keep], n_ph=n_ph[keep], n_sc=n_sc[keep], err=err[keep], col=col[keep], op=new[o[j]], oc=c[j], ouv=w[j].astype(np.float32), names=np.array(G["names"])); S = sd[keep].max(1)
print(f"kept {keep.sum()} ({time.time() - t0:.0f} s): error {np.median(err[keep]):.2f} px, photos per point {np.median(n_ph[keep]):.0f}, two shots or more {(n_sc[keep] >= 2).sum()}, better than 5 / 7 cm {(S < .05).sum()} / {(S < .07).sum()}, of these from two shots {((S < .07) & (n_sc[keep] >= 2)).sum()}")
Z = np.load("work-rs-data2/ship-points/p7/points.npz"); Y = Z["X"][Z["sd"].max(1) < .07]
for name, b in [*SP.RECESS.items(), *SP.AREAS.items()]:
    b = np.array(b, float).reshape(3, 2); f = lambda P: ((P >= b[:, 0]) & (P <= b[:, 1])).all(1); print(f"   {name:13s} new {f(X[keep]).sum():6d}, good to 7 cm {(f(X[keep]) & (S < .07)).sum():6d}   (we had {f(Y).sum()} good ones)")
