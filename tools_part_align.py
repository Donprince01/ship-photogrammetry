"""Small camera corrections that hold at one part of the ship (a crane, a davit, a boat), from its own matched points (25 Dec 2026).

The ship-wide solve leaves a few centimetres at any one place. For a part of 5-10 m that is a lot, so before a part is reconstructed
on its own every photo gets a small correction that is only meant for that part: shift (2, metres at the part), roll, zoom and orbit about the
part (2), solved together with the part's points (tools_ship_points.py) in one bundle adjustment with the ship's cameras as priors.

usage (PYTHONPATH=.): python tools_part_align.py <object folder name> --box x0,x1,y0,y1,z0,z1 [--points work-rs-data2/ship-points/p5] [--out align_p] [--drop a,b]
writes work-rs-data2/objects/<object>/<out>.json (as tools_object_align.py: for M.cameras(run, align=...)) and <out>_points.npz"""
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np

import tools_ship_points as SP

SIG = np.array([.05, .05, .003, .004, .003, .003])          # how far a photo may be off: m, m, rad, share, rad, rad


class Solve:
    def __init__(s, cams, X0, op, oc, uv, X):
        s.R0 = np.array([c["R"] for c in cams]); s.C0 = np.array([-c["R"].T @ c["t"] for c in cams]); s.f0 = np.array([[c["fx"], c["fy"]] for c in cams]); s.c = np.array([[c["cx"], c["cy"]] for c in cams]); s.X0 = X0; s.d = np.linalg.norm(s.C0 - X0, axis=1); s.op, s.oc, s.uv, s.X, s.P = op, oc, uv, X.copy(), np.zeros((len(cams), 6)); s.pxm = s.f0[:, 0] / s.d; s.sig = np.maximum(.8, .012 * s.pxm)          # px: matching noise, or 1.2 cm on the part in very close photos

    def cam(s, P):
        n = len(P); ro = np.array([cv2.Rodrigues(a * r[0] + b * r[1])[0] for a, b, r in zip(P[:, 4], P[:, 5], s.R0)]); C = s.X0 + np.einsum("nij,nj->ni", ro, s.C0 - s.X0); R = np.einsum("nij,nkj->nik", s.R0, ro)
        look = np.einsum("nij,nj->ni", R, s.X0 - C); look /= np.linalg.norm(look, axis=1, keepdims=True); dr = np.array([cv2.Rodrigues(np.array([-b / d, a / d, 0.0]) + r * l)[0] for (a, b, r), d, l in zip(P[:, :3], s.d, look)]); return np.einsum("nij,njk->nik", dr, R), C, s.f0 * np.exp(P[:, 3:4])

    def proj(s, P, X, op, oc):
        R, C, f = s.cam(P); Y = np.einsum("nij,nj->ni", R[oc], X[op] - C[oc]); return f[oc] * Y[:, :2] / Y[:, 2:3] + s.c[oc], R, f, Y

    def step(s, lam=1e-3, free=True):
        op, oc = s.op, s.oc; p, R, f, Y = s.proj(s.P, s.X, op, oc); r = (p - s.uv) / s.sig[oc, None]; w = 1 / (1 + (r ** 2).sum(1) / 9); J = np.zeros((len(op), 2, 3)); fz = f[oc] / Y[:, 2:3]; J[:, 0, 0], J[:, 1, 1] = fz[:, 0], fz[:, 1]; J[:, 0, 2], J[:, 1, 2] = -fz[:, 0] * Y[:, 0] / Y[:, 2], -fz[:, 1] * Y[:, 1] / Y[:, 2]; J = J @ R[oc] / s.sig[oc, None, None]; n, m = len(s.X), len(s.P)
        Hp = np.zeros((n, 3, 3)); np.add.at(Hp, op, np.einsum("nki,nkj,n->nij", J, J, w)); gp = np.zeros((n, 3)); np.add.at(gp, op, np.einsum("nki,nk,n->ni", J, r, w)); Hp += np.eye(3) * (1 / .5 ** 2 + lam * np.trace(Hp, axis1=1, axis2=2)[:, None, None]); Hi = np.linalg.inv(Hp)
        if free:
            A = np.zeros((len(op), 2, 6)); h = np.array([.002, .002, 1e-4, 1e-4, 1e-4, 1e-4])
            for k in range(6): q = s.P.copy(); q[:, k] += h[k]; A[:, :, k] = (s.proj(q, s.X, op, oc)[0] - p) / h[k] / s.sig[oc, None]
            Hc = np.zeros((m, 6, 6)); np.add.at(Hc, oc, np.einsum("nki,nkj,n->nij", A, A, w)); gc = np.zeros((m, 6)); np.add.at(gc, oc, np.einsum("nki,nk,n->ni", A, r, w)); Hc += np.diag(1 / SIG ** 2); gc += s.P / SIG ** 2; W = np.einsum("nki,nkj,n->nij", A, J, w)
            S = np.zeros((m * 6, m * 6)); i6 = np.arange(m)[:, None] * 6 + np.arange(6); S[i6[:, :, None], i6[:, None, :]] = Hc * (1 + lam * np.eye(6)); g = gc.copy(); o = np.argsort(op, kind="stable"); st = np.searchsorted(op[o], np.arange(n + 1)); WH = np.einsum("nij,njk->nik", W, Hi[op]); np.add.at(g, oc, -np.einsum("nij,nj->ni", WH, gp[op]))
            for a in range(n):
                k = o[st[a]:st[a + 1]]
                if len(k): B = -np.einsum("aij,bkj->abik", WH[k], W[k]); q = i6[oc[k]].reshape(-1); S[q[:, None], q[None]] += B.transpose(0, 2, 1, 3).reshape(6 * len(k), 6 * len(k))
            dc = -np.linalg.solve(S, g.reshape(-1)).reshape(m, 6); back = np.zeros((n, 3)); np.add.at(back, op, np.einsum("nij,ni->nj", W, dc[oc])); s.P += dc
        else: back = 0
        dX = -np.einsum("nij,nj->ni", Hi, gp + back); s.X += np.clip(dX, -.3, .3); s.Hi = Hi; return float((np.log1p((r ** 2).sum(1) / 9) * 9).sum()), r, w


def robust_points(s, op, oc, uv, X, P, its=8):
    q = Solve.__new__(Solve); q.__dict__.update(s.__dict__); q.op, q.oc, q.uv, q.X, q.P = op, oc, uv, X.copy(), P.copy()
    for _ in range(its): q.step(free=False)
    return q.X


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("object"); ap.add_argument("--box", required=True); ap.add_argument("--points", default="work-rs-data2/ship-points/p5"); ap.add_argument("--out", default="align_p"); ap.add_argument("--drop", default=""); ap.add_argument("--iters", type=int, default=18); ap.add_argument("--least", type=int, default=10); o = ap.parse_args(); t0 = time.time()
    b = np.array([float(v) for v in o.box.split(",")]).reshape(3, 2); z = np.load(Path(o.points) / "points.npz"); X, sd, op, oc, uv = z["X"], z["sd"].max(1), z["op"], z["oc"], z["ouv"].astype(np.float64); cams = SP.cameras(); names = [c["name"] for c in cams]; assert names == [str(n) for n in z["names"]]; bad = np.array([any(n.startswith(q) for q in o.drop.split(",") if q) for n in names])
    ok = ((X >= b[:, 0]) & (X <= b[:, 1])).all(1) & (sd < .25); k = ok[op] & ~bad[oc]; op, oc, uv = op[k], oc[k], uv[k]
    for _ in range(4): n = np.bincount(oc, minlength=len(cams)); k = n[oc] >= o.least; op, oc, uv = op[k], oc[k], uv[k]; n = np.bincount(op, minlength=len(X)); k = n[op] >= 3; op, oc, uv = op[k], oc[k], uv[k]
    pu, op = np.unique(op, return_inverse=True); cu, oc = np.unique(oc, return_inverse=True); C = [cams[i] for i in cu]; nm = [names[i] for i in cu]; X = X[pu]; X0 = np.median(X, 0); sc = np.array([SP.scene_of(n) for n in nm]); print(f"{o.object}: {len(X)} points, {len(op)} observations in {len(C)} photos of {len(set(sc))} shots")
    test = np.random.default_rng(0).random(len(op)) < .08; n = np.bincount(op[~test], minlength=len(X)); test &= n[op] >= 3; s = Solve(C, X0, op[~test], oc[~test], uv[~test], X); s.X = robust_points(s, s.op, s.oc, s.uv, s.X, s.P); X_before = s.X.copy()

    def miss(P, X): p = s.proj(P, X, op[test], oc[test])[0]; e = 100 * np.linalg.norm(p - uv[test], axis=1) / s.pxm[oc[test]]; return np.round(np.percentile(e, [50, 75, 90]), 1)

    def halves(P):
        us = np.unique(sc); g = np.random.default_rng(1).permutation(len(us)) % 2; h = g[np.searchsorted(us, sc)][oc]; out = []
        for q in (0, 1): k = h == q; out.append((np.bincount(op[k], minlength=len(X)), robust_points(s, op[k], oc[k], uv[k], s.X, P)))
        k = (out[0][0] >= 4) & (out[1][0] >= 4); d = 100 * np.linalg.norm(out[0][1] - out[1][1], axis=1)[k]; return (np.round(np.percentile(d, [50, 75, 90]), 1), int(k.sum())) if k.sum() > 10 else (None, int(k.sum()))
    print(f"   before: held-back observations miss by {miss(s.P, s.X)} cm (50/75/90 %); two halves of the shots, points apart {halves(s.P)}", flush=True)
    for it in range(o.iters): c, r, w = s.step(lam=1e-3 if it < 6 else 1e-5)
    print(f"   after:  held-back observations miss by {miss(s.P, s.X)} cm; two halves {halves(s.P)}; corrections (median |.|): shift {100 * np.median(np.abs(s.P[:, :2])):.1f} cm, roll {np.degrees(np.median(np.abs(s.P[:, 2]))):.2f} deg, zoom {100 * np.median(np.abs(s.P[:, 3])):.2f} %, orbit {np.degrees(np.median(np.abs(s.P[:, 4:]))):.2f} deg; points moved {100 * np.median(np.linalg.norm(s.X - X_before, axis=1)):.1f} cm, on average {np.round(100 * (s.X - X_before).mean(0), 1)} cm")
    R, Cc, f = s.cam(s.P); e = np.linalg.norm(r, axis=1) * s.sig[s.oc] / s.pxm[s.oc]; d = Path("work-rs-data2/objects") / o.object; d.mkdir(parents=True, exist_ok=True); J = dict(centre=X0.tolist(), box=b.reshape(-1).tolist(), cams={})
    for i, n in enumerate(nm): k = s.oc == i; J["cams"][n] = dict(R=R[i].tolist(), C=Cc[i].tolist(), zoom=float(f[i, 0] / s.f0[i, 0]), after_m=float(np.median(e[k])), shift_m=float(np.hypot(*s.P[i, :2])), tracks=int(k.sum()), p=s.P[i].tolist())
    a = np.array([v["after_m"] for v in J["cams"].values()]); g = np.bincount(s.op, minlength=len(X)); inl = np.bincount(s.op, w > .5, minlength=len(X)); su = np.sqrt(np.maximum(np.einsum("nii->ni", s.Hi), 0)); json.dump(J, open(d / f"{o.out}.json", "w")); np.savez(d / f"{o.out}_points.npz", X=s.X, sd=su, views=g, inliers=inl.astype(int), rgb=z["col"][pu][:, ::-1], op=s.op, oc=s.oc, ouv=s.uv, names=np.array(nm))
    print(f"   per photo median miss 50/90 %: {np.round(100 * np.percentile(a, [50, 90]), 1)} cm; wrote {d / o.out}.json ({time.time() - t0:.0f} s)")


if __name__ == "__main__": main()
