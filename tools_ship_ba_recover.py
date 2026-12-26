"""Photos that are not in the ship-wide solve (tools_ship_ba.py), or did not fit in it: find their camera again from the measured
details (2026-12-24). SIFT over the whole picture (their ship mask may be wrong), matched against the descriptors of all measured
details; camera from the matches with the focal length searched (a frame of a solved shot starts from its neighbours' focal length),
then refined on all details that fit.

usage (PYTHONPATH=.): python tools_ship_ba_recover.py <folder of the round> <solve name> [--min 40] [--all-weak]  -> <folder>/<name>_recovered.npz/.csv"""
import argparse
import csv
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

import tools_ship_ba as B
from tools_sil_eval import read_cameras


def number(n):
    m = re.search(r"_(\d+)\.jpg$", n); return int(m.group(1)) if m else -1


def database(O, name, per=30000):
    """one descriptor per measured detail and shot (mean over the shot's frames)"""
    z = np.load(O / f"{name}_points.npz"); z = {k: z[k] for k in z.files}; names = [str(n) for n in z["names"]]; sc = np.unique([B.scene_of(n) for n in names], return_inverse=True)[1]; use = (z["sd"].max(1) < 0.8) & (z["inliers"] >= 3)
    key = lambda uv: np.round(uv[:, 0] * 8).astype(np.int64) * (1 << 24) + np.round(uv[:, 1] * 8).astype(np.int64); by = np.argsort(z["oc"], kind="stable"); oc = z["oc"][by]; D, P, S = [], [], []
    for i in np.unique(oc):
        f = np.load(O / "feat" / f"{i}.npz"); d, kf = f["d"], key(f["uv"].astype(np.float64)); o = np.argsort(kf); q = by[np.searchsorted(oc, i):np.searchsorted(oc, i, side="right")]; q = q[use[z["op"][q]]]
        if not len(q):
            continue
        kq = key(z["ouv"][q].astype(np.float64)); j = np.minimum(np.searchsorted(kf[o], kq), len(o) - 1); hit = kf[o][j] == kq; D.append(d[o[j[hit]]]); P.append(z["op"][q[hit]]); S.append(np.full(hit.sum(), sc[i]))
    D, P, S = np.concatenate(D), np.concatenate(P), np.concatenate(S); g, inv = np.unique(P.astype(np.int64) * 1000 + S, return_inverse=True); inv = inv.ravel(); c = np.bincount(inv); o = np.argsort(inv, kind="stable"); M = np.add.reduceat(D[o].astype(np.float32), np.r_[0, np.cumsum(c)[:-1]], axis=0) / c[:, None]; M /= np.linalg.norm(M, axis=1)[:, None]
    return M, (g // 1000).astype(int), z["X"], z["sd"]


def details(n):
    im = cv2.imdecode(np.fromfile(str(B.BA / "dense/images" / n), np.uint8), 0); h, w = im.shape; up = float(np.clip(2800 / w, 0.6, 1.6)); g = cv2.createCLAHE(3.0, (8, 8)).apply(cv2.resize(im, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC if up > 1 else cv2.INTER_AREA))
    kp, d = cv2.SIFT_create(9000, contrastThreshold=0.012, edgeThreshold=14).detectAndCompute(g, None); p = np.array([a.pt for a in kp]) / up + (-.5 + .5 / up) + .5; d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-9)); return p, d.astype(np.float32), (w, h)


def refine(uv, X, sig, R, C, f, c, prior, rounds=25):
    """camera on fixed points: turn, place, focal length (weak prior on the focal length), robust"""
    w0 = np.log(f / prior)
    for it in range(rounds):
        q = (X - C) @ R.T; x, y, z = q.T; r = np.c_[f * x / z + c[0], f * y / z + c[1]] - uv; e = np.linalg.norm(r, axis=1) / sig; s = max(1.0, 6 - it * 0.5); w = 1 / (1 + (e / (2.5 * s)) ** 2) ** 2 / sig ** 2; a, b, F = x / z, y / z, f / z; J = np.zeros((len(X), 2, 7))
        J[:, 0, 0], J[:, 1, 1] = -F, -F; J[:, 0, 2], J[:, 1, 2] = F * a, F * b; J[:, 0, 3], J[:, 1, 3] = F * (-a * y), F * (-z - b * y); J[:, 0, 4], J[:, 1, 4] = F * (z + a * x), F * (b * x); J[:, 0, 5], J[:, 1, 5] = -F * y, F * x; J[:, 0, 6], J[:, 1, 6] = f * a, f * b
        H = np.einsum("nki,n,nkj->ij", J, w, J); g = np.einsum("nki,n,nk->i", J, w, r); H[6, 6] += 1 / 0.05 ** 2; g[6] += np.log(f / prior) / 0.05 ** 2; H += np.diag(np.diag(H)) * 1e-6; d = -np.linalg.solve(H, g)
        E = cv2.Rodrigues(d[3:6])[0]; C = C + R.T @ d[:3]; R = E @ R; u, _, v = np.linalg.svd(R); R = u @ v; f = f * np.exp(np.clip(d[6], -.2, .2))
        if np.abs(d).max() < 1e-7:
            break
    q = (X - C) @ R.T; r = np.c_[f * q[:, 0] / q[:, 2] + c[0], f * q[:, 1] / q[:, 2] + c[1]] - uv; e = np.linalg.norm(r, axis=1); return R, C, f, np.where(q[:, 2] > 0.3, e, 1e3), q[:, 2]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("name"); ap.add_argument("--min", type=int, default=40); ap.add_argument("--only", default="", help="part of the photo name"); o = ap.parse_args(); O = Path(o.folder); t0 = time.time(); B.gentle(); cv2.setNumThreads(4)
    q = np.load(O / f"{o.name}.npz"); names = [str(n) for n in q["names"]]; at = {n: i for i, n in enumerate(names)}; ok, tot = B.fit_counts(q); good = (ok >= 40) & (ok >= 0.35 * tot); ba = {c["name"]: c for c in read_cameras(B.BA)}; todo = [n for n in ba if (n not in at or not good[at[n]]) and o.only in n]
    M, pid, X, sd = database(O, o.name); B.log(f"{len(todo)} photos to place; {len(M)} descriptors of {len(np.unique(pid))} measured details ({time.time() - t0:.0f} s)"); rows, res, Mt = [], {}, torch.from_numpy(M.astype(np.float32)); torch.set_num_threads(6)
    with ThreadPoolExecutor(4) as ex:
        F = dict(zip(todo, ex.map(details, todo)))
    for n in todo:
        p, d, (w, h) = F[n]; td, V, J = torch.from_numpy(d), [], []
        for s in range(0, len(M), 20000):                                                                    # the eight most alike of each part of the list
            v, j = (td @ Mt[s:s + 20000].T).topk(8, dim=1); V.append(v.numpy()); J.append(j.numpy() + s)
        V, J = np.concatenate(V, 1), np.concatenate(J, 1); o_ = np.argsort(-V, 1); V, J = np.take_along_axis(V, o_, 1), np.take_along_axis(J, o_, 1); idx, best = J[:, 0], V[:, 0]; far = np.linalg.norm(X[pid[J]] - X[pid[idx]][:, None], axis=2) > 0.4; second = np.where(far, V, -1).max(1)      # best, and the best one at another place on the ship
        dd, d2 = np.sqrt(np.maximum(2 - 2 * best, 0)), np.sqrt(np.maximum(2 - 2 * second, 0)); k = np.flatnonzero((dd < 0.75) & (dd < 0.88 * d2)); u, P = p[k].astype(np.float64), X[pid[idx[k]]].astype(np.float64); c = ba[n]; pp = np.array([c["cx"], c["cy"]]); sh = [m for m in names if B.scene_of(m) == B.scene_of(n) and m != n and good[at[m]]]; sh.sort(key=lambda m: abs(number(m) - number(n)))
        near = [float(q["f"][at[m]][0]) for m in sh[:4]]; f0 = float(np.median(near)) if near else float(c["fx"]); cand = f0 * (np.exp(np.linspace(-0.12, 0.12, 5)) if near else np.exp(np.linspace(-0.8, 0.8, 13))); top = (0, None)
        for f in cand if len(k) >= 12 else []:
            K = np.array([[f, 0, pp[0]], [0, f, pp[1]], [0, 0, 1.0]]); r_, rv, tv, inl = cv2.solvePnPRansac(P, u, K, None, iterationsCount=3000, reprojectionError=max(4.0, 0.004 * w), confidence=0.9999, flags=cv2.SOLVEPNP_AP3P)
            if r_ and inl is not None and len(inl) > top[0]:
                top = (len(inl), (rv, tv, f, inl.ravel()))
        if top[0] < 12:
            rows.append([n, len(k), top[0], 0, "", "", "", "no"]); continue
        rv, tv, f, inl = top[1]; R = cv2.Rodrigues(rv)[0]; C = -R.T @ tv.ravel(); z = (P - C) @ R[2]; sig = np.hypot(0.9, np.minimum(sd[pid[idx[k]]].max(1), 0.3) * 0.5 * f / np.maximum(z, 1)); g = np.zeros(len(k), bool); g[inl] = True
        R, C, f, e, z = refine(u[g], P[g], sig[g], R, C, f, pp, f0 if near else f); qx = (P - C) @ R.T; e = np.linalg.norm(np.c_[f * qx[:, 0] / qx[:, 2] + pp[0], f * qx[:, 1] / qx[:, 2] + pp[1]] - u, axis=1) / sig; g = (e < 4) & (qx[:, 2] > 0.3)
        if g.sum() >= 12:
            R, C, f, _, _ = refine(u[g], P[g], sig[g], R, C, f, pp, f0 if near else f); qx = (P - C) @ R.T; px = np.linalg.norm(np.c_[f * qx[:, 0] / qx[:, 2] + pp[0], f * qx[:, 1] / qx[:, 2] + pp[1]] - u, axis=1); g = (px / sig < 3) & (qx[:, 2] > 0.3)
        a = np.concatenate([P[g].min(0), P[g].max(0)]) if g.any() else np.zeros(6); cm = 100 * float(np.median(px[g] * qx[g, 2] / f)) if g.any() else 0; yes = g.sum() >= o.min; C0 = -c["R"].T @ c["t"]
        rows.append([n, len(k), top[0], int(g.sum()), f"{cm:.1f}", f"{np.linalg.norm(C - C0):.1f}", f"{100 * (f / c['fx'] - 1):+.0f}", "yes" if yes else "no"])
        if yes:
            res[n] = (R, C, [f, f], pp, (w, h))
    csv.writer(open(O / f"{o.name}_recovered.csv", "w", newline="", encoding="utf-8")).writerows([["photo", "matches", "ransac", "fit", "miss_cm", "moved_m", "focal_change_pct", "placed"]] + rows)
    np.savez(O / f"{o.name}_recovered.npz", names=np.array(list(res)), R=np.array([v[0] for v in res.values()]), C=np.array([v[1] for v in res.values()]), f=np.array([v[2] for v in res.values()]), c=np.array([v[3] for v in res.values()]), wh=np.array([v[4] for v in res.values()]))
    for r in rows:
        print(f"{r[0][:52]:52s} matches {r[1]:4d}  first fit {r[2]:4d}  fit {r[3]:4d}  miss {r[4]:>5s} cm  camera moved {r[5]:>6s} m  focal {r[6]:>4s} %  {r[7]}")
    B.log(f"{len(res)} of {len(todo)} photos placed ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
