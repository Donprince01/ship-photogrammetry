"""Tie the photos of an object together along its whole length with matched image details (2026-12-24).

tools_object_align.py corrects each photo from the painted lettering only: exact there, 3-5 cm off at the ends of the crane. Here
details (SIFT) inside the object's masks are matched between photos from similar directions, chained to tracks, and all cameras and
track points are solved together (bundle adjustment), with the lettering, its ties and the camera priors of the first step kept.

usage (PYTHONPATH=.):
  python tools_object_tracks.py match <object> [--align align.json] [--drop drop_v3.txt]     -> <object>/tracks_matches.npz
  python tools_object_tracks.py solve <object> [--out align2] [--test 0.15] [--faces stbd,port] [--no-clicks] [--hold ...]
        -> <out>.json (as align.json, for M.cameras(run, align=...)), <out>.csv and <out>_tracks.npz (the points: X, sd, colour, photos)
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import tools_object_align as A
import tools_object_masks as M
import tools_object_track as K

T0 = time.time()


def log(s):
    print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)


def load(o):
    d, ob = M.load_object(o.object); al = json.load(open(d / o.align)); X0 = np.array(al["centre"])
    drop = {l.split("#")[0].strip() for l in open(d / o.drop, encoding="utf-8")} if o.drop and (d / o.drop).is_file() else set()
    return d, ob, al, X0, {c["name"]: c for c in M.cameras(K.RUN, align=d / o.align)[0] if c["name"] not in drop}


def add_at(out, idx, val):
    """np.add.at(out, idx, val) for the first axis, by bincount (many times faster)"""
    n = len(out); idx = np.asarray(idx).ravel(); v = np.asarray(val).reshape(len(idx), -1); o = out.reshape(n, -1)
    for c in range(v.shape[1]):
        o[:, c] += np.bincount(idx, v[:, c], n)


def rays(c, uv):
    r = np.c_[(uv[:, 0] - c["cx"]) / c["fx"], (uv[:, 1] - c["cy"]) / c["fy"], np.ones(len(uv))] @ K.matrix(c); return r / np.linalg.norm(r, axis=1, keepdims=True)


def match(o):
    cv2.setNumThreads(2); d, ob, al, X0, cams = load(o); box = M.box_corners(np.array(ob["box"])); names = sorted(cams); lo, hi = np.array(ob["box"][0::2]) - .3, np.array(ob["box"][1::2]) + .3
    az = np.array([np.degrees(np.arctan2(cams[n]["C"][0] - X0[0], -(cams[n]["C"][1] - X0[1]))) for n in names]); px = np.array([cams[n]["fx"] / np.linalg.norm(cams[n]["C"] - X0) for n in names])

    def one(n):
        f = K.Frame(cams[n], box, 0.3)
        if not f.ok:
            return None
        f_ = d / o.masks / (n + ".png"); m = cv2.imread(str(f_), 0) if f_.is_file() else None
        if m is None:                                                                   # no mask yet: everything in front of or behind the object's own space
            c = cams[n]; m = np.zeros((c["h"], c["w"]), np.uint8)
            for sh in ob["env"]:
                q, z_ = K.pix(c, M.shape_corners(sh))
                if (z_ > 0).all():
                    cv2.fillConvexPoly(m, cv2.convexHull(np.round(q).astype(np.int32)), 255)
        m = cv2.erode((m >= 128).astype(np.uint8), np.ones((3, 3), np.uint8))
        k = m[np.clip(f.uv[:, 1].astype(int), 0, m.shape[0] - 1), np.clip(f.uv[:, 0].astype(int), 0, m.shape[1] - 1)] > 0; f.uv, f.d = f.uv[k], f.d[k]
        im = cv2.imdecode(np.fromfile(str(M.BA / "dense/images" / n), np.uint8), 1); f.rgb = im[np.clip(f.uv[:, 1].astype(int), 0, im.shape[0] - 1), np.clip(f.uv[:, 0].astype(int), 0, im.shape[1] - 1), ::-1]
        return f
    with ThreadPoolExecutor(8) as ex:
        fr = list(ex.map(one, names))
    log(f"{len(names)} photos, features on the object: median {int(np.median([len(f.uv) for f in fr if f]))} per photo")
    pairs = set()
    for i in range(len(names)):                                                         # partners: near in direction, some further off for depth
        if fr[i] is None:
            continue
        da = np.abs((az - az[i] + 180) % 360 - 180); same = np.array([M.scene_of(n) == M.scene_of(names[i]) for n in names]); ok = np.array([f is not None for f in fr]) & (np.maximum(px, px[i]) / np.minimum(px, px[i]) < 2.4)
        ok[i] = False
        for sel, cap in ((ok & ~same & (da < 9), 14), (ok & ~same & (da >= 9) & (da < 26), 14), (ok & same & (da < 6), 6), (ok & same & (da >= 6) & (da < 22), 8)):
            j = np.flatnonzero(sel); j = j[np.argsort(-px[j] * (1 + 0.3 * np.random.default_rng(i).random(len(j))))][:cap]; pairs |= {(min(i, q), max(i, q)) for q in j}
    pairs = sorted(pairs); log(f"{len(pairs)} pairs of photos")

    def pair(p):
        a, b = fr[p[0]], fr[p[1]]
        if len(a.uv) < 15 or len(b.uv) < 15:
            return None
        S = a.d @ b.d.T; r1, r2 = rays(a.c, a.uv), rays(b.c, b.uv); w = b.c["C"] - a.c["C"]
        o1 = np.argpartition(-S, 5, 1)[:, :6]; s1 = np.take_along_axis(S, o1, 1); q = np.argsort(-s1, 1); o1, s1 = np.take_along_axis(o1, q, 1), np.take_along_axis(s1, q, 1)
        dd = np.sqrt(np.maximum(2 - 2 * s1, 0)); near = np.hypot(*(b.uv[o1[:, 1:]] - b.uv[o1[:, :1]]).transpose(2, 0, 1)) < 2.5; rival = np.where(near, 9.0, dd[:, 1:]).min(1)
        bk = np.argmax(S, 0); back = np.hypot(*(a.uv[bk[o1[:, 0]]] - a.uv).T) < 2.5
        k = np.flatnonzero(back & (dd[:, 0] < 0.82 * rival) & (dd[:, 0] < 0.8)); j = o1[k, 0]
        n = np.cross(r1[k], r2[j]); gap = np.abs((w * n).sum(1) / np.maximum(np.linalg.norm(n, axis=1), 1e-12)); c_ = (r1[k] * r2[j]).sum(1)
        t = ((r1[k] @ w) - c_ * (r2[j] @ w)) / np.maximum(1 - c_ ** 2, 1e-12); X = a.c["C"] + t[:, None] * r1[k]
        # the crossing must lie on the object; its depth is only as good as the angle between the photos
        ang = np.degrees(np.arccos(np.clip(np.median(c_) if len(c_) else 1, -1, 1))); slack = min(6.0, 0.15 / np.sin(np.radians(max(ang, 0.5)))); g = (gap < o.gap) & ((X >= lo - slack) & (X <= hi + slack)).all(1)
        return np.c_[np.full(g.sum(), p[0]), k[g], np.full(g.sum(), p[1]), j[g], (dd[k[g], 0] / rival[k[g]] * 1000).astype(int)]
    with ThreadPoolExecutor(8) as ex:
        R = [r for r in ex.map(pair, pairs) if r is not None and len(r) >= 5]
    m = np.concatenate(R); log(f"{len(m)} matches in {len(R)} pairs")
    n0 = np.cumsum([0] + [len(f.uv) if f else 0 for f in fr])
    np.savez_compressed(d / "tracks_matches.npz", names=np.array(names), start=n0, uv=np.concatenate([f.uv for f in fr if f]).astype(np.float32), desc=np.concatenate([np.round(f.d * 400).clip(0, 255).astype(np.uint8) for f in fr if f]), rgb=np.concatenate([f.rgb for f in fr if f]), m=m.astype(np.int32))
    log(f"wrote {d / 'tracks_matches.npz'} ({time.time() - T0:.0f} s)")


def chain(z):
    """tracks [(photo, u, v), ...] from the matches, best first; a track never holds two places of one photo"""
    names, start, uv, m = z["names"], z["start"], z["uv"].astype(float), z["m"]; own = np.searchsorted(start, np.arange(len(uv)), side="right") - 1
    parent = {}; member = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i, a, j, b, _ in m[np.argsort(m[:, 4], kind="stable")]:
        p, q = int(start[i] + a), int(start[j] + b)
        for v in (p, q):
            if v not in parent:
                parent[v] = v; member[v] = {int(own[v]): [v]}
        rp, rq = find(p), find(q)
        if rp == rq:
            continue
        A_, B_ = member[rp], member[rq]
        if any(ph in B_ and max(np.hypot(*(uv[x] - uv[y])) for x in A_[ph] for y in B_[ph]) > 2.5 for ph in A_):
            continue
        if len(A_) < len(B_):
            rp, rq, A_, B_ = rq, rp, B_, A_
        parent[rq] = rp
        for ph, l in B_.items():
            A_.setdefault(ph, []).extend(l)
        del member[rq]
    return [[(ph, *uv[l].mean(0), l[0]) for ph, l in t.items()] for t in member.values() if len(t) >= 2]


class Bundle:
    def __init__(self, cam, P, scene, ph, pt, uv, sig, X):
        """cam: A.Cam per photo; observations: photo ph, point pt, pixels uv, sigma"""
        self.cam, self.P, self.ph, self.pt, self.uv, self.sig, self.X = cam, P.copy(), ph, pt, uv, sig, X.copy(); self.fix = []
        cnt = defaultdict(int)
        for s in scene:
            cnt[s] += 1
        self.shift = np.array([0.30 * np.sqrt(cnt[s]) for s in scene]); self.X0 = cam[0].X0
        self.C = np.array([c.c["C"] - c.X0 for c in cam]); self.K = np.array([[c.c["fx"], c.c["fy"], c.c["cx"], c.c["cy"]] for c in cam]); self.pxm = np.array([c.pxm for c in cam])

    def mats(self, P):
        q = [c.parts(p) for c, p in zip(self.cam, P)]; return np.array([a[0] for a in q]), np.array([a[1] for a in q]), np.array([a[2] for a in q])

    def proj(self, m, X, ph):
        R, Q, s = m; q = np.einsum("ni,nij->nj", X - self.X0, Q[ph]) - self.C[ph]; q = np.einsum("nij,nj->ni", R[ph], q); k = self.K[ph]
        return np.c_[k[:, 0] * s[ph] * q[:, 0] / q[:, 2] + k[:, 2], k[:, 1] * s[ph] * q[:, 1] / q[:, 2] + k[:, 3]]

    def triangulate(self, P=None, only=None, rounds=12):
        """points from their photos with the cameras held: robust Gauss-Newton"""
        m = self.mats(self.P if P is None else P); X = self.X.copy(); nX = len(X); k = np.ones(len(self.ph), bool) if only is None else only[self.pt]; ph, pt = self.ph[k], self.pt[k]
        for it in range(rounds):
            f0 = self.proj(m, X[pt], ph); r = (self.uv[k] - f0) / self.sig[k, None]; sc = max(1.0, 6.0 / (it + 1)); w = 1 / (1 + (r ** 2).sum(1) / (9 * sc ** 2)); J = np.zeros((len(ph), 2, 3))
            for a in range(3):
                Y = X[pt].copy(); Y[:, a] += .01; J[:, :, a] = (self.proj(m, Y, ph) - f0) / .01 / self.sig[k, None]
            H = np.zeros((nX, 3, 3)); g = np.zeros((nX, 3)); add_at(H, pt, np.einsum("n,nri,nrj->nij", w, J, J)); add_at(g, pt, np.einsum("n,nri,nr->ni", w, J, r))
            H += np.eye(3) / 1.5 ** 2; g -= (X - self.X_prior) / 1.5 ** 2; dx = np.linalg.solve(H, g[:, :, None])[:, :, 0]; dx = np.clip(dx, -1, 1); X += dx
            if np.abs(dx).max() < 1e-4:
                break
        return X, np.linalg.inv(H)

    def step(self, scale, flat, ties):
        n, nX = len(self.cam), len(self.X); m = self.mats(self.P); f0 = self.proj(m, self.X[self.pt], self.ph); sg = self.sig[:, None]; r = (self.uv - f0) / sg; w = 1 / (1 + (r ** 2).sum(1) / (9 * scale ** 2)); w = w * w
        e = np.array([.01, .01, 1e-3, 1e-3, 1e-3, 1e-3]); J = np.zeros((len(r), 2, 6)); Kx = np.zeros((len(r), 2, 3))
        for a in range(6):
            Pa = self.P.copy(); Pa[:, a] += e[a]; J[:, :, a] = (self.proj(self.mats(Pa), self.X[self.pt], self.ph) - f0) / e[a] / sg
        for a in range(3):
            Y = self.X[self.pt].copy(); Y[:, a] += .01; Kx[:, :, a] = (self.proj(m, Y, self.ph) - f0) / .01 / sg
        Hc = np.zeros((6 * n, 6 * n)); gc = np.zeros((n, 6)); B = np.zeros((n, 6, 6)); add_at(B, self.ph, np.einsum("n,nri,nrj->nij", w, J, J)); add_at(gc, self.ph, np.einsum("n,nri,nr->ni", w, J, r))
        s = np.tile(A.SIG, (n, 1)); s[:, :2] = self.shift[:, None]; rs = self.P / s; wp = np.ones((n, 6)); wp[:, :2] = (1 / (1 + (rs[:, :2] ** 2).sum(1)))[:, None]; wp[:, 3:] = (1 / (1 + (rs[:, 3:] ** 2).sum(1) / 9))[:, None]
        B[:, range(6), range(6)] += wp / s ** 2; gc -= wp * self.P / s ** 2
        V = np.zeros((nX, 3, 3)); gx = np.zeros((nX, 3)); add_at(V, self.pt, np.einsum("n,nri,nrj->nij", w, Kx, Kx)); add_at(gx, self.pt, np.einsum("n,nri,nr->ni", w, Kx, r)); V += np.eye(3) / 1.5 ** 2; gx -= (self.X - self.X_prior) / 1.5 ** 2
        W = np.einsum("n,nri,nrj->nij", w, J, Kx)                                               # camera-point blocks, per observation (one per photo and point)
        # the named points (lettering) are tied to each other: they join the camera side of the system, the tracks are eliminated
        L = self.named; nL = len(L); pos = -np.ones(nX, int); pos[L] = np.arange(nL); S = np.zeros((6 * n + 3 * nL, 6 * n + 3 * nL)); g = np.zeros(6 * n + 3 * nL)
        for i in range(n):
            S[6 * i:6 * i + 6, 6 * i:6 * i + 6] = B[i]
        g[:6 * n] = gc.ravel()
        for q, l in enumerate(L):
            a = slice(6 * n + 3 * q, 6 * n + 3 * q + 3); S[a, a] = V[l]; g[a] = gx[l]
        for t in np.flatnonzero(pos[self.pt] >= 0):
            i, q = self.ph[t], pos[self.pt[t]]; a, b = slice(6 * i, 6 * i + 6), slice(6 * n + 3 * q, 6 * n + 3 * q + 3); S[a, b] += W[t]; S[b, a] += W[t].T
        ix = lambda name, ax: 6 * n + 3 * self.label.index(name) + ax
        for grp in flat:
            j = [k for k in grp if k in self.label]
            for u in j:
                for v in j:
                    c = ((u == v) - 1 / len(j)) / 0.01 ** 2; S[ix(u, 1), ix(v, 1)] += c; g[ix(u, 1)] -= c * self.X[L[self.label.index(v)], 1]
        for ka, kb, ax, sd in ties:
            if ka in self.label and kb in self.label:
                x = "xyz".index(ax); a, b = ix(ka, x), ix(kb, x); d_ = self.X[L[self.label.index(ka)], x] - self.X[L[self.label.index(kb)], x]; c = 1 / sd ** 2; S[a, a] += c; S[b, b] += c; S[a, b] -= c; S[b, a] -= c; g[a] -= c * d_; g[b] += c * d_
        Vi = np.linalg.inv(V); tr = pos[self.pt] < 0; order = np.flatnonzero(tr)[np.argsort(self.pt[tr], kind="stable")]; pts, st, ct = np.unique(self.pt[order], return_index=True, return_counts=True)
        Sc = np.zeros((n, n, 6, 6)); gg = np.zeros((n, 6))
        for k in np.unique(ct):                                                                   # tracks with the same number of photos at once
            for c0 in range(0, (ct == k).sum(), 4000):
                q = np.flatnonzero(ct == k)[c0:c0 + 4000]; ob = order[st[q][:, None] + np.arange(k)]; Wt = W[ob]; Y = np.einsum("tkij,tjl->tkil", Wt, Vi[pts[q]]); pp = self.ph[ob]
                add_at(gg, pp, np.einsum("tkil,tl->tki", Y, gx[pts[q]])); T_, k_ = Wt.shape[:2]
                bl = (Y.reshape(T_, k_ * 6, 3) @ Wt.reshape(T_, k_ * 6, 3).transpose(0, 2, 1)).reshape(T_, k_, 6, k_, 6).transpose(0, 1, 3, 2, 4); add_at(Sc.reshape(n * n, 6, 6), pp[:, :, None] * n + pp[:, None, :], bl)
        S[:6 * n, :6 * n] -= Sc.transpose(0, 2, 1, 3).reshape(6 * n, 6 * n); g[:6 * n] -= gg.ravel()
        S[np.arange(len(S)), np.arange(len(S))] *= 1 + 1e-6; dx = np.linalg.solve(S, g); dP = dx[:6 * n].reshape(n, 6); h = gx.copy(); add_at(h, self.pt, -np.einsum("nij,ni->nj", W, dP[self.ph])); dX = np.einsum("nij,nj->ni", Vi, h); dX[L] = dx[6 * n:].reshape(-1, 3)
        self.S = S; self.P += dP; self.X += np.clip(dX, -.5, .5); return float(np.abs(dP[:, :2]).max()), float((9 * scale ** 2 * np.log1p((r ** 2).sum(1) / (9 * scale ** 2))).mean())


def residual_cm(b, X, P=None):
    r = np.hypot(*(b.uv - b.proj(b.mats(b.P if P is None else P), X[b.pt], b.ph)).T); return 100 * r / b.pxm[b.ph], r


def table(b, X, rows, which, bins=((18, 20.5), (20.5, 23), (23, 25), (25, 27), (27, 29), (29, 31), (31, 33), (33, 35.5))):
    print("  along the crane (cm, median / 90%): " + " | ".join(f"x {a:g}-{c:g}" for a, c in bins))
    for name, P in rows:
        e, _ = residual_cm(b, X[name], P); x = X[name][b.pt, 0]
        print(f"  {name:22s}" + " | ".join(f"{np.median(e[k]):4.1f} /{np.quantile(e[k], .9):5.1f}" if (k := which & (x >= a) & (x < c)).sum() > 20 else "     -     " for a, c in bins))


def solve(o):
    d, ob, al, X0, cams_al = load(o); z = np.load(d / "tracks_matches.npz"); names = [str(n) for n in z["names"]]
    start = json.load(open(d / "points_start.json", encoding="utf-8")); o.centre, flat, ties = start["centre"], start.get("flat", []), start.get("ties", [])
    run = {c["name"]: c for c in M.cameras(K.RUN)[0]}; X = {k: np.array(v, float) for k, v in start["points"].items()}; hold = {f"point {h.strip().split()[-1]}" for h in o.hold.split(",") if h.strip()}
    a = argparse.Namespace(faces=o.faces, no_clicks=o.no_clicks, centre=o.centre, iters=20, flat=flat, ties=ties)
    obs = [q for q in A.observations(a, d, run) if q[0] in X]; known = {n: np.array(v["p"], float) for n, v in al["cams"].items() if "p" in v and n in run}
    if known:
        photos = sorted(known); cam = [A.Cam(run[p], X0) for p in photos]; P = np.array([known[p] for p in photos]); XX = {k: np.array(v, float) for k, v in al["points"].items() if k not in hold}; obs = [q for q in obs if q[1] in known]
        log(f"start from {o.align}: {len(photos)} photos, {sum(1 for p in photos if al['cams'][p].get('tracked'))} of them without lettering")
    else:
        photos, cam, P, XX, _ = A.solve(a, run, obs, X, hold); log(f"first step repeated: {len(photos)} photos on the lettering")
    pi = {p: i for i, p in enumerate(photos)}
    tr = chain(z); tr = [[q for q in t if names[q[0]] in pi] for t in tr]; tr = [t for t in tr if len(t) >= 2]; L = np.array([len(t) for t in tr]); log(f"{len(tr)} tracks, {L.sum()} places; photos per track: 2: {(L == 2).sum()}, 3-5: {((L > 2) & (L < 6)).sum()}, 6-15: {((L > 5) & (L < 16)).sum()}, more: {(L > 15).sum()}")
    label = sorted(XX); nT = len(tr); ph = np.array([pi[names[q[0]]] for t in tr for q in t] + [pi[p] for k, p, *_ in obs if k in XX]); pt = np.array([i for i, t in enumerate(tr) for _ in t] + [nT + label.index(k) for k, *_ in obs if k in XX])
    uv = np.array([q[1:3] for t in tr for q in t] + [[u, v] for k, p, u, v, s in obs if k in XX], float); pxm = np.array([c.pxm for c in cam]); sig = np.r_[np.maximum(0.5, 0.015 * pxm[ph[:L.sum()]]), [s for k, p, u, v, s in obs if k in XX]]
    b = Bundle(cam, P, [M.scene_of(p) for p in photos], ph, pt, uv, sig, np.r_[np.tile(X0, (nT, 1)), [XX[k] for k in label]]); b.named = list(range(nT, nT + len(label))); b.label = label; b.X_prior = b.X.copy()
    # start: each track's point from its two most different photos, else the middle of the object
    Xt, _ = b.triangulate(); lo, hi = np.array(ob["box"][0::2]) - .25, np.array(ob["box"][1::2]) + .25; e, r = residual_cm(b, Xt); 
    med = np.array([np.median(v) for v in np.split(e[np.argsort(pt, kind="stable")], np.cumsum(np.bincount(pt, minlength=len(Xt)))[:-1])]); good = ((Xt >= lo) & (Xt <= hi)).all(1) & (med < 12); good[nT:] = True
    log(f"{good[:nT].sum()} tracks lie on the object and fit within 12 cm"); keep = good[pt]; new = np.cumsum(good) - 1
    P0 = P.copy(); rng = np.random.default_rng(5); test = np.zeros(len(Xt), bool); test[:nT] = rng.random(nT) < o.test; test &= good

    def bundle(use):
        k = keep & use[pt]; q = np.cumsum(use & good) - 1; B = Bundle(cam, P0, [M.scene_of(p) for p in photos], ph[k], q[pt[k]], uv[k], sig[k], Xt[use & good]); B.named = [int(q[nT + i]) for i in range(len(label))]; B.label = label; B.X_prior = B.X.copy(); B.X[B.named] = [XX[l] for l in label]; return B
    if o.test:
        B = bundle(~test)
        for it, s in enumerate((4, 3, 2.5, 2, 1.5, 1.2, 1, 1, 1, 1)):
            mv, c = B.step(s, flat, ties)
        T_ = bundle(test | (np.arange(len(Xt)) >= nT)); XA, _ = T_.triangulate(P0); XB, _ = T_.triangulate(B.P); trk = T_.pt < test.sum()
        for nm, Y, Q in (("lettering only", XA, P0), ("with the tracks", XB, B.P)):
            ee, rr = residual_cm(T_, Y, Q); print(f"  {test.sum()} tracks left out as a check, {nm:16s}: median {np.median(ee[trk]):.1f} cm, 75% {np.quantile(ee[trk], .75):.1f}, 90% {np.quantile(ee[trk], .9):.1f}")
        table(T_, {"lettering only": XA, "with the tracks": XB}, [("lettering only", P0), ("with the tracks", B.P)], trk)
    B = bundle(np.ones(len(Xt), bool)); side = [[i for i, k in enumerate(label) if int(k.split()[1]) in r] for r in (range(90, 94), range(98, 102))]
    sched = ((1.5, 1.2) if known and not o.wide else (4, 3, 2.5, 2, 1.5, 1.2)) + (1,) * o.iters
    for it, s in enumerate(sched):
        mv, c = B.step(s, flat, ties)
        if it % 4 == 3 or it == len(sched) - 1:
            y = [np.mean([B.X[B.named[i]][1] for i in l]) if l else np.nan for l in side]; print(f"    step {it + 1}: largest move {100 * mv:.2f} cm, cost {c:.4f}, lettering planes starboard y {y[0]:.3f}, port y {y[1]:.3f}: {100 * (y[1] - y[0]):.1f} cm apart")
        if it > 8 and mv < 5e-4:
            break
    log(f"solved: {len(B.X) - len(label)} track points, last step {mv * 100:.2f} cm"); nt = len(B.X) - len(label); ee, rr = residual_cm(B, B.X); isT = B.pt < nt
    print(f"  tracks: median {np.median(ee[isT]):.1f} cm = {np.median(rr[isT]):.2f} px, 90% {np.quantile(ee[isT], .9):.1f} cm; lettering: median {np.median(ee[~isT]):.1f} cm = {np.median(rr[~isT]):.2f} px, 90% {np.quantile(ee[~isT], .9):.1f} cm")
    for i, k in enumerate(label):
        x = B.X[B.named[i]]; print(f"  {k:10s} x {x[0]:7.3f} y {x[1]:7.3f} z {x[2]:7.3f}   moved {np.round((x - XX[k]) * 100, 1)} cm")
    mv = np.zeros(len(photos)); ends = np.array([[19.5, -7.8, 10.0], [22.7, -8.2, 14.3], [30.0, -7.6, 10.7], [34.6, -7.4, 14.2]]); far = np.zeros((len(photos), len(ends)))
    for i, c in enumerate(cam):
        far[i] = np.hypot(*(c.project(ends, B.P[i]) - c.project(ends, P0[i])).T) / c.pxm * 100
    print("  the photos moved (cm, median / 90%): " + ", ".join(f"{n} {np.median(far[:, j]):.1f} / {np.quantile(far[:, j], .9):.1f}" for j, n in enumerate(("column", "winch", "wheels", "bow end"))))
    # expected error of each photo at the ends of the object (2 sigma x 1.5: neighbouring details are not independent)
    Sc = np.linalg.inv(B.S); end_sd = np.zeros(len(photos))
    for i, c in enumerate(cam):
        f0 = c.project(ends, B.P[i]); J = np.stack([(c.project(ends, B.P[i] + t) - f0) / 1e-4 for t in np.eye(6) * 1e-4], -1); end_sd[i] = 3 * np.sqrt(np.einsum("nri,ij,nrj->n", J, Sc[6 * i:6 * i + 6, 6 * i:6 * i + 6], J).max()) / c.pxm
    print(f"  expected error of the photos at the crane's ends: median {np.median(end_sd) * 100:.1f} cm, 90% {np.quantile(end_sd, .9) * 100:.1f}, worst {end_sd.max() * 100:.0f}")
    # hand-picked points: how well do the photos agree on them now?
    pk = json.load(open(d / "picks.json", encoding="utf-8")) if (d / "picks.json").exists() else {}
    for k, v in pk.items():
        q = [(pi[p], np.array(u, float)) for p, u in v.items() if p in pi]
        if len(q) >= 2 and k in hold:
            out = []
            for Q in (P0, B.P):
                Y = np.array(X.get(k, X0), float)
                for _ in range(25):
                    J, r_ = [], []
                    for i, u in q:
                        f0 = cam[i].project(Y[None], Q[i])[0]; J.append(np.array([(cam[i].project((Y + t)[None], Q[i])[0] - f0) / 1e-3 for t in np.eye(3) * 1e-3]).T / cam[i].pxm); r_.append((u - f0) / cam[i].pxm)
                    st = np.linalg.lstsq(np.vstack(J + [np.eye(3) * 1e-3]), np.concatenate(r_ + [np.zeros(3)]), rcond=None)[0]; Y += st
                out.append((100 * np.sqrt(np.mean([np.sum(((cam[i].project(Y[None], Q[i])[0] - u) / cam[i].pxm) ** 2) for i, u in q])), Y))
            print(f"  {k} picked by hand in {len(q)} photos: they agree within {out[0][0]:.1f} cm before, {out[1][0]:.1f} cm now; at {np.round(out[1][1], 2)} (was {np.round(out[0][1], 2)})")
    res = dict(centre=o.centre, points={k: B.X[B.named[i]].tolist() for i, k in enumerate(label)}, sd_m=al.get("sd_m", {}), cams={}); n_ph = np.bincount(B.ph[isT], minlength=len(photos)); med = np.array([np.median(ee[(B.ph == i)]) if (B.ph == i).any() else np.nan for i in range(len(photos))])
    with open(d / f"{o.out}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["photo", "scene", "px_per_m", "tracks", "after_cm", "expected_ends_cm", "moved_column_cm", "moved_winch_cm", "moved_wheels_cm", "moved_bow_end_cm"])
        for p, i in pi.items():
            R, C, sc = cam[i].result(B.P[i]); res["cams"][p] = dict(R=R.tolist(), C=C.tolist(), zoom=float(sc), after_m=float(med[i] / 100), shift_m=float(np.hypot(*B.P[i, :2])), tracks=int(n_ph[i]), p=B.P[i].tolist(), end_sd_m=float(end_sd[i]), **({"tracked": True} if al["cams"].get(p, {}).get("tracked") else {})); w.writerow([p, M.scene_of(p), round(cam[i].pxm, 1), int(n_ph[i]), round(float(med[i]), 1), round(float(end_sd[i] * 100), 1)] + far[i].round(1).tolist())
    json.dump(res, open(d / f"{o.out}.json", "w"), indent=0); XT, cov = B.triangulate(); nv = np.bincount(B.pt, minlength=len(B.X)); inl = ee < 5; ni = np.bincount(B.pt[inl], minlength=len(B.X)); src = np.flatnonzero(good)[:nt]
    ft = np.array([q[3] for t in src for q in tr[t]]); fp = np.repeat(np.arange(nt), [len(tr[t]) for t in src]); okf = inl[isT]                      # which detail of which photo shows which point
    np.savez_compressed(d / f"{o.out}_tracks.npz", feature=ft[okf], point=fp[okf], X=B.X[:nt], sd=np.sqrt(np.stack([cov[:nt, a, a] for a in range(3)], 1)), views=nv[:nt], inliers=ni[:nt], rgb=np.array([z["rgb"][[q[3] for q in tr[t]]].mean(0) for t in src]).round().astype(np.uint8))
    print(f"  photos with fewer than 10 tracks: {(n_ph < 10).sum()}; track points known to 3 cm in every direction: {((np.sqrt(np.stack([cov[:nt, a, a] for a in range(3)], 1)).max(1) < .03) & (ni[:nt] >= 3)).sum()}"); log(f"wrote {d / (o.out + '.json')}, .csv and _tracks.npz ({time.time() - T0:.0f} s)")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["match", "solve"]); ap.add_argument("object"); ap.add_argument("--align", default="align.json"); ap.add_argument("--drop", default="drop_v3.txt"); ap.add_argument("--masks", default="masks_parts")
    ap.add_argument("--gap", type=float, default=0.25, help="match: largest distance between the two lines of sight (m)"); ap.add_argument("--out", default="align2"); ap.add_argument("--test", type=float, default=0.15, help="share of the tracks left out in a first solve, as a check")
    ap.add_argument("--iters", type=int, default=6, help="solve: steps at the final robust width"); ap.add_argument("--wide", action="store_true", help="solve: start with wide robust limits even from an earlier solution")
    ap.add_argument("--faces", default="stbd,port"); ap.add_argument("--no-clicks", action="store_true"); ap.add_argument("--hold", default="94,95,96,97,102")
    o = ap.parse_args(); import sys; sys.stdout.reconfigure(line_buffering=True); match(o) if o.cmd == "match" else solve(o)


if __name__ == "__main__":
    main()
