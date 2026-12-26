"""Ship-wide camera solve from details matched between shots (2026-12-24).

BA12's tie points mostly join frames of one shot; photos of different shots miss each other by ~5 cm in one direction (10 % of the
pairs by more than 15, analysis/ship_photo_agreement.py). At the DREGGEN crane a joint solve on matched details brought that to
~2 cm (tools_object_tracks.py). This does the same for the whole ship, starting from a run's cameras and its mesh:

  prep   the run's cameras, surface points of its mesh                                              -> <out>/prep.npz
  feat   SIFT details on the ship in every photo, each lifted to the mesh (where to look for it in the other photos), and which
         surface points the photo sees                                                             -> <out>/feat/<i>.npz
  match  pairs of photos that see the same surface from similar directions, different shots first; a detail is looked for only
         within --gate m of where the mesh predicts it; per pair the misses must follow one smooth field -> <out>/matches.npz
  solve  tracks + the user's clicks + mirror pairs and centreline points, all cameras and points together (Gauss-Newton, Schur
         complement, robust); 15 % of the tracks can be held back as a check                        -> <out>/<name>.npz/.csv/.json

Nothing in BA12, the run or the points tool is changed. Clicks are only read.

usage (PYTHONPATH=.): python tools_ship_ba.py prep|feat|match|solve [--out work-rs-data2/ship-ba] [--run work-rs-data2/shipsdf/run31]"""
import argparse
import csv
import ctypes
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

BA = Path("work-rs-data2/control-mesh-ba12"); G = {}
MIRROR = [(0, 5), (1, 6), (3, 7), (4, 8), (13, 14), (12, 11), (9, 10), (19, 22), (21, 20), (39, 40), (16, 15), (44, 46), (36, 37), (38, 41), (17, 18),
          (48, 47), (24, 32), (53, 54), (55, 56), (77, 78), (79, 80), (62, 63), (65, 66)]                      # as tools_sym_ba.py
CENTRE = [29, 45, 64, 49, 52]


def log(s):
    print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)


def gentle():
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)             # below normal: the trainings go first


def scene_of(n):
    import re
    m = re.match(r"(.+_s\d{3})_\d{4}\.jpg$", n); return m.group(1) if m else n


# ------------------------------------------------------------------------------------------------ prep
def prep(o):
    import tools_object_masks as M
    import tools_object_track as K
    cams, _ = M.cameras(Path(o.run)); out = Path(o.out); (out / "feat").mkdir(parents=True, exist_ok=True)
    z = np.load("work-rs-data2/objects/_mesh_run31_sdf_recess7_obj.npz"); V, F = z["V"], z["F"]; T = V[F]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(n, axis=1) / 2
    rng = np.random.default_rng(0); k = np.floor(A / o.step ** 2).astype(int) + (rng.random(len(A)) < (A / o.step ** 2) % 1); i = np.repeat(np.arange(len(F)), k); a, b = rng.random(len(i)), rng.random(len(i)); f = a + b > 1; a[f], b[f] = 1 - a[f], 1 - b[f]
    P = np.concatenate([V, (T[i, 0] + a[:, None] * (T[i, 1] - T[i, 0]) + b[:, None] * (T[i, 2] - T[i, 0])).astype(np.float32)])
    s = len(V) + rng.permutation(len(P) - len(V))[:16000]; R, C, f_, gate = np.array([K.matrix(c) for c in cams]), np.array([c["C"] for c in cams]), np.array([[c["fx"], c["fy"]] for c in cams]), np.full(len(cams), o.gate)
    if o.start:                                                                                              # an earlier solve: its cameras where they fit, the run's own where they do not
        q = np.load(o.start); at = {str(n): i for i, n in enumerate(q["names"])}; ok, tot = fit_counts(q); keep = []
        for j, c in enumerate(cams):
            i = at.get(c["name"]); good = i is not None and ok[i] >= 40 and ok[i] >= 0.35 * tot[i]
            if good:
                R[j], C[j], f_[j], gate[j] = q["R"][i], q["C"][i], q["f"][i], o.gate_tight
            keep.append(good)
        log(f"{sum(keep)} photos start from {o.start} (search within {o.gate_tight} m), {len(keep) - sum(keep)} from the run (within {o.gate} m): " + ", ".join(c["name"][:40] for c, g in zip(cams, keep) if not g)[:1500])
    names, cc, wh, ex = [c["name"] for c in cams], np.array([[c["cx"], c["cy"]] for c in cams]), np.array([[c["w"], c["h"]] for c in cams]), np.zeros(len(cams), bool)
    if o.extra:
        x = np.load(o.extra); at = {n: i for i, n in enumerate(names)}; new = [i for i, n in enumerate(x["names"]) if str(n) not in at]; old = [(at[str(n)], i) for i, n in enumerate(x["names"]) if str(n) in at and gate[at[str(n)]] != o.gate_tight]
        for j, i in old:                                                                                     # in the run, but it did not fit: its newly found camera
            R[j], C[j], f_[j], gate[j] = x["R"][i], x["C"][i], x["f"][i], o.gate_tight
        R, C, f_, cc, wh, gate, ex = np.concatenate([R, x["R"][new]]), np.concatenate([C, x["C"][new]]), np.concatenate([f_, x["f"][new]]), np.concatenate([cc, x["c"][new]]), np.concatenate([wh, x["wh"][new]]), np.r_[gate, np.full(len(new), o.gate_tight)], np.r_[ex, np.ones(len(new), bool)]; names += [str(x["names"][i]) for i in new]; log(f"{len(new)} photos added from {o.extra}, {len(old)} more start from there")
    np.savez(out / "prep.npz", gate=gate, extra=ex, reuse=str(Path(o.reuse)) if o.reuse else "", names=np.array(names), R=R, C=C, f=f_, c=cc, wh=wh, P=P.astype(np.float32), S=P[s].astype(np.float32))
    log(f"{len(names)} photos of {len({scene_of(n) for n in names})} shots; {len(P)} surface points")


def fit_counts(q, px=2.5):
    """solve result -> details per photo that fit within px, and all of them"""
    k = (q["kind"] == 0) & ~np.isin(q["pt"], np.flatnonzero(q["hold"])); ph = q["ph"][k]; X = q["X"][q["pt"][k]]; r = np.einsum("nij,nj->ni", q["R"][ph], X - q["C"][ph]); u = q["f"][ph] * r[:, :2] / r[:, 2:] + q["c"][ph]; e = np.linalg.norm(u - q["uv"][k], axis=1); n = len(q["names"])
    return np.bincount(ph[e < px], minlength=n), np.bincount(ph, minlength=n)


def init(out):
    gentle(); cv2.setNumThreads(1); z = np.load(Path(out) / "prep.npz"); G.update({k: z[k] for k in z.files}); G["out"] = Path(out); G["cache"] = {}


def project(i, X, cam=None):
    R, C, f, c = cam if cam is not None else (G["R"][i], G["C"][i], G["f"][i], G["c"][i]); q = (X - C) @ R.T; z = q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.c_[f[0] * q[:, 0] / z + c[0], f[1] * q[:, 1] / z + c[1]], z


# ------------------------------------------------------------------------------------------------ feat
def feat_one(i):
    n = str(G["names"][i]); w, h = G["wh"][i]; im = cv2.imdecode(np.fromfile(str(BA / "dense/images" / n), np.uint8), 0); mk = cv2.imread(str(BA / "fusion-masks-orig" / (n + ".png")), 0)
    if im is None or mk is None:
        return i, 0, 0
    if mk.shape != im.shape:
        mk = cv2.resize(mk, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    mk = (mk >= 128).astype(np.uint8); P = G["P"]; uv, z = project(i, P); k = (z > 0.3) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    if k.sum() < 2000:
        return i, 0, 0
    u, v, zz = uv[k, 0], uv[k, 1], z[k]; cell = float(np.clip(2.2 * 0.05 * G["f"][i][0] / np.quantile(zz, 0.1), 1.5, 40)); W, H = int(w / cell) + 1, int(h / cell) + 1
    Z = np.full(W * H, 1e9, np.float32); np.minimum.at(Z, (v / cell).astype(int) * W + (u / cell).astype(int), zz.astype(np.float32)); Z = Z.reshape(H, W); lo = cv2.erode(Z, np.ones((3, 3), np.uint8)); hi = cv2.dilate(np.where(Z > 1e8, -1, Z).astype(np.float32), np.ones((3, 3), np.uint8))
    at = lambda A, p: A[np.clip((p[:, 1] / cell).astype(int), 0, H - 1), np.clip((p[:, 0] / cell).astype(int), 0, W - 1)]
    if G["extra"][i]:
        sil = cv2.morphologyEx((Z < 1e8).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); mk = cv2.resize(sil, (int(W * cell), int(H * cell)), interpolation=cv2.INTER_NEAREST)[:h, :w]
        mk = np.pad(mk, ((0, max(0, h - mk.shape[0])), (0, max(0, w - mk.shape[1]))))
    # which of the sample points this photo sees
    q, zs = project(i, G["S"]); q = np.where(np.isfinite(q), q, -1e6); inside = (zs > 0.3) & (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h); pi = np.where(inside[:, None], q, 0); see = inside & (zs < at(lo, pi) + 0.25) & (mk[pi[:, 1].astype(int).clip(0, h - 1), pi[:, 0].astype(int).clip(0, w - 1)] > 0)
    old = Path(str(G["reuse"])) / "feat" / f"{i}.npz" if str(G["reuse"]) else None
    if old is not None and old.is_file():
        q_ = np.load(old); p, size = q_["uv"].astype(np.float64), q_["size"]; za, zb = at(lo, p), at(hi, p); ok = (za < 1e8) & (zb - za < 0.8); ray = np.c_[(p[:, 0] - G["c"][i][0]) / G["f"][i][0], (p[:, 1] - G["c"][i][1]) / G["f"][i][1], np.ones(len(p))]; X = G["C"][i] + (ray * za[:, None]) @ G["R"][i]
        np.savez(G["out"] / "feat" / f"{i}.npz", uv=q_["uv"][ok], X=X[ok].astype(np.float32), z=za[ok].astype(np.float32), size=size[ok], d=q_["d"][ok], see=see); return i, int(ok.sum()), int(see.sum())
    # details
    ys, xs = np.flatnonzero(mk.any(1)), np.flatnonzero(mk.any(0)); x0, x1, y0, y1 = xs[0], xs[-1] + 1, ys[0], ys[-1] + 1; er = max(3, int(round(0.004 * w))); me = cv2.erode(mk, np.ones((2 * er + 1, 2 * er + 1), np.uint8))
    up = float(np.clip(2800 / max(x1 - x0, 1), 0.6, 2.0)); g = cv2.resize(im[y0:y1, x0:x1], None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC if up > 1 else cv2.INTER_AREA); g = cv2.createCLAHE(3.0, (8, 8)).apply(g)
    kp, d = cv2.SIFT_create(9000, contrastThreshold=0.012, edgeThreshold=14).detectAndCompute(g, cv2.resize(me[y0:y1, x0:x1], (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) * 255)
    if d is None or len(kp) < 30:
        return i, 0, int(see.sum())
    r = np.array([a.response for a in kp]); p = np.array([a.pt for a in kp], np.float64) / up + (x0 - .5 + .5 / up, y0 - .5 + .5 / up) + .5; size = np.array([a.size for a in kp]) / up
    za, zb = at(lo, p), at(hi, p); ok = (za < 1e8) & (zb - za < 0.8); ray = np.c_[(p[:, 0] - G["c"][i][0]) / G["f"][i][0], (p[:, 1] - G["c"][i][1]) / G["f"][i][1], np.ones(len(p))]; X = G["C"][i] + (ray * za[:, None]) @ G["R"][i]
    s = np.flatnonzero(ok)[np.argsort(-r[ok])][:6000]; d = np.sqrt(d[s] / np.maximum(d[s].sum(1, keepdims=True), 1e-9))
    np.savez(G["out"] / "feat" / f"{i}.npz", uv=p[s].astype(np.float32), X=X[s].astype(np.float32), z=za[s].astype(np.float32), size=size[s].astype(np.float32), d=np.round(d * 400).clip(0, 255).astype(np.uint8), see=see)
    return i, len(s), int(see.sum())


def feat(o):
    n = len(np.load(Path(o.out) / "prep.npz")["names"]); todo = [i for i in range(n) if not (Path(o.out) / "feat" / f"{i}.npz").is_file()]; t0 = time.time(); R = []
    with ProcessPoolExecutor(o.workers, initializer=init, initargs=(o.out,)) as ex:
        for r in ex.map(feat_one, todo, chunksize=4):
            R.append(r)
            if len(R) % 100 == 0:
                log(f"{len(R)}/{len(todo)} photos ({time.time() - t0:.0f} s)")
    log(f"{len(R)} photos: details per photo median {int(np.median([r[1] for r in R])) if R else 0}; {sum(r[1] == 0 for r in R)} photos without ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------------------------------------ match
def features(i):
    c = G["cache"]
    if i not in c:
        if len(c) > 160:
            c.pop(next(iter(c)))
        z = np.load(G["out"] / "feat" / f"{i}.npz"); c[i] = {k: z[k] for k in ("uv", "X", "z", "d")}
    return c[i]


def match_pair(t):
    a, b, gate = t; A, B = features(a), features(b); w, h = G["wh"][b]; uv, z = project(b, A["X"]); fb = G["f"][b][0]
    with np.errstate(divide="ignore", invalid="ignore"):
        rad = np.clip(gate * fb / z, 5, 70)
    ia = np.flatnonzero((z > 0.3) & (uv[:, 0] > -20) & (uv[:, 0] < w + 20) & (uv[:, 1] > -20) & (uv[:, 1] < h + 20))
    if len(ia) < 25 or len(B["uv"]) < 25:
        return None
    cell = float(np.quantile(rad[ia], .95)); r = np.minimum(rad[ia], cell); nx, ny = int(w / cell) + 3, int(h / cell) + 3; cb = (B["uv"][:, 1] / cell).astype(int).clip(0, ny - 1) * nx + (B["uv"][:, 0] / cell).astype(int).clip(0, nx - 1); o = np.argsort(cb, kind="stable")
    start = np.searchsorted(cb[o], np.arange(nx * ny + 1)); gx, gy = np.floor(uv[ia, 0] / cell).astype(int), np.floor(uv[ia, 1] / cell).astype(int); I, J = [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            x, y = gx + dx, gy + dy; k = np.flatnonzero((x >= 0) & (x < nx) & (y >= 0) & (y < ny)); c = y[k] * nx + x[k]; n = start[c + 1] - start[c]; k, c, n = k[n > 0], c[n > 0], n[n > 0]
            if len(k):
                e = np.repeat(np.cumsum(n) - n, n); I.append(np.repeat(k, n)); J.append(o[np.repeat(start[c], n) + np.arange(n.sum()) - e])
    if not I:
        return None
    I, J = np.concatenate(I), np.concatenate(J); k = np.hypot(*(B["uv"][J] - uv[ia[I]]).T) < r[I]; I, J = I[k], J[k]
    if len(I) < 25:
        return None
    s = np.concatenate([(A["d"][ia[I[q:q + 200000]]].astype(np.float32) * B["d"][J[q:q + 200000]].astype(np.float32)).sum(1) for q in range(0, len(I), 200000)]) / 160000.0; dd = np.sqrt(np.maximum(2 - 2 * s, 0))
    q = np.lexsort((dd, I)); I, J, dd = I[q], J[q], dd[q]; first = np.r_[True, I[1:] != I[:-1]]; f = np.flatnonzero(first); best_i, best_j, best_d = I[f], J[f], dd[f]; own = np.cumsum(first) - 1
    far = np.hypot(*(B["uv"][J] - B["uv"][best_j[own]]).T) > 3.0; riv = np.full(len(f), 9.0); np.minimum.at(riv, own[far], dd[far])
    q2 = np.lexsort((dd, J)); J2, I2 = J[q2], I[q2]; g = np.r_[True, J2[1:] != J2[:-1]]; back = np.full(len(B["uv"]), -1); back[J2[g]] = I2[g]; ba_ = back[best_j]; mutual = np.hypot(*(A["uv"][ia[ba_]] - A["uv"][ia[best_i]]).T) < 3.0
    ok = mutual & (best_d < 0.72) & (best_d < 0.86 * riv); i, j, d1, rr = ia[best_i[ok]], best_j[ok], best_d[ok], (best_d / np.minimum(riv, 1.2))[ok]
    if len(i) < 14:
        return None
    m = z[i] / fb; off = (B["uv"][j] - uv[i]) * m[:, None]; q = np.c_[np.ones(len(i)), (uv[i] - (w / 2, h / 2)) / w]; rng = np.random.default_rng(0); thr = np.maximum(0.06, 1.8 * m)                 # misses in metres follow one smooth field
    t3 = np.array([rng.choice(len(i), 3, replace=False) for _ in range(240)]); M3 = q[t3]; det = np.abs(np.linalg.det(M3)); t3, M3 = t3[det > 1e-3], M3[det > 1e-3]
    if len(t3) < 5:
        return None
    x = np.linalg.solve(M3, off[t3]); e = np.linalg.norm(np.einsum("nk,skd->snd", q, x) - off[None], axis=2) < thr; e[(np.abs(x[:, 0]) > gate).any(1)] = False; k = e[np.argmax(e.sum(1))]
    for _ in range(2):
        if k.sum() < 10:
            return None
        x = np.linalg.lstsq(q[k], off[k], rcond=None)[0]; res = np.linalg.norm(q @ x - off, axis=1); k = res < thr
    chance = len(i) * float(np.mean((thr / np.maximum(gate, 5 * m)) ** 2))
    chance *= 1 - k.sum() / len(i)                                                                            # wrong matches that land in the band by accident
    if k.sum() < max(10, 2.0 * chance + 3 * math.sqrt(chance) + 8):
        return None
    return np.c_[np.full(k.sum(), a), i[k], np.full(k.sum(), b), j[k], (1000 * rr[k]).astype(int)].astype(np.int32), (a, b, int(k.sum()), len(i), float(np.median(np.linalg.norm(off[k], axis=1))), float(np.median(res[k])))


def pairs_of(o):
    """photos that see the same surface points from similar directions at a similar scale"""
    init(o.out); n = len(G["names"]); S, sc = G["S"], np.array([scene_of(str(x)) for x in G["names"]]); see = np.zeros((n, len(S)), bool); D = np.zeros((n, len(S), 3), np.float32); px = np.zeros((n, len(S)), np.float32)
    for i in range(n):
        f = G["out"] / "feat" / f"{i}.npz"
        if f.is_file():
            see[i] = np.load(f)["see"]
        d = S - G["C"][i]; l = np.linalg.norm(d, axis=1); D[i] = d / l[:, None]; px[i] = G["f"][i][0] / l
    pr = set(); best = defaultdict(list)
    for i in range(n):
        if see[i].sum() < 25:
            continue
        k = np.flatnonzero(see[i]); c = np.einsum("nkd,kd->nk", D[:, k], D[i, k]); s = px[:, k] / px[i, k]; both = see[:, k] & (s > 1 / 2.4) & (s < 2.4); a2 = 26 if np.median(1 / px[i, k]) * G["f"][i][0] > 45 else 38; near, mid = (both & (c > math.cos(math.radians(9)))).sum(1), (both & (c > math.cos(math.radians(a2))) & (c <= math.cos(math.radians(9)))).sum(1)
        near[i] = mid[i] = 0; same = sc == sc[i]; rng = np.random.default_rng(i); j_ = 1 + 0.5 * rng.random(n); lim = max(12, 0.08 * len(k))
        for cnt, sel, cap in ((near, ~same, o.near), (mid, ~same, o.mid), (near, same, 4), (mid, same, 4)):
            v = np.where(sel, cnt, 0) * j_; q = np.argsort(-v)[:cap]; pr |= {(min(i, x), max(i, x)) for x in q if cnt[x] >= lim}
        tot = near + mid
        for x in np.flatnonzero(~same & (tot >= lim)):
            best[tuple(sorted((sc[i], sc[x])))].append((int(tot[x]), min(i, x), max(i, x)))
    for l in best.values():                                                                                  # every two shots that share a view get at least a few pairs
        for _, a, b in sorted(set(l), reverse=True)[:o.per_scene]:
            pr.add((int(a), int(b)))
    return sorted((int(a), int(b)) for a, b in pr), sc


def match(o):
    t0 = time.time(); pr, sc = pairs_of(o); log(f"{len(pr)} pairs, {sum(sc[a] != sc[b] for a, b in pr)} of them between shots ({time.time() - t0:.0f} s)"); R, st = [], []
    with ProcessPoolExecutor(o.workers, initializer=init, initargs=(o.out,)) as ex:
        for q, r in enumerate(ex.map(match_pair, [(a, b, float(max(G["gate"][a], G["gate"][b]))) for a, b in pr], chunksize=24)):
            if r:
                R.append(r[0]); st.append(r[1])
            if (q + 1) % 2500 == 0:
                log(f"{q + 1}/{len(pr)} pairs, {len(R)} tie ({time.time() - t0:.0f} s)")
    m = np.concatenate(R); st = np.array(st); x = np.array([sc[int(a)] != sc[int(b)] for a, b in st[:, :2]]); np.savez(Path(o.out) / "matches.npz", m=m, stats=st, cross=x)
    q = lambda v: " / ".join(f"{100 * w:.1f}" for w in np.quantile(v, [.25, .5, .75, .9]))
    log(f"{len(R)} pairs tie ({x.sum()} between shots), {len(m)} matches; miss before the solve, between shots, 25/50/75/90 %: {q(st[x, 4])} cm; around the smooth field {q(st[x, 5])} cm; within a shot {q(st[~x, 4])} cm ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------------------------------------ solve
def tracks_of(o):
    """matches -> tracks (photo, feature); never two places in one photo; different shots first"""
    out = Path(o.out); z = np.load(out / "matches.npz"); m, n = z["m"], len(G["names"]); fe = [np.load(out / "feat" / f"{i}.npz") if (out / "feat" / f"{i}.npz").is_file() else None for i in range(n)]; cnt = np.array([len(f["uv"]) if f is not None else 0 for f in fe]); st = np.r_[0, np.cumsum(cnt)]
    uv = np.concatenate([f["uv"] for f in fe if f is not None]).astype(np.float64); X = np.concatenate([f["X"] for f in fe if f is not None]).astype(np.float64); own = np.repeat(np.arange(n), cnt); sc = np.array([scene_of(str(x)) for x in G["names"]]); _, sid = np.unique(sc, return_inverse=True)
    p, q = st[m[:, 0]] + m[:, 1], st[m[:, 2]] + m[:, 3]; cross = sid[m[:, 0]] != sid[m[:, 2]]; o_ = np.argsort(m[:, 4] - 150 * cross, kind="stable"); par = {}; mem = {}

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in zip(p[o_].tolist(), q[o_].tolist()):
        for v in (a, b):
            if v not in par:
                par[v] = v; mem[v] = {int(own[v]): [v]}
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        A, B = mem[ra], mem[rb]
        if len(A) < len(B):
            ra, rb, A, B = rb, ra, B, A
        if any(ph in A and np.hypot(*(uv[A[ph][0]] - uv[l[0]])) > 3.0 for ph, l in B.items()):
            continue
        par[rb] = ra
        for ph, l in B.items():
            A.setdefault(ph, []).extend(l)
        del mem[rb]
    return [t for t in mem.values() if len(t) >= 2], uv, X, sid


class Solve:
    """cameras: 7 numbers each (shift right / down (m), dolly (log distance), tilt and pan about the target, roll, zoom); points; robust"""

    def __init__(self, o, T, uv, X, sid):
        n = len(G["names"]); self.R, self.C, self.f, self.c = G["R"].copy(), G["C"].copy(), G["f"].copy(), G["c"].copy(); self.R0, self.C0, self.f0 = self.R.copy(), self.C.copy(), self.f.copy()
        self.ph = np.concatenate([np.fromiter(t, int, len(t)) for t in T]); fi = np.concatenate([[l[0] for l in t.values()] for t in T]); self.pt = np.repeat(np.arange(len(T)), [len(t) for t in T]); self.uv = uv[fi]; self.X = np.array([np.median(X[[l[0] for l in t.values()]], 0) for t in T]); self.Xm = self.X.copy(); self.nt = len(T)
        z = self.cam(self.ph, self.X[self.pt])[:, 2]; self.D = np.array([np.median(z[self.ph == i]) if (self.ph == i).any() else 100.0 for i in range(n)]); m = z / self.f[self.ph, 0]; self.sig = np.hypot(0.7, 0.012 / np.maximum(m, 1e-6)); self.kind = np.zeros(len(self.ph), int); self.names = {}
        self.sp = np.array([o.sig_shift, o.sig_shift, o.sig_dist, math.radians(o.sig_orbit), math.radians(o.sig_orbit), math.radians(o.sig_roll), o.sig_zoom]); self.acc = np.zeros((n, 7)); self.sid = sid; self.ties = []; self.w_click = o.w_click

    def cam(self, ph, X):
        return np.einsum("nij,nj->ni", self.R[ph], X - self.C[ph])

    def add_points(self, names, X, ph, pt, uv, sig):
        """named points (control points) with clicks"""
        self.names.update({k: self.nt + i for i, k in enumerate(names)}); self.X = np.r_[self.X, X]; self.ph = np.r_[self.ph, ph]; self.pt = np.r_[self.pt, self.nt + pt]; self.uv = np.r_[self.uv, uv]; self.sig = np.r_[self.sig, sig]; self.kind = np.r_[self.kind, np.ones(len(ph), int)]

    def residual(self):
        q = self.cam(self.ph, self.X[self.pt]); z = q[:, 2]; f = self.f[self.ph]; c = self.c[self.ph]; return np.c_[f[:, 0] * q[:, 0] / z + c[:, 0] - self.uv[:, 0], f[:, 1] * q[:, 1] / z + c[:, 1] - self.uv[:, 1]], q

    def level(self, use):
        """error level of each photo (1 = as good as expected): its details are weighted by it, so a photo that is still wrong moves itself, not the points"""
        r, q = self.residual(); e = np.where(q[:, 2] > 0.3, np.linalg.norm(r, axis=1) / self.sig, 99.); k = np.flatnonzero(use & (self.kind == 0)); o = k[np.lexsort((e[k], self.ph[k]))]; n = len(self.R); c = np.bincount(self.ph[k], minlength=n); s = np.cumsum(c) - c
        return np.where(c > 0, np.clip(np.where(c > 0, e[o[np.minimum(s + (0.4 * c).astype(int), len(o) - 1)]], 1) / 1.0, 1, 40), 1.0)

    def step(self, scale, use, lam):
        g_ = self.level(use)[self.ph]; g_ = np.where(self.kind == 1, 1.0, g_)
        r, q = self.residual(); x, y, z = q.T; f = self.f[self.ph]; good = use & (z > 0.3); e = np.linalg.norm(r, axis=1) / (self.sig * g_); cut = 2.5 * np.where(self.kind == 1, max(scale, 2.0), scale); w = np.where(good, 1 / (1 + (e / cut) ** 2) ** 2, 0) / (self.sig * g_) ** 2 * np.where(self.kind == 1, self.w_click, 1.0); D = self.D[self.ph]; n, N = len(self.R), len(self.X)
        fz = f / z[:, None]; J = np.zeros((len(r), 2, 7)); a, b = x / z, y / z                                 # d(u, v) / d(x, y, z) = fz * [[1, 0, -a], [0, 1, -b]]
        J[:, 0, 0], J[:, 1, 1] = -fz[:, 0], -fz[:, 1]                                                           # shift right / down
        J[:, 0, 2], J[:, 1, 2] = fz[:, 0] * (-a * D) + f[:, 0] * a, fz[:, 1] * (-b * D) + f[:, 1] * b          # dolly with the magnification kept
        zt = z - D; J[:, 0, 3], J[:, 1, 3] = fz[:, 0] * (-a * y), fz[:, 1] * (-zt - b * y)                       # tilt: d = e_x x (q - T) = (0, -zt, y)
        J[:, 0, 4], J[:, 1, 4] = fz[:, 0] * (zt + a * x), fz[:, 1] * (b * x)                                     # pan: e_y x (q - T) = (zt, 0, -x)
        J[:, 0, 5], J[:, 1, 5] = fz[:, 0] * -y, fz[:, 1] * x                                                     # roll: e_z x q = (-y, x, 0)
        J[:, 0, 6], J[:, 1, 6] = f[:, 0] * a, f[:, 1] * b
        R = self.R[self.ph]; Jp = np.stack([fz[:, 0, None] * (R[:, 0] - a[:, None] * R[:, 2]), fz[:, 1, None] * (R[:, 1] - b[:, None] * R[:, 2])], 1); Jw, Jpw = J * w[:, None, None], Jp * w[:, None, None]
        add = lambda idx, v, m_: np.stack([np.bincount(idx, c_, m_) for c_ in v.reshape(len(idx), -1).T], 1)
        U = add(self.ph, np.einsum("nki,nkj->nij", Jw, J), n).reshape(n, 7, 7); gc = add(self.ph, np.einsum("nki,nk->ni", Jw, r), n); Vp = add(self.pt, np.einsum("nki,nkj->nij", Jpw, Jp), N).reshape(N, 3, 3); gp = add(self.pt, np.einsum("nki,nk->ni", Jpw, r), N); cost = float((np.where(good, np.minimum(e ** 2, (2.5 * scale) ** 2 * e ** 2 / ((2.5 * scale) ** 2 + e ** 2)), 0)).sum())
        U += np.diag(1 / self.sp ** 2)[None]; gc += self.acc / self.sp ** 2; tg = []                              # camera priors; ties between named points
        Vp += np.eye(3)[None] * 1e-2
        for (i, j, s, sg) in self.ties:                                                                       # mirror pairs: X_i - s * X_j = 0; centreline (j < 0): y = 0
            tg.append((i, j, s, sg))
        W = np.einsum("nki,nkj->nij", Jw, Jp); big = 7 * n; tied = sorted({k for t in tg for k in t[:2] if k >= 0}); tix = {k: q_ for q_, k in enumerate(tied)}; free = np.ones(N, bool); free[tied] = False
        Vi = np.zeros_like(Vp); Vi[free] = np.linalg.inv(Vp[free] * (1 + lam * np.eye(3))); g = gc.copy(); WV = np.einsum("nij,njk->nik", W, Vi[self.pt]); g -= add(self.ph, np.einsum("nij,nj->ni", WV, gp[self.pt]), n)
        order = np.argsort(self.pt, kind="stable"); order = order[good[order] & free[self.pt[order]]]; pt = self.pt[order]; s0 = np.searchsorted(pt, np.arange(N)); s1 = np.searchsorted(pt, np.arange(N), side="right"); L = s1 - s0
        import torch                                                                                          # only here: the matching processes do not need it
        Sb = torch.zeros((n * n, 49), dtype=torch.float64); WVt, Wt, pht = torch.from_numpy(WV), torch.from_numpy(W), torch.from_numpy(self.ph)
        for k in range(1, int(L.max()) + 1):                                                                    # tracks of equal length together
            t = np.flatnonzero(L == k); m_ = max(1, 400000 // (k * k))
            for c0 in range(0, len(t), m_):
                ob = torch.from_numpy(order[s0[t[c0:c0 + m_]][:, None] + np.arange(k)]); q_ = len(ob); B = torch.bmm(WVt[ob].reshape(q_, 7 * k, 3), Wt[ob].reshape(q_, 7 * k, 3).transpose(1, 2)); ii = pht[ob]
                Sb.index_add_(0, (ii[:, :, None] * n + ii[:, None, :]).reshape(-1), B.view(q_, k, 7, k, 7).permute(0, 1, 3, 2, 4).reshape(-1, 49), alpha=-1.0)
        S = Sb.view(n, n, 7, 7).permute(0, 2, 1, 3).reshape(big, big).numpy().copy()
        d = np.arange(n)
        for i in range(7):
            for j in range(7):
                S[7 * d + i, 7 * d + j] += U[:, i, j] * (1 + (lam if i == j else 0))
        # the tied points stay as unknowns next to the cameras
        nt = 3 * len(tied); A = np.zeros((big + nt, big + nt)); A[:big, :big] = S; h = np.zeros(big + nt); h[:big] = g.ravel()
        for k in tied:
            a_ = big + 3 * tix[k]; A[a_:a_ + 3, a_:a_ + 3] += Vp[k]; h[a_:a_ + 3] += gp[k]
        ob = np.flatnonzero(~free[self.pt] & good)
        for i in ob:
            a_, b_ = big + 3 * tix[self.pt[i]], 7 * self.ph[i]; A[b_:b_ + 7, a_:a_ + 3] += W[i]; A[a_:a_ + 3, b_:b_ + 7] += W[i].T
        for (i, j, s, sg) in tg:
            a_ = big + 3 * tix[i]; w_ = 1 / np.asarray(sg) ** 2; res = self.X[i] * 1.0
            if j >= 0:
                b_ = big + 3 * tix[j]; res = self.X[i] - s * self.X[j]; A[a_ + np.arange(3), b_ + np.arange(3)] -= w_ * s; A[b_ + np.arange(3), a_ + np.arange(3)] -= w_ * s; A[b_ + np.arange(3), b_ + np.arange(3)] += w_ * s * s; h[b_:b_ + 3] -= w_ * s * res
            A[a_ + np.arange(3), a_ + np.arange(3)] += w_; h[a_:a_ + 3] += w_ * res
        dx = np.linalg.solve(A, -h); dc = dx[:big].reshape(n, 7); dp = np.zeros((N, 3)); rhs = gp + add(self.pt, np.einsum("nij,ni->nj", W, dc[self.ph]), N); dp[free] = -np.einsum("nij,nj->ni", Vi[free], rhs[free])
        for k in tied:
            dp[k] = dx[big + 3 * tix[k]:big + 3 * tix[k] + 3]
        dp *= np.minimum(1, 1.0 / np.maximum(np.linalg.norm(dp, axis=1), 1e-9))[:, None]; self.X = self.X + dp; self.acc += dc
        om = dc[:, [3, 4, 5]]; T = np.c_[np.zeros((n, 2)), self.D]; E = np.array([cv2.Rodrigues(v)[0] for v in om]); Rn = np.einsum("nij,njk->nik", E, self.R); t = np.c_[-dc[:, 0], -dc[:, 1], dc[:, 2] * self.D]
        self.C = self.C + np.einsum("nji,nj->ni", Rn, np.einsum("nij,nj->ni", E, T) - T - t); self.R = np.array([np.linalg.qr(x_)[0] @ np.diag(np.sign(np.diag(np.linalg.qr(x_)[1]))) for x_ in Rn]); self.f = self.f * np.exp(dc[:, 6] + dc[:, 2])[:, None]
        return cost, float(np.median(np.linalg.norm(dp[free], axis=1))), float(np.quantile(np.linalg.norm(dc[:, :2], axis=1), .9))


def similarity(a, b, scale=0.10, rounds=30):
    """robust b = s R a + t"""
    w = np.ones(len(a))
    for _ in range(rounds):
        ma, mb = np.average(a, 0, w), np.average(b, 0, w); A, B = a - ma, b - mb; U, S, Vt = np.linalg.svd((B * w[:, None]).T @ A); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ D @ Vt; s = (S * np.diag(D)).sum() / (w * (A ** 2).sum(1)).sum(); r = np.linalg.norm(B - s * A @ R.T, axis=1); w = 1 / (1 + (r / scale) ** 2) ** 2
    return s, R, mb - s * R @ ma, r


def miss(S, X, sel):
    """error of the observations sel in cm at the ship, for points X"""
    q = S.cam(S.ph[sel], X[S.pt[sel]]); f = S.f[S.ph[sel]]; c = S.c[S.ph[sel]]; r = np.c_[f[:, 0] * q[:, 0] / q[:, 2] + c[:, 0] - S.uv[sel, 0], f[:, 1] * q[:, 1] / q[:, 2] + c[:, 1] - S.uv[sel, 1]]; return 100 * np.linalg.norm(r, axis=1) * q[:, 2] / f[:, 0]


def triangulate(S, pts, rounds=6):
    """held-back tracks: their points from the cameras as they are now (robust); returns X"""
    k = np.isin(S.pt, pts); ph, pt, uv, sig = S.ph[k], S.pt[k], S.uv[k], S.sig[k]; ray = np.c_[(uv[:, 0] - S.c[ph, 0]) / S.f[ph, 0], (uv[:, 1] - S.c[ph, 1]) / S.f[ph, 1], np.ones(len(uv))]; d = np.einsum("nji,nj->ni", S.R[ph], ray); d /= np.linalg.norm(d, axis=1)[:, None]; C = S.C[ph]; X = S.X.copy(); N = len(X); w = np.ones(len(ph))
    P = np.eye(3)[None] - np.einsum("ni,nj->nij", d, d)
    for _ in range(rounds):
        z = np.einsum("ni,ni->n", X[pt] - C, d); m = np.maximum(z, 1) / S.f[ph, 0] * sig; e = np.linalg.norm(np.einsum("nij,nj->ni", P, X[pt] - C), axis=1) / m; w = 1 / (1 + (e / 3) ** 2) ** 2 / m ** 2
        A = np.stack([np.bincount(pt, v, N) for v in (P * w[:, None, None]).reshape(-1, 9).T], 1).reshape(N, 3, 3); b = np.stack([np.bincount(pt, v, N) for v in (np.einsum("nij,nj->ni", P, C) * w[:, None]).T], 1); A[pts] += np.eye(3) * 1e-3; b[pts] += 1e-3 * X[pts]; X[pts] = np.linalg.solve(A[pts], b[pts][..., None])[..., 0]
    return X


def solve(o):
    init(o.out); t0 = time.time(); T, uv, X, sid = tracks_of(o); ns = np.array([len({sid[p] for p in t}) for t in T]); nl = np.array([len(t) for t in T]); log(f"{len(T)} tracks, {(ns > 1).sum()} through more than one shot, {(ns > 3).sum()} through more than three ({time.time() - t0:.0f} s)")
    tph, tpt = np.concatenate([np.fromiter(t, int, len(t)) for t in T]), np.repeat(np.arange(len(T)), nl); tx = np.array([X[next(iter(t.values()))[0]] for t in T]); d = G["C"][tph] - tx[tpt]; d /= np.linalg.norm(d, axis=1)[:, None]; mean = np.stack([np.bincount(tpt, d[:, a]) for a in range(3)], 1); mean /= np.linalg.norm(mean, axis=1)[:, None]; lo = np.ones(len(T)); np.minimum.at(lo, tpt, (d * mean[tpt]).sum(1)); wide = np.degrees(2 * np.arccos(np.clip(lo, -1, 1)))
    pri = np.minimum(ns, 6) * 100 + np.minimum(wide, 60) * o.wide + np.minimum(nl, 30) + np.random.default_rng(0).random(len(T)); have = np.zeros(len(G["names"]), int); keep = []
    for i in np.argsort(-pri):                                                                               # the best tracks until every photo has enough
        p = list(T[i])
        if (nl[i] >= 3 or ns[i] >= 2) and min(have[p]) < o.per_photo and len(keep) < o.max_tracks:
            keep.append(i); have[p] += 1
    T = [T[i] if len(T[i]) <= o.max_len else dict(list(T[i].items())[:o.max_len]) for i in keep]; S = Solve(o, T, uv, X, sid); log(f"{len(T)} tracks used (seen over {np.median(wide[keep]):.0f} deg, median; {(wide[keep] > 40).sum()} over more than 40), {len(S.ph)} places; per photo median {int(np.median(have))}, {int((have < 30).sum())} photos with fewer than 30 ({time.time() - t0:.0f} s)")
    hold = np.random.default_rng(1).random(len(T)) < o.test; hold &= np.array([len({sid[p] for p in t}) for t in T]) > 1; hp = np.flatnonzero(hold)
    # the user's clicks on control points, mirror pairs, centreline
    import tools_points_cameras as PC
    from step4_anchored_ba import ascii_name
    pts = {r["point"]: [float(r["x"]), float(r["y"]), float(r["z"])] for r in csv.DictReader(open(BA / "ba-points.csv", encoding="utf-8"))}; idx = {str(n): i for i, n in enumerate(G["names"])}; nm = sorted(pts, key=lambda s: int(s.split()[1])); ip = {k: i for i, k in enumerate(nm)}; cl = []
    for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8")):
        n, p = ascii_name(Path(r[0]).name), r[1]
        if n in idx and p in ip:
            u, v = PC.rectify(n, float(r[2]), float(r[3])); cl.append((idx[n], ip[p], u, v))
    cl = np.array(cl); m_ = np.linalg.norm(np.array([pts[k] for k in nm])[cl[:, 1].astype(int)] - S.C[cl[:, 0].astype(int)], axis=1) / S.f[cl[:, 0].astype(int), 0]; S.add_points(nm, np.array([pts[k] for k in nm]), cl[:, 0].astype(int), cl[:, 1].astype(int), cl[:, 2:4], np.hypot(o.sig_click, 0.03 / m_))
    S.ties = [(S.names[f"point {a}"], S.names[f"point {b}"], np.array([1, -1, 1.0]), (o.sig_mirror,) * 3) for a, b in MIRROR if f"point {a}" in S.names and f"point {b}" in S.names] + [(S.names[f"point {a}"], -1, None, (1e3, o.sig_mirror, 1e3)) for a in CENTRE if f"point {a}" in S.names]
    trk = S.kind == 0; hc = ~trk & (np.random.default_rng(2).random(len(S.ph)) < o.test); use = ~(np.isin(S.pt, hp) & trk) & ~hc; hci = np.flatnonzero(hc); q = lambda v: " / ".join(f"{w:.1f}" for w in np.quantile(v, [.25, .5, .75, .9])); log(f"{len(cl)} clicks on {len(nm)} points, {len(S.ties)} mirror / centreline ties; {len(hp)} tracks held back")
    multi = np.array([len({sid[p] for p in t}) for t in T]) > 1; before = triangulate(S, np.arange(len(T))); eb = miss(S, before, np.flatnonzero(trk & np.isin(S.pt, np.flatnonzero(multi)))); hs = np.flatnonzero(np.isin(S.pt, hp) & trk); hb = miss(S, before, hs); cb = miss(S, S.X, np.flatnonzero(~trk))
    log(f"before: tracks through several shots {q(eb)} cm (25/50/75/90 %), held back {q(hb)}, clicks {q(cb)}" + (f", {len(hci)} clicks held back" if len(hci) else "")); S.X[:len(T)] = before[:len(T)]; sch = [float(v) for v in o.sched.split(",")] + [1.0] * o.iters
    for it, s in enumerate(sch):
        c, dp, dc = S.step(s, use, 1e-4)
        if it % 3 == 2 or it == len(sch) - 1:
            ea = miss(S, S.X, np.flatnonzero(use & trk)); log(f"step {it + 1:2d}: width {s}, cost {c:.0f}, points move {100 * dp:.2f} cm, cameras (90 %) {100 * dc:.2f} cm; tracks {q(ea)} cm, clicks {q(miss(S, S.X, np.flatnonzero(~trk & use)))}" + (f", held-back clicks {q(miss(S, S.X, hci))}" if len(hci) else "") + f" ({time.time() - t0:.0f} s)")
        if it > 11 and dp < 2e-4 and dc < 2e-3:
            break
    k = np.flatnonzero(multi & ~hold); s_, R_, t_, r_ = similarity(S.X[k], S.Xm[k], 0.15); rv = np.degrees([R_[2, 1] - R_[1, 2], R_[0, 2] - R_[2, 0], R_[1, 0] - R_[0, 1]]) / 2; c_ = np.array([48.0, 0, 11]); log(f"put back in the run's frame (scale and place are free in the solve): scale {s_:.4f}, turn {np.round(rv, 2)} deg, move {np.round(100 * (s_ * R_ @ c_ + t_ - c_), 1)} cm at midship; the shape differs from the run's mesh by 25/50/75/90 % {q(100 * r_)} cm")
    S.X, S.C, S.R = s_ * S.X @ R_.T + t_, s_ * S.C @ R_.T + t_, S.R @ R_.T; S.D = S.D * s_
    after = triangulate(S, hp) if len(hp) else S.X; log(f"held back, with the new cameras: {q(miss(S, after, hs))} cm (before {q(hb)})")
    np.savez(Path(o.out) / f"{o.name}.npz", names=G["names"], R=S.R, C=S.C, f=S.f, c=S.c, wh=G["wh"], acc=S.acc, D=S.D, X=S.X, ntracks=len(T), ph=S.ph, pt=S.pt, uv=S.uv, sig=S.sig, kind=S.kind, hold=hold, cp=np.array(nm))
    log(f"wrote {Path(o.out) / (o.name + '.npz')} ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------------------------------------ dense, write
def dense(o):
    """every matched detail as a measured point: position from the solved cameras, error per axis -> <out>/<name>_points.npz"""
    init(o.out); t0 = time.time(); q = np.load(Path(o.out) / f"{o.name}.npz"); T, uv, X, sid = tracks_of(o); T = [t for t in T if len(t) >= 3]; G["R"], G["C"], G["f"] = q["R"], q["C"], q["f"]; o.max_len = 10 ** 6
    S = Solve(o, T, uv, X, sid); N = len(T); S.X = triangulate(S, np.arange(N), 10); r, z = S.residual(); e = np.linalg.norm(r, axis=1); ok = (e < 2.5) & (z[:, 2] > 0.3); m = z[:, 2] / S.f[S.ph, 0]; ok &= np.bincount(S.ph[ok], minlength=len(S.R))[S.ph] >= 20
    n_in = np.bincount(S.pt[ok], minlength=N); n_all = np.bincount(S.pt, minlength=N); ns = np.zeros(N, int); pr = np.unique(np.c_[S.pt[ok], sid[S.ph[ok]]], axis=0); np.add.at(ns, pr[:, 0], 1)
    d = np.einsum("nji,nj->ni", S.R[S.ph], np.c_[z[:, :2] / z[:, 2:], np.ones(len(z))]); d /= np.linalg.norm(d, axis=1)[:, None]; P = np.eye(3)[None] - np.einsum("ni,nj->nij", d, d); w = np.where(ok, 1 / (0.9 * m) ** 2, 0)       # about 0.9 px per photo ...
    A = np.stack([np.bincount(S.pt, v, N) for v in (P * w[:, None, None]).reshape(-1, 9).T], 1).reshape(N, 3, 3); w2 = np.where(ok, 1 / ((0.9 * m) ** 2 * np.maximum(np.bincount(np.unique(np.c_[S.pt, sid[S.ph]], axis=0, return_inverse=True)[1].ravel())[np.unique(np.c_[S.pt, sid[S.ph]], axis=0, return_inverse=True)[1].ravel()], 1)), 0)
    B = np.stack([np.bincount(S.pt, v, N) for v in (P * w2[:, None, None]).reshape(-1, 9).T], 1).reshape(N, 3, 3); C = np.linalg.inv(B + np.eye(3) * 1e-2); sd = np.sqrt(np.maximum(np.einsum("nii->ni", C), 0) + 0.005 ** 2)              # ... but frames of one shot share their error: they count as one
    err = np.sqrt(np.bincount(S.pt[ok], e[ok] ** 2, N) / np.maximum(n_in, 1)); good = (n_in >= 3) & (n_in >= 0.5 * n_all) & (sd.max(1) < 1.0); lg = lambda v: " / ".join(f"{w_:.1f}" for w_ in np.quantile(v, [.25, .5, .75, .9]))
    k = good[S.pt] & ok; o_ = np.flatnonzero(k)[np.argsort(S.pt[k], kind="stable")]; new = np.cumsum(good) - 1
    np.savez(Path(o.out) / f"{o.name}_points.npz", X=S.X[good], sd=sd[good], inliers=n_in[good], scenes=ns[good], err=err[good], op=new[S.pt[o_]], oc=S.ph[o_], ouv=S.uv[o_].astype(np.float32), names=G["names"])
    log(f"{good.sum()} of {N} details measured; {(ns[good] > 1).sum()} from more than one shot; error in the worst direction 25/50/75/90 %: {lg(100 * sd[good].max(1))} cm, in the best {lg(100 * sd[good].min(1))} ({time.time() - t0:.0f} s)")


def write(o):
    """BA folder with the solved cameras (the others keep BA12's), the measured details as tie points, control points of the solve"""
    import shutil
    import subprocess
    from ba_numpy import R_to_quat
    new = Path(o.ba_out); assert not new.exists() or not any(new.iterdir()), f"{new} is not empty"
    (new / "realityscan/input").mkdir(parents=True, exist_ok=True); q, z = ({k: f[k] for k in f.files} for f in (np.load(Path(o.out) / f"{o.name}.npz"), np.load(Path(o.out) / f"{o.name}_points.npz"))); at = {str(n): i for i, n in enumerate(q["names"])}; inp = BA / "realityscan/input"  # arrays loaded once: an open .npz decompresses at every access
    L = open(inp / "images.txt", encoding="utf-8").read().splitlines(); head, body = [l for l in L if l.startswith("#")], [l for l in L if not l.startswith("#")]; cam, iid, out = {}, {}, []; by = np.argsort(z["oc"], kind="stable"); oc = z["oc"][by]; s0, s1 = np.searchsorted(oc, np.arange(len(at))), np.searchsorted(oc, np.arange(len(at)), side="right"); idx2d = np.zeros(len(oc), int)
    for h in body[0::2]:
        p = h.split(maxsplit=9); n = p[9].strip(); i = at.get(n); iid[n] = p[0]
        if i is None:
            out += [h, ""]; continue
        R, C = q["R"][i], q["C"][i]; t = -R @ C; Q = R_to_quat(R); Q = Q if Q[0] >= 0 else -Q; cam[p[8]] = (q["f"][i], q["c"][i]); k = by[s0[i]:s1[i]]; idx2d[k] = np.arange(len(k))
        out += [" ".join([p[0]] + [repr(float(v)) for v in (*Q, *t)] + [p[8], n]), " ".join(f"{u:.2f} {v:.2f} {a + 1}" for (u, v), a in zip(z["ouv"][k].tolist(), z["op"][k].tolist()))]
    open(new / "realityscan/input/images.txt", "w", encoding="utf-8", newline="\n").write("\n".join(head + out) + "\n")
    with open(new / "realityscan/input/cameras.txt", "w", encoding="utf-8", newline="\n") as f:
        for l in open(inp / "cameras.txt", encoding="utf-8").read().splitlines():
            p = l.split()
            if p and not l.startswith("#") and p[0] in cam:
                p[4:8] = [repr(float(v)) for v in (*cam[p[0]][0], *cam[p[0]][1])]; l = " ".join(p)
            f.write(l + "\n")
    op = z["op"]; a0, a1 = np.searchsorted(op, np.arange(len(z["X"]))), np.searchsorted(op, np.arange(len(z["X"])), side="right"); ids = [iid[str(n)] for n in z["names"]]
    with open(new / "realityscan/input/points3D.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("# details matched between shots (tools_ship_ba.py dense): POINT3D_ID X Y Z R G B ERROR (IMAGE_ID POINT2D_IDX)\n")
        for j, (x, y, w_) in enumerate(z["X"].tolist()):
            f.write(f"{j + 1} {x!r} {y!r} {w_!r} 128 128 128 {float(z['err'][j]):.4f} " + " ".join(f"{ids[z['oc'][k]]} {idx2d[k]}" for k in range(a0[j], a1[j])) + "\n")
    cp = {str(n): q["X"][int(q["ntracks"]) + i] for i, n in enumerate(q["cp"])}; rs = list(csv.DictReader(open(BA / "ba-points.csv", encoding="utf-8")))
    with open(new / "ba-points.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0])); w.writeheader(); [r.update(zip("xyz", (f"{v:.4f}" for v in cp[r["point"]]))) for r in rs if r["point"] in cp]; w.writerows(rs)
    (new / "rhino").mkdir(exist_ok=True); shutil.copy(BA / "rhino/ba12_to_rhino.json", new / "rhino/ba12_to_rhino.json")
    for d in ("dense/images", "fusion-masks-orig"):
        (new / d).parent.mkdir(parents=True, exist_ok=True); subprocess.run(["cmd", "/c", "mklink", "/J", str((new / d).resolve()), str((BA / d).resolve())], check=True, stdout=subprocess.DEVNULL)
    (new / "README.txt").write_text(f"cameras of tools_ship_ba.py ({o.out}/{o.name}.npz) for {len(cam)} photos, BA12's for the others; points3D.txt = matched details; dense/images and fusion-masks-orig are junctions to BA12 (remove with rmdir, never recursively)\n", encoding="utf-8"); log(f"wrote {new}: {len(cam)} new cameras, {len(z['X'])} points, {len(cp)} control points")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prep", "feat", "match", "solve", "dense", "write"]); ap.add_argument("--ba-out", default="work-rs-data2/control-mesh-ba13", help="write: the new BA folder"); ap.add_argument("--out", default="work-rs-data2/ship-ba"); ap.add_argument("--run", default="work-rs-data2/shipsdf/run31"); ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--step", type=float, default=0.05, help="prep: spacing of the surface points (m)"); ap.add_argument("--gate", type=float, default=0.7, help="match: how far from its predicted place a detail may be (m)")
    ap.add_argument("--near", type=int, default=12); ap.add_argument("--mid", type=int, default=12); ap.add_argument("--per-scene", type=int, default=5)
    ap.add_argument("--extra", help="prep: photos placed by tools_ship_ba_recover.py (.npz)"); ap.add_argument("--start", help="prep: an earlier solve (.npz) to start from"); ap.add_argument("--reuse", help="prep: folder of the earlier round, its details are used again"); ap.add_argument("--gate-tight", type=float, default=0.35, help="prep: search width (m) for photos that fit in the earlier solve")
    ap.add_argument("--sched", default="6,5,4,3,2.5,2,1.6,1.3,1.1", help="solve: error width of the first steps")
    ap.add_argument("--name", default="ba13"); ap.add_argument("--test", type=float, default=0.0); ap.add_argument("--iters", type=int, default=10); ap.add_argument("--per-photo", type=int, default=300); ap.add_argument("--max-tracks", type=int, default=45000); ap.add_argument("--max-len", type=int, default=40)
    ap.add_argument("--sig-shift", type=float, default=0.6); ap.add_argument("--sig-dist", type=float, default=0.10); ap.add_argument("--sig-orbit", type=float, default=2.0); ap.add_argument("--sig-roll", type=float, default=1.0); ap.add_argument("--sig-zoom", type=float, default=0.03); ap.add_argument("--sig-mirror", type=float, default=0.03)
    ap.add_argument("--w-click", type=float, default=8.0, help="solve: weight of the user's clicks (they join views that share no details)"); ap.add_argument("--sig-click", type=float, default=1.5, help="solve: error of a click (px)"); ap.add_argument("--wide", type=float, default=8.0, help="solve: how much details seen from wide angles come first")
    o = ap.parse_args(); {"prep": prep, "feat": feat, "match": match, "solve": solve, "dense": dense, "write": write}[o.cmd](o)


if __name__ == "__main__":
    main()
