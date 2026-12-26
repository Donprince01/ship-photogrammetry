"""Where does one look straight THROUGH the ship?  (25 Dec 2026)

The photo masks count everything inside the ship's outline as ship, also the bright sky seen through the lifeboat bay, between the bars of the ladder rack, under the
cranes and through the forward walkways. Training was therefore told that a white surface stands there, and closed those places.
Per photo this compares the pixels inside the outline with that photo's own background just outside it (sky, forest, water: up to 5 colour groups). A pixel shows the
background when its colour lies in one of these groups AND that group's colour does not occur on the ship's plain hull plating in the same photo (a grey sky behind a grey-white
ship cannot be told apart: such groups are not used). Only patches of some size count, and only inside the detailed areas.

  open     sure: far from the plating's colours, smooth like the background itself -> training may use it as proof that nothing stands on this line of sight
  unknown  could be background (colour alike, or right beside an open patch)     -> training leaves the pixel out

usage (PYTHONPATH=.):
  python tools_ship_through.py --out work-rs-data2/shipsdf/run36_inputs/through.npz [--side 1600] [--every 1] [--threads 3] [--sheet eval/through.jpg --names a.jpg,b.jpg]
file: names, shape (h, w at the training scale), start/n per photo, open_idx, unknown_idx (flat pixel numbers)"""
import argparse, json, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import tools_ship_points as SP

BA = Path("work-rs-data2/control-mesh-ba13"); IN = Path("work-rs-data2/shipsdf/run32_inputs"); log = lambda s: print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)
# areas where one can look through the ship at all (ship frame, m): the recesses, everything above the decks around cranes, davits, mast and rails
BOX = {**SP.RECESS, "aft": (-1, 37, -9.5, 9.5, 7.6, 17.5), "over_bay": (26, 47, -9.5, 9.5, 14.5, 19), "fwd_house": (58, 76, -9.5, 9.5, 15.8, 23), "compass": (42, 66, -9.5, 9.5, 20.5, 40), "bow": (70, 99, -9.5, 9.5, 15.8, 20)}


# shares of the training rays (tools_shipsdf.py --through-rays) per area; a line counts for the first area it passes
SHARE = [("port walkway", .16, (58, 76, 5, 9.5, 15.8, 19)), ("stbd walkway", .16, (58, 76, -9.5, -5, 15.8, 19)), ("lifeboat bay", .06, (36, 46.5, 4.5, 9.5, 9.8, 15.6)), ("stbd boat bay", .12, (24, 47, -9.5, -4, 7, 15.6)), ("aft deck and cranes", .18, (-2, 27, -9.5, 9.5, 7.3, 18)), ("house aft side", .07, (26, 45, -9.5, 9.5, 14, 21)), ("forecastle, davits", .10, (58, 100, -9.5, 9.5, 15.8, 23)), ("mast, compass deck", .15, (40, 66, -9.5, 9.5, 21, 41))]


# logos and captions laid over the video (share of width and height: x0, x1, y0, y1): never colours of the ship, never sky
OVERLAY = {"_s09kXATX3o_s015": (.074, .200, .404, .650), "7Zu2H4cpkBQ_s000": (.462, 1.0, .205, .365)}


def overlay(c, r):
    """the pixels of a logo or caption become `unknown`: training leaves them out"""
    for pre, (x0, x1, y0, y1) in OVERLAY.items():
        if r is None or not c["name"].startswith(pre): continue
        H, W = r["shape"]; b = (slice(int(y0 * H), int(np.ceil(y1 * H))), slice(int(x0 * W), int(np.ceil(x1 * W))))
        if pre[0] == "7":                                                   # the dark blue caption box is not in all frames
            im = cv2.resize(cv2.imdecode(np.fromfile(str(BA / "dense/images" / c["name"]), np.uint8), 1), (W, H), interpolation=cv2.INTER_AREA)[b]
            if ((im[..., 0] > 60) & (im[..., 0] < 140) & (im[..., 1] < 30) & (im[..., 2] < 30)).mean() < .3: continue
        a = np.zeros((H, W), bool); a[b] = True; a = np.flatnonzero(a).astype(np.int32); r["open"] = np.setdiff1d(r["open"], a); r["unknown"] = np.union1d(r["unknown"], a).astype(np.int32); r["note"] = r["note"] + " logo or caption left out"
    return r


def weights(cams, R):
    """drawing weight of every open pixel: areas by SHARE, within an area the shots by the square root of their pixels"""
    A, S = [], []
    for c, r in zip(cams, R):
        k = r["open"]; H, W = r["shape"]; s = W / c["w"]; R_, t = np.asarray(c["R"]), np.asarray(c["t"]); O = -R_.T @ t; d = np.stack([((k % W + .5) / s - c["cx"]) / c["fx"], ((k // W + .5) / s - c["cy"]) / c["fy"], np.ones(len(k))], 1) @ R_; a = np.full(len(k), len(SHARE))
        for j in range(len(SHARE) - 1, -1, -1): b = np.array(SHARE[j][2], float).reshape(3, 2); p, q = (b[:, 0] - O) / d, (b[:, 1] - O) / d; near = np.maximum(np.minimum(p, q).max(1), .3); a[np.maximum(p, q).min(1) > near + .5] = j
        A.append(a); S += [re.sub(r"_\d+\.jpg$", "", c["name"])] * len(k)
    a = np.concatenate(A); _, sh = np.unique(np.array(S), return_inverse=True); w = np.zeros(len(a)); print("see-through pixels per area (shots): " + ", ".join(f"{SHARE[j][0]} {int((a == j).sum())} ({len(np.unique(sh[a == j]))})" for j in range(len(SHARE))))
    for j, (_, part, _) in enumerate(SHARE):
        q = np.flatnonzero(a == j)
        if len(q): n = np.bincount(sh[q])[sh[q]]; v = 1 / np.sqrt(n); w[q] = part * v / v.sum()
    return a.astype(np.int8), (w / w.sum()).astype(np.float32)


def hull_points():
    """points on the plain side plating (from the solve's flat patches), with the outward normal: their pixels show what the ship's own colour is in a photo"""
    z = np.load("work-rs-data2/shipsdf/run34_inputs/ties_run34.npz"); X, n = z["X"].astype(float), z["n"].astype(float); k = (np.abs(n).sum(1) > 0) & (z["eff"] < .06) & (X[:, 0] > 8) & (X[:, 0] < 92) & (X[:, 2] > 7.4) & (X[:, 2] < 21) & (np.abs(n[:, 1]) > .8)
    for b in SP.RECESS.values(): b = np.array(b); k &= ~((X > b[::2] - .3) & (X < b[1::2] + .3)).all(1)
    D = (np.abs(z["n"]).sum(1) > 0) & (z["eff"] < .06) & (np.abs(z["n"][:, 2]) > .9); d, dn = z["X"][D].astype(float), z["n"][D].astype(float); dn *= np.sign(dn[:, 2])[:, None]
    X, n = X[k], n[k]; n *= np.sign(n[:, 1] * X[:, 1])[:, None]; r = np.random.default_rng(0); a, b = r.permutation(len(X))[:12000], r.permutation(len(d))[:12000]; return X[a], n[a], d[b], dn[b]


def core():
    """the solid core of the ship (the user's own 12CL model, 15 cm smaller, with the space emptied that sight lines proved open): no line can pass right through it"""
    z = np.load("work-rs-data2/shipsdf/run34_inputs/prior_run34b.npz"); return z["grid"], z["org"].astype(float), float(z["step"])


def through_core(K, c, s, W, idx):
    """how deep (m, negative) the lines of these pixels go into the core"""
    g, org, st = K; R, t = np.asarray(c["R"]), np.asarray(c["t"]); C = -R.T @ t; u, v = (idx % W + .5) / s, (idx // W + .5) / s; d = np.stack([(u - c["cx"]) / c["fx"], (v - c["cy"]) / c["fy"], np.ones(len(u))], 1) @ R; d /= np.linalg.norm(d, axis=1, keepdims=True); n = np.array(g.shape); a, b = (org - C) / d, (org + st * (n - 1) - C) / d; near, far = np.maximum(np.minimum(a, b).max(1), .5), np.maximum(a, b).min(1); out = np.full(len(idx), 9.0)
    for k in range(0, len(idx), 3000):
        q = slice(k, k + 3000); m = int(np.ceil(max((far[q] - near[q]).max(), .2) / .1)); T = near[q][:, None] + np.arange(m)[None] * .1; X = C + d[q][:, None] * T[..., None]; i = np.rint((X - org) / st).astype(int); ok = ((i >= 0) & (i < n)).all(-1) & (T < far[q][:, None]); i = np.clip(i, 0, n - 1); out[q] = np.where(ok, g[i[..., 0], i[..., 1], i[..., 2]], 9.0).min(1)
    return out


def groups(P, k=5, seed=0):
    """colour groups of the background sample P (n, 3 Lab): mean, inverse covariance, share"""
    cv2.setRNGSeed(seed); P = P.astype(np.float32); _, lab, _ = cv2.kmeans(P, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, .5), 2, cv2.KMEANS_PP_CENTERS); out = []
    for j in range(k):
        q = P[lab[:, 0] == j]
        if len(q) < .03 * len(P): continue
        m = np.median(q, 0); d = np.linalg.norm(q - m, axis=1); q = q[d <= np.percentile(d, 90)]; S = np.cov(q.T) + np.diag([4.0, 1.5, 1.5]); out.append((m, np.linalg.inv(S), len(q) / len(P)))
    return out


def near(L, g): d = L - g[0]; return np.einsum("...i,ij,...j->...", d, g[1], d)


def photo(c, side, erode, K, HX, HN, DX, DN, want=False):
    im = cv2.imdecode(np.fromfile(str(BA / "dense/images" / c["name"]), np.uint8), 1); m = cv2.imread(str(BA / "fusion-masks-orig" / (c["name"] + ".png")), 0)
    if im is None or m is None: return None
    s = min(1.0, side / max(c["w"], c["h"])); W, H = max(1, round(c["w"] * s)), max(1, round(c["h"] * s)); e = erode.get(c["name"], 3.5)
    if e > 0: m = np.where(cv2.distanceTransform((m >= 128).astype(np.uint8), cv2.DIST_L2, 5) > e, 255, 0).astype(np.uint8)
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA); m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA); ins = m >= 200; none = dict(shape=(H, W), open=np.zeros(0, np.int32), unknown=np.zeros(0, np.int32), note="")
    if ins.sum() < 2000: return none
    L = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB); L = cv2.GaussianBlur(L, (0, 0), .7); R, t, C = np.asarray(c["R"]), np.asarray(c["t"]), -np.asarray(c["R"]).T @ np.asarray(c["t"])
    def proj(X): q = X @ R.T + t; z = np.maximum(q[:, 2], 1e-3); return (c["fx"] * q[:, 0] / z + c["cx"]) * s, (c["fy"] * q[:, 1] / z + c["cy"]) * s, q[:, 2]
    # the areas where looking through is possible
    area = np.zeros((H, W), np.uint8)
    for b in BOX.values():
        b = np.array(b, float).reshape(3, 2); P = np.array([[x, y, z] for x in b[0] for y in b[1] for z in b[2]]); u, v, z = proj(P)
        if (z < .5).any(): continue
        cv2.fillConvexPoly(area, cv2.convexHull(np.stack([u, v], 1).clip(-1e5, 1e5).astype(np.int32)), 1)
    if not area.any(): return none
    # background just outside the outline: a belt of 6 to 90 px around the ship
    big = cv2.dilate(ins.astype(np.uint8), np.ones((13, 13), np.uint8)); belt = (cv2.dilate(ins.astype(np.uint8), np.ones((181, 181), np.uint8)) > 0) & (big == 0); ys, xs = np.nonzero(belt)
    if len(ys) < 1500: return {**none, "note": "no background around the ship"}
    r = np.random.default_rng(0); k = r.permutation(len(ys))[:40000]; G = groups(L[ys[k], xs[k]])
    # the plating's own colours in this photo
    f = ((C - HX) * HN).sum(1) / np.linalg.norm(C - HX, axis=1) > .25; u, v, z = proj(HX[f]); q = (z > .5) & (u > 1) & (v > 1) & (u < W - 2) & (v < H - 2); u, v = u[q].astype(int), v[q].astype(int); q = ins[v, u]; hull = L[v[q], u[q]]
    f = ((C - DX) * DN).sum(1) / np.linalg.norm(C - DX, axis=1) > .12; u, v, z = proj(DX[f]); q = (z > .5) & (u > 1) & (v > 1) & (u < W - 2) & (v < H - 2); u, v = u[q].astype(int), v[q].astype(int); q = ins[v, u]; deck = L[v[q], u[q]]
    if len(hull) < 60: return {**none, "note": "no plain plating in view"}
    light = np.percentile(hull[:, 0], 85)
    sd = cv2.blur(L[:, :, 0] ** 2, (5, 5)) - cv2.blur(L[:, :, 0], (5, 5)) ** 2; sd = np.sqrt(np.maximum(sd, 0)); where = ins & (area > 0); open_, unk, used, seen = np.zeros((H, W), bool), np.zeros((H, W), bool), [], []
    for g in G:
        on_hull = (near(hull, g) < 16).mean(); on_deck = (near(deck, g) < 16).mean() if len(deck) >= 60 else 0; d = near(L, g); dark = g[0][0] < .6 * light and np.hypot(*g[0][1:]) < 18; seen.append((g[0].round(0).tolist(), round(float(g[2]), 2), round(float(on_hull), 3), round(float(on_deck), 3), bool(dark)))
        if on_hull > (.08 if dark else .02) or on_deck > .05: continue      # this background colour also occurs on the plating or the decks: says nothing
        calm = np.percentile(sd[belt & (d < 9)], 80) if (belt & (d < 9)).sum() > 200 else 0; used.append((g[0].round(0).tolist(), round(float(g[2]), 2), round(float(on_hull), 3)))
        unk |= where & (d < (9 if dark else 14))
        if not dark: open_ |= where & (d < 7) & (sd <= max(calm, 1.0) * 1.5)  # a dark background (forest, night) looks like a shadow: never a proof
    if not used: return {**none, "note": "background like the ship", "seen": seen}
    open_ = cv2.morphologyEx(open_.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(open_, connectivity=4); keep = st[:, cv2.CC_STAT_AREA] >= 20; keep[0] = False; open_ = keep[lab]; unk |= cv2.dilate(open_.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; unk &= ins & ~open_
    k = np.flatnonzero(open_)
    if len(k):                                                              # lines right through the solid ship: the colour misled
        bad = through_core(K, c, s, W, k) < -.3
        if bad.mean() > .05: return {**none, "note": "lines right through the solid ship", "seen": seen}
        wrong = np.unique(lab.ravel()[k[bad]]); w = np.isin(lab, wrong[wrong > 0]) & open_; open_ &= ~w; unk &= ~cv2.dilate(w.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    out = dict(shape=(H, W), open=np.flatnonzero(open_).astype(np.int32), unknown=np.flatnonzero(unk).astype(np.int32), note=str(used), seen=seen)
    if want: out.update(im=im, ins=ins, area=area)
    return out


def main(o):
    erode = {}
    for l in open(IN / "mask_growth_ba13.tsv", encoding="utf-8"):
        f = l.rstrip("\n").split("\t")
        if len(f) >= 2: erode[f[0]] = float(np.clip(-float(f[1]), 0, 6))
    cv2.setNumThreads(1); REF = hull_points(); K = core(); names = [n for n in o.names.split(",") if n]; cams = sorted(SP.cameras(), key=lambda c: c["name"]); cams = [c for c in cams if c["name"] in names] if names else cams[::o.every]; log(f"{len(cams)} photos, {len(REF[0])} places on the plain plating, {len(REF[2])} on decks"); t0 = time.time()
    with ThreadPoolExecutor(o.threads) as ex: R = list(ex.map(lambda c: overlay(c, photo(c, o.side, erode, K, *REF, bool(names))), cams))
    if names:
        T = []
        for c, r in zip(cams, R):
            print(c["name"], {k: v for k, v in r.items() if k in ("shape", "seen")}, len(r["open"]), len(r["unknown"]))
            if "im" not in r: continue
            a = r["im"].copy().reshape(-1, 3); a[r["unknown"]] = (a[r["unknown"]] * .4 + np.array([0, 200, 255]) * .6).astype(np.uint8); a[r["open"]] = (a[r["open"]] * .3 + np.array([255, 0, 255]) * .7).astype(np.uint8); a = a.reshape(r["im"].shape); ys, xs = np.nonzero(r["ins"]); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            a = cv2.resize(np.vstack([r["im"][y0:y1, x0:x1], a[y0:y1, x0:x1]]), None, fx=1300 / (x1 - x0), fy=1300 / (x1 - x0), interpolation=cv2.INTER_AREA); cv2.putText(a, c["name"][:60], (8, 20), 0, .6, (0, 0, 255), 2); T.append(a)
        cv2.imwrite(o.sheet, np.vstack(T)) if T else None; return
    ok = [(c, r) for c, r in zip(cams, R) if r is not None]; why = {}
    for c, r in ok: k = "used" if len(r["open"]) or len(r["unknown"]) else (r["note"] if r["note"] and r["note"][0] != "[" else "nothing seen through"); why[k] = why.get(k, 0) + 1
    st = lambda k: np.cumsum([0] + [len(r[k]) for _, r in ok])[:-1]
    area, w = weights([c for c, _ in ok], [r for _, r in ok])
    np.savez_compressed(o.out, open_area=area, open_w=w, areas=np.array([a[0] for a in SHARE]), names=np.array([c["name"] for c, _ in ok]), shape=np.array([r["shape"] for _, r in ok]), side=o.side, open_start=st("open"), open_n=np.array([len(r["open"]) for _, r in ok]), open_idx=np.concatenate([r["open"] for _, r in ok]), unknown_start=st("unknown"), unknown_n=np.array([len(r["unknown"]) for _, r in ok]), unknown_idx=np.concatenate([r["unknown"] for _, r in ok]))
    log(f"{why}; {sum(len(r['open']) for _, r in ok)} pixels look through, {sum(len(r['unknown']) for _, r in ok)} may do -> {o.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--out", default="work-rs-data2/shipsdf/run36_inputs/through.npz"); p.add_argument("--side", type=int, default=1600); p.add_argument("--every", type=int, default=1); p.add_argument("--threads", type=int, default=3); p.add_argument("--sheet", default="work-rs-data2/shipsdf/eval/through.jpg"); p.add_argument("--names", default=""); main(p.parse_args())
