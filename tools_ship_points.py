"""Many extra matched points in the detailed areas of the ship, with the cameras left exactly as they are (25 Dec 2026).

as asked (= the recesses:
"no forcing models into shape, I want that to happen by controllpoints"). The camera solve (tools_ship_ba.py) looked for each detail only within ~0.35 m of where run31's mesh predicted it, so the insides of the
openings, the cranes, the davits and other thin things, where that mesh is wrong, got hardly any points. With the solved cameras
of control-mesh-ba13 the mesh is not needed: a detail of one photo must lie on a known line in every other photo.

  feat    SIFT details (low threshold, evenly spread) in the detailed areas (AREAS) of every photo          -> <out>/feat/<i>.npz
  match   pairs of photos that look at the same area from 2-32 degrees apart: best match along the line,
          both ways, clearly better than the next one                                                         -> <out>/matches.npz
  tracks  per detail the depth on which most photos agree; joined to points seen in at least 3 photos,
          triangulated robustly                                                                               -> <out>/points.npz
  grow    looks for every point in all other photos that should show it (near the expected place, same look), and
          places it again from all of them                                                                    -> <out>/points_grown.npz
  merge   --sets a/points_grown.npz,b/points_grown.npz: one set without doubles and lonely points            -> <out>/points.npz
  (feat --zoom: a set of its own for the insides of the recesses (RECESS); each recess is cut out of each photo and enlarged, so
  that it gets its own thousands of details instead of its 2 % share of the photo's; the other steps then keep to those areas)
  stats   points per area, agreement with the solve's own points

points.npz: X (n, 3) metres in the ship frame, sd (n, 3), n_ph, n_sc (photos, shots), err (px), col (n, 3) BGR, op, oc, ouv = the
observations (point, photo index into names, rectified px), names.

usage (PYTHONPATH=.): python tools_ship_points.py feat|match|tracks|stats [--out work-rs-data2/ship-points/p1] [--workers 5]"""
import argparse, ctypes, json, math, re, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

BA = Path("work-rs-data2/control-mesh-ba13"); TRUST = Path("work-rs-data2/shipsdf/run32_inputs/photo_trust_ba13.txt"); G = {}
# x0, x1, y0, y1, z0, z1 in the frame of control-mesh-ba13 (metres; x to the bow, y to port, z up)
AREAS = dict(stern=(-3, 5.5, -7.6, 7.6, 5.4, 10.8), aft_deck=(5.5, 19, -7.4, 7.4, 7.2, 12.2), stbd_bay=(17.5, 36.5, -9.7, -3, 7.2, 16.4), port_crane=(16, 28, 3, 9.7, 7.2, 14.2), port_recess=(26, 41.6, 5, 9.7, 6.9, 13.4),
             stbd_slot=(34.5, 41.6, -9.7, -5, 6.9, 13.6), mid_deck=(19, 31, -4, 4, 7.2, 15), notch=(28, 38, 2.5, 9.4, 12.4, 16.6), lifeboat=(36.4, 46.6, 4.8, 9.8, 9.8, 16.2), aft_house=(28, 50, -8.9, 8.9, 13, 23.5),
             walk_port=(60.4, 73.6, 5.6, 9.2, 15.3, 19.4), walk_stbd=(60.4, 73.6, -9.2, -5.6, 15.3, 19.4), forecastle=(62, 80, -8.8, 8.8, 15.6, 24), compass=(44, 62.5, -8, 8, 22.5, 38), anchor_port=(84.4, 91.6, 2.6, 7.4, 5.8, 10.8), anchor_stbd=(84.4, 91.6, -7.4, -2.6, 5.8, 10.8))
RECESS = dict(lifeboat_bay=(37.0, 45.6, 5.3, 9.3, 10.0, 15.7), port_slot=(26.6, 41.2, 5.4, 9.5, 7.1, 9.9), port_panel=(26.6, 37.4, 6.2, 9.5, 9.7, 13.3), stbd_slot=(34.6, 40.8, -9.4, -5.4, 7.1, 11.4), stbd_boatbay=(25.4, 35.8, -9.4, -4.6, 7.2, 13.4), notch=(29.0, 37.4, 5.6, 9.2, 13.1, 15.2),
              walk_port=(61.6, 72.8, 5.8, 8.9, 15.8, 18.7), walk_stbd=(61.4, 72.8, -8.9, -5.8, 15.8, 18.7), anchor_port=(85.6, 90.8, 3.0, 6.8, 6.4, 10.2), anchor_stbd=(85.6, 90.8, -6.8, -3.0, 6.4, 10.2))
BOX = np.array(list(AREAS.values()), float).reshape(-1, 3, 2)
SCENE = re.compile(r"(.+_s\d{3})_\d{4}\.jpg$")


def log(s): print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)
def scene_of(n): m = SCENE.match(n); return m.group(1) if m else n
def gentle(): ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)          # the training goes first


def cameras():
    from tools_sil_eval import read_cameras
    tr = {}
    for l in open(TRUST, encoding="utf-8"):
        f = l.rstrip("\n").split("\t")
        if len(f) >= 2 and not l.startswith("#"):
            try: tr[f[0].casefold()] = float(f[1])
            except ValueError: pass
    c = [c for c in read_cameras(BA) if tr.get(c["name"].casefold(), 9) <= .6 and not any(b in c["name"] for b in ("DO NOT USE", "_doubles", "unplaced"))]; return sorted(c, key=lambda q: q["name"].casefold())


def init(out):
    global AREAS, BOX
    if (Path(out) / "areas.json").is_file(): AREAS = json.load(open(Path(out) / "areas.json")); BOX = np.array(list(AREAS.values()), float).reshape(-1, 3, 2); G["zoom"] = True
    gentle(); cv2.setNumThreads(1); c = cameras(); G.update(names=[q["name"] for q in c], R=np.array([q["R"] for q in c]), t=np.array([q["t"] for q in c]), f=np.array([[q["fx"], q["fy"]] for q in c]), c=np.array([[q["cx"], q["cy"]] for q in c]), wh=np.array([[q["w"], q["h"]] for q in c]), out=Path(out), cache={})
    G["C"] = -np.einsum("nji,nj->ni", G["R"], G["t"]); G["sc"] = np.array([scene_of(n) for n in G["names"]])


def project(i, X):
    q = X @ G["R"][i].T + G["t"][i]; z = q[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"): return np.stack([G["f"][i][0] * q[..., 0] / z + G["c"][i][0], G["f"][i][1] * q[..., 1] / z + G["c"][i][1]], -1), z


def rays(i, uv): d = np.c_[(uv[:, 0] - G["c"][i][0]) / G["f"][i][0], (uv[:, 1] - G["c"][i][1]) / G["f"][i][1], np.ones(len(uv))] @ G["R"][i]; return d              # length 1 along the camera's axis: t = depth z


def spans(i, uv):
    """per detail the nearest and farthest depth at which its ray is inside one of the areas (nan: never)"""
    d = rays(i, uv); near, far = np.full(len(d), np.inf), np.full(len(d), -np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        for b in BOX:
            t = (b[None] - G["C"][i][None, :, None]) / d[:, :, None]; lo, hi = np.nanmax(t.min(2), 1), np.nanmin(t.max(2), 1); lo = np.maximum(lo, .4); k = hi > lo; near[k] = np.minimum(near[k], lo[k]); far[k] = np.maximum(far[k], hi[k])
    bad = ~(far > near); near[bad] = far[bad] = np.nan; return near, far


# ------------------------------------------------------------------------------------------------ feat
def feat_zoom(i, per=2200, least=14.0):
    """details of each recess from its own enlarged, evened-out cutting of the photo"""
    n = G["names"][i]; w, h = (int(v) for v in G["wh"][i]); f = G["out"] / "feat" / f"{i}.npz"; im = None; done = np.zeros((h, w), np.uint8); Q = []
    for b in BOX:
        P = np.array([[x, y, z] for x in b[0] for y in b[1] for z in b[2]]); uv, z = project(i, P)
        if (z < .8).any(): continue
        x0, y0 = np.floor(np.clip(uv.min(0), 0, (w, h))).astype(int); x1, y1 = np.ceil(np.clip(uv.max(0), 0, (w, h))).astype(int); pxm = G["f"][i][0] / np.linalg.norm(b.mean(1) - G["C"][i])
        if pxm < least or x1 - x0 < 40 or y1 - y0 < 24 or (x1 - x0) * (y1 - y0) < .25 * np.prod(uv.max(0) - uv.min(0)): continue
        if im is None:
            im = cv2.imdecode(np.fromfile(str(BA / "dense/images" / n), np.uint8), 1); mk = cv2.imread(str(BA / "fusion-masks-orig" / (n + ".png")), 0)
            if im is None: return i, 0
            mk = np.ones((h, w), np.uint8) if mk is None else cv2.dilate((cv2.resize(mk, (w, h), interpolation=cv2.INTER_NEAREST) >= 128).astype(np.uint8), np.ones((5, 5), np.uint8))
        ar = np.zeros((h, w), np.uint8); cv2.fillConvexPoly(ar, cv2.convexHull(np.clip(uv, -4 * w, 5 * w).astype(np.float32)).round().astype(np.int32), 1); ar &= mk & (1 - done); done |= ar; ar = ar[y0:y1, x0:x1]
        if ar.sum() < 300: continue
        up = float(np.clip(1500 / max(x1 - x0, y1 - y0), .9, 2.5)); g = cv2.resize(cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC if up > 1 else cv2.INTER_AREA); g = cv2.createCLAHE(4.0, (8, 8)).apply(g)
        kp, d = cv2.SIFT_create(0, contrastThreshold=.005, edgeThreshold=18, sigma=1.4).detectAndCompute(g, cv2.resize(ar, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) * 255)
        if d is None or len(kp) < 10: continue
        r = np.array([a.response for a in kp]); p = np.array([a.pt for a in kp], np.float64) / up + (x0 - .5 + .5 / up, y0 - .5 + .5 / up) + .5; size = np.array([a.size for a in kp]) / up; ang = np.array([a.angle for a in kp]); ok = size > 2.0; r, p, size, ang, d = r[ok], p[ok], size[ok], ang[ok], d[ok]
        if len(r) < 10: continue
        cell = max(8.0, max(x1 - x0, y1 - y0) / 30); key = (p[:, 1] / cell).astype(int) * 4096 + (p[:, 0] / cell).astype(int); o = np.lexsort((-r, key)); k2 = key[o]; first = np.r_[0, np.flatnonzero(np.diff(k2)) + 1]; rank = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)])); keep = o[np.argsort(rank, kind="stable")][:per]; Q.append((p[keep], size[keep], ang[keep], d[keep]))
    if not Q: return i, 0
    p, size, ang, d = (np.concatenate(a) for a in zip(*Q)); near, far = spans(i, p); s = np.isfinite(near); d = np.sqrt(d[s] / np.maximum(d[s].sum(1, keepdims=True), 1e-9)); px = np.clip(p[s].round().astype(int), 0, [w - 1, h - 1])
    if s.sum() < 30: return i, 0
    np.savez(f, uv=p[s].astype(np.float32), near=near[s].astype(np.float32), far=far[s].astype(np.float32), size=size[s].astype(np.float32), ang=ang[s].astype(np.float32), d=np.round(d * 400).clip(0, 255).astype(np.uint8), col=im[px[:, 1], px[:, 0]]); return i, int(s.sum())


def feat_one(i):
    if G.get("zoom"): return feat_zoom(i)
    n = G["names"][i]; w, h = G["wh"][i]; f = G["out"] / "feat" / f"{i}.npz"; im = cv2.imdecode(np.fromfile(str(BA / "dense/images" / n), np.uint8), 1); mk = cv2.imread(str(BA / "fusion-masks-orig" / (n + ".png")), 0)
    if im is None: return i, 0
    ar = np.zeros((h, w), np.uint8)
    for b in BOX:                                                                                            # the areas as this photo sees them
        P = np.array([[x, y, z] for x in b[0] for y in b[1] for z in b[2]]); uv, z = project(i, P)
        if (z < .5).all(): continue
        if (z < .5).any(): ar[:] = 1; break
        cv2.fillConvexPoly(ar, cv2.convexHull(np.clip(uv, -4 * w, 5 * w).astype(np.float32)).round().astype(np.int32), 1)
    if mk is not None:
        if mk.shape != (h, w): mk = cv2.resize(mk, (int(w), int(h)), interpolation=cv2.INTER_NEAREST)
        ar &= cv2.dilate((mk >= 128).astype(np.uint8), np.ones((5, 5), np.uint8))
    if ar.sum() < 400: return i, 0
    ys, xs = np.flatnonzero(ar.any(1)), np.flatnonzero(ar.any(0)); x0, x1, y0, y1 = xs[0], xs[-1] + 1, ys[0], ys[-1] + 1; up = float(np.clip(3000 / max(x1 - x0, 1), .8, 2.0)); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
    g = cv2.resize(g, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC if up > 1 else cv2.INTER_AREA); g = cv2.createCLAHE(3.0, (12, 12)).apply(g); kp, d = cv2.SIFT_create(0, contrastThreshold=.006, edgeThreshold=18, sigma=1.3).detectAndCompute(g, cv2.resize(ar[y0:y1, x0:x1], (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) * 255)
    if d is None or len(kp) < 30: return i, 0
    r = np.array([a.response for a in kp]); p = np.array([a.pt for a in kp], np.float64) / up + (x0 - .5 + .5 / up, y0 - .5 + .5 / up) + .5; size = np.array([a.size for a in kp]) / up; ang = np.array([a.angle for a in kp])
    cell = max(24.0, (x1 - x0) / 40); key = (p[:, 1] / cell).astype(int) * 4096 + (p[:, 0] / cell).astype(int); o = np.lexsort((-r, key)); k2 = key[o]; first = np.r_[0, np.flatnonzero(np.diff(k2)) + 1]; rank = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)])); keep = o[np.argsort(rank, kind="stable")][:G.get("nmax", 11000)]          # evenly over the picture
    near, far = spans(i, p[keep]); ok = np.isfinite(near); s = keep[ok]; d = np.sqrt(d[s] / np.maximum(d[s].sum(1, keepdims=True), 1e-9)); px = np.clip(p[s].round().astype(int), 0, [w - 1, h - 1])
    np.savez(f, uv=p[s].astype(np.float32), near=near[ok].astype(np.float32), far=far[ok].astype(np.float32), size=size[s].astype(np.float32), ang=ang[s].astype(np.float32), d=np.round(d * 400).clip(0, 255).astype(np.uint8), col=im[px[:, 1], px[:, 0]]); return i, len(s)


def feat(o):
    if o.zoom: Path(o.out).mkdir(parents=True, exist_ok=True); json.dump(json.load(open(o.areas)) if o.areas else RECESS, open(Path(o.out) / "areas.json", "w"))
    init(o.out); (G["out"] / "feat").mkdir(parents=True, exist_ok=True); n = len(G["names"]); todo = [i for i in range(n) if not (G["out"] / "feat" / f"{i}.npz").is_file()]; t0 = time.time(); R = []
    with ProcessPoolExecutor(o.workers, initializer=init, initargs=(o.out,)) as ex:
        for r in ex.map(feat_one, todo, chunksize=4):
            R.append(r)
            if len(R) % 100 == 0: log(f"{len(R)}/{len(todo)} photos ({time.time() - t0:.0f} s)")
    a = np.array([r[1] for r in R]); log(f"{n} photos; details per photo median {int(np.median(a)) if len(a) else 0}, {int(a.sum()) if len(a) else 0} in all, {int((a == 0).sum())} photos without ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------------------------------------ match
def pairs_of(k_other=7, k_same=2, per_shot=2):
    """per area and photo the best partners: 2-32 degrees apart, similar scale, other shots first"""
    n = len(G["names"]); pr = {}; has = np.array([(G["out"] / "feat" / f"{i}.npz").is_file() for i in range(n)])
    for b in BOX:
        c = b.mean(1); g = np.stack(np.meshgrid(*[np.linspace(q[0], q[1], 4) for q in b], indexing="ij"), -1).reshape(-1, 3); see = np.zeros(n)
        for i in np.flatnonzero(has): uv, z = project(i, g); see[i] = ((z > .5) & (uv >= 0).all(1) & (uv < G["wh"][i]).all(1)).mean()
        v = c - G["C"]; dist = np.linalg.norm(v, axis=1); v = v / dist[:, None]; px = G["f"][:, 0] / dist; k = np.flatnonzero((see > .2) & (dist > 3)); cs = np.clip(v[k] @ v[k].T, -1, 1); an = np.degrees(np.arccos(cs)); ra = np.minimum(px[k][:, None] / px[k][None], px[k][None] / px[k][:, None]); same = G["sc"][k][:, None] == G["sc"][k][None]
        w = np.exp(-.5 * ((an - 9) / 9) ** 2) * ra * np.minimum(px[k][None] / 40, 1.5) * see[k][None]; w[(an < 1.5) | (an > 32) | (ra < .42)] = 0
        for a in range(len(k)):
            for m, cap in ((~same[a], k_other), (same[a], k_same)):
                j = np.argsort(-w[a] * m)[:cap * 3]; taken = {}
                for q in j:
                    if w[a, q] * m[q] <= .02 or sum(taken.values()) >= cap: continue
                    s = G["sc"][k[q]]
                    if taken.get(s, 0) >= per_shot and m is not same[a]: continue
                    taken[s] = taken.get(s, 0) + 1; e = (int(min(k[a], k[q])), int(max(k[a], k[q]))); pr[e] = max(pr.get(e, 0), float(w[a, q]))
    return sorted(pr)


def features(i):
    c = G["cache"]
    if i not in c:
        if len(c) > 120: c.pop(next(iter(c)))
        z = np.load(G["out"] / "feat" / f"{i}.npz"); c[i] = {k: z[k] for k in ("uv", "near", "far", "size", "ang", "d")}
    return c[i]


def chunks(cnt, most):
    """ranges of details with at most `most` candidates together"""
    c = np.cumsum(cnt); a = 0
    while a < len(cnt): b = max(a + 1, int(np.searchsorted(c, (c[a - 1] if a else 0) + most, side="right"))); yield a, b; a = b


def match_pair(t, raw=False):
    a, b = t; A, B = features(a), features(b); d = rays(a, A["uv"].astype(np.float64)); Ca = G["C"][a]; P0, P1 = Ca + d * A["near"][:, None], Ca + d * A["far"][:, None]; Rb, tb = G["R"][b], G["t"][b]; z0, z1 = P0 @ Rb[2] + tb[2], P1 @ Rb[2] + tb[2]; w, h = G["wh"][b]; fb = G["f"][b][0]
    near = A["near"].astype(np.float64).copy(); far = A["far"].astype(np.float64).copy(); dz = d @ Rb[2]; c0 = Ca @ Rb[2] + tb[2]                                                                             # keep the piece in front of photo b
    with np.errstate(divide="ignore", invalid="ignore"): tz = (.4 - c0) / dz
    near = np.where(z0 < .4, np.where(dz > 0, tz, np.inf), near); far = np.where(z1 < .4, np.where(dz < 0, tz, -np.inf), far); ia = np.flatnonzero(far > near)
    if len(ia) < 30 or len(B["uv"]) < 30: return None
    p, zp = project(b, Ca + d[ia] * near[ia, None]); q, zq = project(b, Ca + d[ia] * far[ia, None]); u = q - p; L = np.linalg.norm(u, axis=1); u = u / np.maximum(L, 1e-9)[:, None]; short = L < 1e-3; u[short] = (1, 0); pmid = fb / np.maximum((zp + zq) / 2, .5); band = np.clip(G["band"] * pmid, 1.2, 7.0)
    vis = (np.maximum(p[:, 0], q[:, 0]) > -10) & (np.minimum(p[:, 0], q[:, 0]) < w + 10) & (np.maximum(p[:, 1], q[:, 1]) > -10) & (np.minimum(p[:, 1], q[:, 1]) < h + 10); s = np.flatnonzero(vis); I, J, E = [], [], []; uvb = B["uv"]
    sa = A["size"][ia] * (pmid / (G["f"][a][0] / np.maximum((near[ia] + far[ia]) / 2, .5)))                                                                                                                      # size the detail should have in photo b
    ref = d[ia] / np.linalg.norm(d[ia], axis=1, keepdims=True); mid = Ca + d[ia] * ((near[ia] + far[ia]) / 2)[:, None]; th = np.radians(A["ang"][ia]); e = 3.0 * ((near[ia] + far[ia]) / 2) / G["f"][a][0]                         # direction of the detail as photo b sees it (flat to the view)
    side = np.cos(th)[:, None] * G["R"][a][0] + np.sin(th)[:, None] * G["R"][a][1]; q0, _ = project(b, mid); q1, _ = project(b, mid + e[:, None] * side); dirb = np.degrees(np.arctan2(q1[:, 1] - q0[:, 1], q1[:, 0] - q0[:, 0])).astype(np.float32); angb = B["ang"]
    B_ = G["C"][b] - Ca; B_ = B_ / np.linalg.norm(B_); rb = rays(b, uvb.astype(np.float64)); m_ = d[ia[s]].mean(0) if len(s) else d.mean(0); e1 = m_ - (m_ @ B_) * B_; e1 = e1 / np.linalg.norm(e1); e2 = np.cross(B_, e1)      # a detail and its match lie in one plane through both cameras: compare the planes' angles
    tb = np.arctan2(rb @ e2, rb @ e1); od = np.argsort(tb); tbs = tb[od]; ds = d[ia[s]]; ta = np.arctan2(ds @ e2, ds @ e1); up = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True); ce = lambda uv: np.sqrt(np.maximum(1 - (up(rays(b, uv)) @ B_) ** 2, 1e-6)); lo_, hi_ = np.maximum(np.minimum(p[s], q[s]), -10), np.minimum(np.maximum(p[s], q[s]), G["wh"][b] + 10)
    sn = np.min([ce(np.clip(p[s], -10, G["wh"][b] + 10)), ce(np.clip(q[s], -10, G["wh"][b] + 10)), ce((lo_ + hi_) / 2)], 0); tl = 1.6 * band[s] / fb / sn + 2e-4; k0, k1 = np.searchsorted(tbs, ta - tl), np.searchsorted(tbs, ta + tl); cnt = k1 - k0
    for c0, c1 in chunks(cnt, 2000000):
        n_ = cnt[c0:c1]; x = np.repeat(np.arange(c0, c1), n_); y = od[np.repeat(k0[c0:c1] - np.r_[0, np.cumsum(n_)[:-1]], n_) + np.arange(n_.sum())]; k = s[x]; dx, dy = uvb[y, 0] - p[k, 0], uvb[y, 1] - p[k, 1]; e_ = dy * u[k, 0] - dx * u[k, 1]; m = np.abs(e_) < band[k]; k, y, e_, dx, dy = k[m], y[m], e_[m], dx[m], dy[m]; al = dx * u[k, 0] + dy * u[k, 1]
        r = B["size"][y] / sa[k]; m = (al > -band[k]) & (al < L[k] + band[k]) & (r > .55) & (r < 1.8) & (np.abs((angb[y] - dirb[k] + 180) % 360 - 180) < G.get("turn", 28)); I.append(k[m]); J.append(y[m]); E.append(e_[m])
    if sum(map(len, I)) < 30: return None
    I, J, E = np.concatenate(I), np.concatenate(J), np.concatenate(E)
    da, db = A["d"][ia], B["d"]; sim = np.concatenate([np.einsum("nk,nk->n", da[I[c:c + 100000]].astype(np.float32), db[J[c:c + 100000]].astype(np.float32)) for c in range(0, len(I), 100000)]) / 160000.0; dd = np.sqrt(np.maximum(2 - 2 * sim, 0))
    o = np.lexsort((dd, I)); I, J, dd, E = I[o], J[o], dd[o], E[o]; first = np.r_[True, I[1:] != I[:-1]]; f = np.flatnonzero(first); own = np.cumsum(first) - 1; bi, bj, bd = I[f], J[f], dd[f]; away = np.hypot(*(uvb[J] - uvb[bj[own]]).T) > 3; riv = np.full(len(f), 9.0); np.minimum.at(riv, own[away], dd[away])
    o2 = np.lexsort((dd, J)); J2, I2 = J[o2], I[o2]; g = np.r_[True, J2[1:] != J2[:-1]]; back = np.full(len(uvb), -1); back[J2[g]] = I2[g]; uva = A["uv"][ia]; mut = np.hypot(*(uva[back[bj]] - uva[bi]).T) < 2.5
    if raw: return bd[mut], (bd / np.minimum(riv, 1.0))[mut], (np.abs(E[f]) / band[bi])[mut]
    ok = mut & (bd < G.get("dmax", .58)) & (bd < G.get("ratio", .8) * np.minimum(riv, 1.0))
    if ok.sum() < 12: return None
    i, j = ia[bi[ok]], bj[ok]; X = triangulate2(a, A["uv"][i], b, uvb[j]); return np.c_[np.full(len(i), a), i, np.full(len(i), b), j, (1000 * bd[ok]).astype(int)].astype(np.int32), X.astype(np.float32), (a, b, len(i), int(len(ia)), float(np.median(np.abs(E[f][ok]) / band[bi[ok]])))


def triangulate2(a, ua, b, ub):
    """midpoint of the two rays (nan where they are nearly parallel)"""
    da, db = rays(a, ua.astype(np.float64)), rays(b, ub.astype(np.float64)); da /= np.linalg.norm(da, axis=1, keepdims=True); db /= np.linalg.norm(db, axis=1, keepdims=True); w = G["C"][a] - G["C"][b]; B_ = (da * db).sum(1); D, E = da @ w, db @ w; q = 1 - B_ ** 2
    with np.errstate(divide="ignore", invalid="ignore"): s, t = (B_ * E - D) / q, (E - B_ * D) / q; X = (G["C"][a] + s[:, None] * da + G["C"][b] + t[:, None] * db) / 2
    X[(q < 2e-4) | (s < .3) | (t < .3)] = np.nan; return X


def init2(out, band): init(out); G["band"] = band


def match(o):
    init(o.out); t0 = time.time(); pr = pairs_of(o.partners, *((7, 5) if G.get("zoom") else (2, 2))); log(f"{len(pr)} pairs, {sum(G['sc'][a] != G['sc'][b] for a, b in pr)} between shots ({time.time() - t0:.0f} s)"); M, XX, st = [], [], []
    if o.limit: pr = [pr[i] for i in np.random.default_rng(0).choice(len(pr), min(o.limit, len(pr)), replace=False)]; pr.sort()
    part = G["out"] / "parts"; part.mkdir(exist_ok=True); tag = f"{o.partners}_{o.limit}"; size = 1000
    with ProcessPoolExecutor(o.workers, initializer=init2, initargs=(o.out, o.band)) as ex:                  # saved per 1000 pairs: a stop costs little
        for c in range(0, len(pr), size):
            f = part / f"{tag}_{c}.npz"
            if f.is_file() and o.resume: z = np.load(f); M.append(z["m"]); XX.append(z["X"]); st.append(z["st"]); continue
            R = [r for r in ex.map(match_pair, pr[c:c + size], chunksize=10) if r]
            if R: M.append(np.concatenate([r[0] for r in R])); XX.append(np.concatenate([r[1] for r in R])); st.append(np.array([r[2] for r in R])); np.savez(f, m=M[-1], X=XX[-1], st=st[-1])
            log(f"{min(c + size, len(pr))}/{len(pr)} pairs, {sum(len(m) for m in M)} matches ({time.time() - t0:.0f} s)")
    np.savez(G["out"] / "matches.npz", m=np.concatenate(M), X=np.concatenate(XX), stats=np.concatenate(st)); log(f"{sum(len(m) for m in M)} matches in {sum(map(len, st))} pairs ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------------------------------------ tracks
def tracks(o):
    init(o.out); t0 = time.time(); z = np.load(G["out"] / "matches.npz"); m, X2 = z["m"], z["X"].astype(np.float64); k = np.isfinite(X2).all(1); m, X2 = m[k], X2[k]; n = len(G["names"]); cnt = np.zeros(n + 1, int); uv, col = [], []
    for i in range(n):
        f = G["out"] / "feat" / f"{i}.npz"
        if f.is_file(): q = np.load(f); uv.append(q["uv"].astype(np.float64)); col.append(q["col"]); cnt[i + 1] = len(uv[-1])
    s0 = np.cumsum(cnt); uv, col = np.concatenate(uv), np.concatenate(col); ph = np.repeat(np.arange(n), cnt[1:]); fa, fb = s0[m[:, 0]] + m[:, 1], s0[m[:, 2]] + m[:, 3]; log(f"{len(m)} matches of {len(uv)} details")
    # each detail: the depth on which most of its partners agree. Tolerance along the ray: what the angle between the two photos allows for 3 cm sideways, at most 0.25 m
    Cn = G["C"]; ang = lambda a, b, X: np.sqrt(np.maximum(1 - ((lambda u, v: (u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1))(X - Cn[a], X - Cn[b])) ** 2, 1e-8)); sn = ang(m[:, 0], m[:, 2], X2); tol = np.clip(.03 / sn, .04, .25)
    F = np.r_[fa, fb]; P = np.r_[ph[fb], ph[fa]]; own = np.r_[ph[fa], ph[fb]]; e = np.r_[np.arange(len(m)), np.arange(len(m))]; dep = np.linalg.norm(np.r_[X2, X2] - Cn[own], axis=1); tl = np.r_[tol, tol]; o_ = np.lexsort((dep, F)); F, P, e, dep, tl = F[o_], P[o_], e[o_], dep[o_], tl[o_]; st = np.r_[0, np.flatnonzero(np.diff(F)) + 1, len(F)]; good = np.zeros((2, len(m)), bool); side = np.r_[np.zeros(len(m), int), np.ones(len(m), int)][o_]; sc = np.unique(G["sc"], return_inverse=True)[1]
    size = np.diff(st); keepm = np.zeros(len(F), bool); keepm[st[:-1][size == 1]] = True                   # one match only: decided by the other detail
    for n_ in np.unique(size[size > 1]):                                                                    # all details with n_ matches at once: the group of matches most photos (and shots) agree on
        for c in np.array_split(st[:-1][size == n_], max(1, int((size == n_).sum() * n_ * n_ // 4000000) + 1)):
            i = c[:, None] + np.arange(n_); d, t, q = dep[i], tl[i], sc[P[i]]; near = np.abs(d[:, :, None] - d[:, None]) < (t[:, :, None] + t[:, None]) * .7
            shots = np.zeros(near.shape[:2]); eq = q[:, :, None] == q[:, None]
            for j in range(n_): w_ = near[:, j]; m_ = np.einsum("ab,abc->ac", w_.astype(np.float32), eq.astype(np.float32)); shots[:, j] = (w_ / np.maximum(m_, 1)).sum(1)                  # number of different shots in the group
            best = np.argmax(near.sum(2) + .5 * shots, 1); keepm[i] = near[np.arange(len(c)), best]
    good[side, e] = keepm
    ok = good.all(0); log(f"{ok.sum()} matches lie at the depth most photos agree on ({time.time() - t0:.0f} s)")
    root = np.arange(len(uv)); members = {}                                                                 # join, best matches first; a track never holds two details of one photo
    def find(x):
        while root[x] != x: root[x] = root[root[x]]; x = root[x]
        return x
    q = np.flatnonzero(ok); q = q[np.argsort(m[q, 4], kind="stable")]
    for a, b in zip(fa[q], fb[q]):
        a, b = find(a), find(b)
        if a == b: continue
        A, B = members.get(a) or {ph[a]: a}, members.get(b) or {ph[b]: b}
        if len(A) < len(B): a, b, A, B = b, a, B, A
        if any(p in A for p in B): continue
        root[b] = a; A.update(B); members[a] = A; members.pop(b, None)
    T = [np.array(sorted(v.values())) for v in members.values() if len(v) >= 3]; log(f"{len(T)} tracks of 3 photos or more ({time.time() - t0:.0f} s)")
    op = np.repeat(np.arange(len(T)), [len(t) for t in T]); of = np.concatenate(T); oc = ph[of]; ouv = uv[of]; X, sd, err, inl = solve_points(op, oc, ouv, len(T))
    k = inl; n_ph = np.bincount(op[k], minlength=len(T)); ns = np.array([0] * len(T)); u = np.unique(np.c_[op[k], sc[oc[k]]], axis=0); ns = np.bincount(u[:, 0], minlength=len(T)); inside = np.zeros(len(T), bool)
    for b in BOX: inside |= ((X >= b[:, 0]) & (X <= b[:, 1])).all(1)
    keep = (n_ph >= 3) & np.isfinite(X).all(1) & inside & (sd.max(1) < o.max_sd) & (err < 2.2); log(f"{keep.sum()} points: {np.sum(keep & (ns >= 2))} from two shots or more, photos per point median {np.median(n_ph[keep]):.0f}, uncertainty median {100 * np.median(sd[keep].max(1)):.1f} cm")
    new = np.cumsum(keep) - 1; k &= keep[op]; c = np.zeros((len(T), 3)); np.add.at(c, op[k], col[of[k]]); c = c / np.maximum(np.bincount(op[k], minlength=len(T)), 1)[:, None]
    np.savez(G["out"] / "points.npz", X=X[keep], sd=sd[keep], n_ph=n_ph[keep], n_sc=ns[keep], err=err[keep], col=c[keep].round().astype(np.uint8), op=new[op[k]], oc=oc[k], od=(of - s0[oc])[k], ouv=ouv[k].astype(np.float32), names=np.array(G["names"])); log(f"wrote {G['out'] / 'points.npz'} ({time.time() - t0:.0f} s)"); stats(o)


# ------------------------------------------------------------------------------------------------ grow
def init3(out, pts, move): init(out); G["P"] = {k: np.load(pts)[k] for k in ("X", "sd", "dir", "pxm", "start", "desc", "seen")}; G["move"] = move


def grow_one(i):
    """the known points that photo i should show and is not linked to yet: the detail near the expected place that looks most like the point in the photos it is known from"""
    f = G["out"] / "feat" / f"{i}.npz"
    if not f.is_file(): return i, np.zeros((0, 2), int), np.zeros(0)
    Q = G["P"]; F = features(i); X = Q["X"]; uv, z = project(i, X); w, h = G["wh"][i]; v = X - G["C"][i]; dist = np.linalg.norm(v, axis=1); v = v / dist[:, None]; pxm = G["f"][i][0] / np.maximum(z, .3); seen = (Q["seen"][:, i // 8] >> (i % 8)) & 1
    k = np.flatnonzero((z > .5) & (uv >= 2).all(1) & (uv < (w - 2, h - 2)).all(1) & ((v * Q["dir"]).sum(1) > np.cos(np.radians(38))) & (pxm > .45 * Q["pxm"]) & (pxm < 2.2 * Q["pxm"]) & (seen == 0))
    if len(k) < 5: return i, np.zeros((0, 2), int), np.zeros(0)
    across = np.sqrt(np.maximum((Q["sd"][k] ** 2).sum(1) - ((Q["sd"][k] * v[k]) ** 2).sum(1), 0)); r = np.clip(2.0 * np.hypot(across, .025) * pxm[k] + 1.5, 3, 40).astype(np.float32); U = F["uv"]; cell = 40.0; nx = int(w // cell) + 3; key = ((U[:, 1] // cell).astype(int) + 1) * nx + (U[:, 0] // cell).astype(int) + 1; o = np.argsort(key, kind="stable"); ks = key[o]; p = (uv[k] + G["move"]).astype(np.float32); a, b = [], []
    for dy in (-1, 0, 1):                                                                                   # details in the 3 x 3 cells around the expected place
        q = ((p[:, 1] // cell).astype(int) + 1 + dy) * nx + (p[:, 0] // cell).astype(int); l0, l1 = np.searchsorted(ks, q), np.searchsorted(ks, q + 3); n_ = np.maximum(l1 - l0, 0); x = np.repeat(np.arange(len(k)), n_); y = o[np.repeat(l0 - np.r_[0, np.cumsum(n_)[:-1]], n_) + np.arange(n_.sum())]; m = np.hypot(U[y, 0] - p[x, 0], U[y, 1] - p[x, 1]) < r[x]; a.append(x[m]); b.append(y[m])
    a, b = np.concatenate(a), np.concatenate(b)
    if not len(a): return i, np.zeros((0, 2), int), np.zeros(0)
    n_ = Q["start"][k + 1] - Q["start"][k]; best = np.zeros(len(a), np.float32); D = F["d"][b].astype(np.float32)
    for j in range(int(n_.max())): m = n_[a] > j; best[m] = np.maximum(best[m], np.einsum("nk,nk->n", D[m], Q["desc"][Q["start"][k[a[m]]] + j].astype(np.float32)) / 160000.0)
    dd = np.sqrt(np.maximum(2 - 2 * best, 0)); o = np.lexsort((dd, a)); a, b, dd = a[o], b[o], dd[o]; first = np.r_[True, a[1:] != a[:-1]]; f_ = np.flatnonzero(first); own = np.cumsum(first) - 1; away = np.hypot(*(U[b] - U[b[f_[own]]]).T) > 3; riv = np.full(len(f_), 9.0); np.minimum.at(riv, own[away], dd[away]); ok = (dd[f_] < .52) & (dd[f_] < .85 * np.minimum(riv, 1.0)); g = f_[ok]
    o = np.argsort(dd[g]); g = g[o]; _, u = np.unique(b[g], return_index=True); g = g[u]; return i, np.c_[k[a[g]], b[g]], dd[g]                     # a detail belongs to one point


def grow(o):
    init(o.out); t0 = time.time(); src = G["out"] / "points.npz"; z = np.load(src); z = {k: z[k] for k in z.files}; n = len(G["names"]); X, sd, op, oc, od = z["X"], z["sd"], z["op"], z["oc"], z["od"]
    for rnd in range(o.rounds):
        r = np.lexsort((oc, op)); op, oc, od = op[r], oc[r], od[r]; m = len(X); st = np.searchsorted(op, np.arange(m + 1)); v = X[op] - G["C"][oc]; dist = np.linalg.norm(v, axis=1); dr = np.zeros((m, 3)); np.add.at(dr, op, v / dist[:, None]); dr /= np.maximum(np.linalg.norm(dr, axis=1), 1e-9)[:, None]; pm = np.bincount(op, G["f"][oc, 0] / dist, minlength=m) / np.maximum(np.bincount(op, minlength=m), 1); rank = np.arange(len(op)) - st[op]; cnt = np.diff(st)
        step = np.maximum(cnt[op] / 6.0, 1.0); use = np.floor(rank / step) != np.floor((rank - 1) / step); use[rank == 0] = True; s2 = np.r_[0, np.cumsum(np.bincount(op[use], minlength=m))]; desc = np.zeros((int(use.sum()), 128), np.uint8); u = np.flatnonzero(use)          # up to 6 pictures of each point, spread over its photos
        for i in np.unique(oc[u]): q = np.flatnonzero(oc[u] == i); desc[q] = np.load(G["out"] / "feat" / f"{i}.npz")["d"][od[u[q]]]
        seen = np.zeros((m, n // 8 + 1), np.uint8); np.bitwise_or.at(seen, (op, oc // 8), (1 << (oc % 8)).astype(np.uint8)); tmp = G["out"] / "grow_tmp.npz"; np.savez(tmp, X=X, sd=sd, dir=dr, pxm=pm, start=s2, desc=desc, seen=seen); new = {}
        for lab, mv in (("found", (0.0, 0.0)), ("at a wrong place on purpose", (70.0, 45.0))):
            if lab != "found" and rnd: continue
            with ProcessPoolExecutor(o.workers, initializer=init3, initargs=(o.out, str(tmp), np.array(mv))) as ex: new[lab] = [q for q in ex.map(grow_one, range(n) if lab == "found" else range(0, n, 10), chunksize=8)]
        c = np.array([len(q[1]) for q in new["found"]]); w = f"; at a wrong place on purpose {100 * sum(len(q[1]) for q in new['at a wrong place on purpose']) / max(c[::10].sum(), 1):.0f}% as many" if not rnd else ""; log(f"round {rnd + 1}: {c.sum()} more observations ({len(op)} before){w} ({time.time() - t0:.0f} s)")
        op = np.r_[op, np.concatenate([q[1][:, 0] for q in new["found"]])].astype(int); od = np.r_[od, np.concatenate([q[1][:, 1] for q in new["found"]])].astype(int); oc = np.r_[oc, np.repeat([q[0] for q in new["found"]], c)].astype(int); uv = np.zeros((len(op), 2))
        for i in np.unique(oc): q = oc == i; uv[q] = np.load(G["out"] / "feat" / f"{i}.npz")["uv"][od[q]]
        X, sd, err, k = solve_points(op, oc, uv, m); op, oc, od, uv = op[k], oc[k], od[k], uv[k]
    tmp.unlink(); n_ph = np.bincount(op, minlength=m); sc = np.unique(G["sc"], return_inverse=True)[1]; u = np.unique(np.c_[op, sc[oc]], axis=0); ns = np.bincount(u[:, 0], minlength=m); inside = np.zeros(m, bool)
    for b in BOX: inside |= ((X >= b[:, 0]) & (X <= b[:, 1])).all(1)
    keep = (n_ph >= 3) & np.isfinite(X).all(1) & inside & (sd.max(1) < o.max_sd) & (err < 2.5); nw = np.cumsum(keep) - 1; k = keep[op]; np.savez(G["out"] / "points_grown.npz", X=X[keep], sd=sd[keep], n_ph=n_ph[keep], n_sc=ns[keep], err=err[keep], col=z["col"][keep], op=nw[op[k]], oc=oc[k], od=od[k], ouv=uv[k].astype(np.float32), names=np.array(G["names"]))
    log(f"{keep.sum()} points, {k.sum()} observations: {np.sum(keep & (ns >= 2))} from two shots or more, photos per point 50/90% {np.percentile(n_ph[keep], [50, 90])}, uncertainty 50/90% {np.round(100 * np.percentile(sd[keep].max(1), [50, 90]), 1)} cm ({time.time() - t0:.0f} s)")


def solve_points(op, oc, ouv, n, cam_cm=2.5):
    """every point from all its photos, robust; a photo's error counts as 0.7 px + cam_cm of camera error at the point's distance"""
    d = np.zeros((len(op), 3))
    for i in np.unique(oc): k = oc == i; d[k] = rays(i, ouv[k].astype(np.float64))
    d /= np.linalg.norm(d, axis=1, keepdims=True); C = G["C"][oc]; w = np.ones(len(op)); f = G["f"][oc, 0]; X = np.zeros((n, 3)); I3 = np.eye(3); Q = I3 - d[:, :, None] * d[:, None]; k_in = np.ones(len(op), bool)
    for it in range(12):
        A = np.zeros((n, 3, 3)); b = np.zeros((n, 3)); np.add.at(A, op, w[:, None, None] * Q); np.add.at(b, op, w[:, None] * np.einsum("nij,nj->ni", Q, C)); X = np.linalg.solve(A + 1e-9 * I3, b[..., None])[..., 0]; v = X[op] - C; z = (v * d).sum(1); off = np.linalg.norm(v - z[:, None] * d, axis=1); s = np.maximum(.7 * np.maximum(z, .3) / f, 1e-4); s = np.sqrt(s ** 2 + (cam_cm / 100) ** 2); r = off / s; w = np.where(z > .3, 1 / s ** 2 / (1 + (r / 1.5) ** 2) ** 2, 0); w = np.maximum(w, 1e-9)
    k_in = (r < 2.6) & (z > .3); w = np.where(k_in, 1 / s ** 2, 0); A = np.zeros((n, 3, 3)); b = np.zeros((n, 3)); np.add.at(A, op, w[:, None, None] * Q); np.add.at(b, op, w[:, None] * np.einsum("nij,nj->ni", Q, C)); A += 1e-6 * I3; X = np.linalg.solve(A, b[..., None])[..., 0]; cov = np.linalg.inv(A); sd = np.sqrt(np.maximum(np.einsum("nii->ni", cov), 0)); v = X[op] - C; z = (v * d).sum(1); off = np.linalg.norm(v - z[:, None] * d, axis=1); epx = off * f / np.maximum(z, .3)
    c = np.bincount(op[k_in], minlength=n); e = np.bincount(op[k_in], epx[k_in], minlength=n) / np.maximum(c, 1); return X, sd, e, k_in


def stats(o):
    z = np.load(Path(o.out) / "points.npz"); X = z["X"]; old = np.load("work-rs-data2/ship-ba/r3/sol3_points.npz"); K = np.isfinite(old["X"]).all(1) & (old["sd"].max(1) < .05); Y = old["X"][K]
    for n, b in zip(AREAS, BOX): i = ((X >= b[:, 0]) & (X <= b[:, 1])).all(1); j = ((Y >= b[:, 0]) & (Y <= b[:, 1])).all(1); print(f"   {n:12s} {i.sum():7d} points ({(i & (z['n_sc'] >= 2)).sum()} from two shots or more); the solve had {j.sum()}")


def merge(o):
    """puts the point sets of several folders together in <out>/points.npz; a point within 2 cm of one of an earlier set is the same detail and is left out. Lonely points (fewer than 2 others within 0.35 m) go too."""
    Q = [np.load(f) for f in o.sets.split(",")]; names = Q[0]["names"]; assert all((q["names"] == names).all() for q in Q); X = np.concatenate([q["X"] for q in Q]); own = np.repeat(np.arange(len(Q)), [len(q["X"]) for q in Q]); c = np.floor(X / .02).astype(np.int64); key = lambda k: (k[:, 0] + 5000) * 10 ** 10 + (k[:, 1] + 5000) * 10 ** 5 + k[:, 2] + 5000; keep = np.ones(len(X), bool)
    for j in range(1, len(Q)):
        old = np.unique(key(c[(own < j) & keep])); me = np.flatnonzero(own == j); hit = np.zeros(len(me), bool)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1): k = key(c[me] + (dx, dy, dz)); q = np.minimum(np.searchsorted(old, k), len(old) - 1); hit |= old[q] == k
        keep[me[hit]] = False
    g = {}; cell = .35
    for i, q in enumerate(map(tuple, np.floor(X / cell).astype(int))): g.setdefault(q, []).append(i)
    lone = np.zeros(len(X), bool)
    for q, me in g.items():
        k = [i for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) for i in g.get((q[0] + dx, q[1] + dy, q[2] + dz), ())]
        if len(k) < 40: k = np.array(k); lone[me] = (((X[me][:, None] - X[k][None]) ** 2).sum(-1) < cell ** 2).sum(1) < 3
    log(f"{len(X)} points, {(~keep).sum()} found twice, {(lone & keep).sum()} lonely"); keep &= ~lone; new = np.cumsum(keep) - 1; op = np.concatenate([q["op"] + b for q, b in zip(Q, np.r_[0, np.cumsum([len(q["X"]) for q in Q])[:-1]])]); k = keep[op]; out = Path(o.out); out.mkdir(parents=True, exist_ok=True); cat = lambda f: np.concatenate([q[f] for q in Q])
    np.savez(out / "points.npz", X=X[keep], **{f: cat(f)[keep] for f in ("sd", "n_ph", "n_sc", "err", "col")}, op=new[op[k]], oc=cat("oc")[k], ouv=cat("ouv")[k], set=own[keep], names=names); log(f"wrote {out / 'points.npz'}: {keep.sum()} points ({', '.join(str(int((own[keep] == j).sum())) for j in range(len(Q)))} per set), {k.sum()} observations")
    for n, b in RECESS.items(): b = np.array(b, float).reshape(3, 2); i = ((X >= b[:, 0]) & (X <= b[:, 1])).all(1) & keep; print(f"   {n:13s}" + ", ".join(f"{int((i & (own == j)).sum()):6d}" for j in range(len(Q))) + f"; better than 5 cm {int((i & (cat('sd').max(1) < .05)).sum())}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=("feat", "match", "tracks", "grow", "merge", "stats")); ap.add_argument("--out", default="work-rs-data2/ship-points/p1"); ap.add_argument("--workers", type=int, default=5); ap.add_argument("--partners", type=int, default=7); ap.add_argument("--band", type=float, default=.05, help="half width of the search band across the line (m)"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--resume", action="store_true"); ap.add_argument("--max-sd", type=float, default=.3); ap.add_argument("--rounds", type=int, default=2); ap.add_argument("--zoom", action="store_true"); ap.add_argument("--sets"); ap.add_argument("--areas", help="feat --zoom: json {name: [x0, x1, y0, y1, z0, z1]} instead of the recesses"); o = ap.parse_args(); dict(feat=feat, match=match, tracks=tracks, grow=grow, merge=merge, stats=stats)[o.step](o)


if __name__ == "__main__": main()
