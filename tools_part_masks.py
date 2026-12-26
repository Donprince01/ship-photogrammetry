"""Masks of one part of the ship (a crane, a davit, a boat) in every photo, prompted with the part's own matched points (25 Dec 2026).

tools_object_masks.py needs prompts placed by hand per part. Here SAM gets real details: the matched points (tools_ship_points.py) that lie
inside the part's envelope are "this is it" clicks, the ones around it "this is not". A third of them is kept back, and out of a dozen prompt
choices per photo the ones that hold those points best are averaged. Where the choices disagree, or a known point of the part is missed, the
mask says "unknown" instead of "background".

object.json: "env" = shapes the part must stay inside: {"box": [x0,x1,y0,y1,z0,z1]}, {"prism": [[x,z],...], "y": [y0,y1]}, {"hull": [[x,y,z],...]};
             "exclude" = photos (or name beginnings) with another pose or another ship state.
usage (PYTHONPATH=.): python tools_part_masks.py env <object> <sheet.jpg>            envelope drawn into the best photos
                      python tools_part_masks.py sam <object> [--part i/n] [--dev cpu|cuda] [--threads 4] [--masks masks_auto]
                      python tools_part_masks.py sheet <object> <sheet.jpg>          the masks, worst first
masks: 255 the part, 0 not the part, 110 unknown"""
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np
import torch

import tools_object_masks as M
import tools_ship_points as SP

IMG = Path("work-rs-data2/control-mesh-ba13/dense/images")


def corners(s, g=0.0):
    if "hull" in s: P = np.array(s["hull"], float); m = P.mean(0); d = P - m; return m + d * (1 + g / np.maximum(np.linalg.norm(d, axis=1), 1e-6))[:, None]
    if "prism" in s or "seg" in s: return M.shape_corners(s, g)
    b = np.array(s["box"], float); return np.array([[x, y, z] for x in (b[0] - g, b[1] + g) for y in (b[2] - g, b[3] + g) for z in (b[4] - g, b[5] + g)])


def inside(P, s, g=0.0):
    """points inside a convex shape grown by g"""
    if "box" in s: b = np.array(s["box"], float).reshape(3, 2); return ((P >= b[:, 0] - g) & (P <= b[:, 1] + g)).all(1)
    if "seg" in s: c, A, h = M.shape_box(s); return (np.abs((P - c) @ A.T) <= h + g).all(1)
    if "prism" in s:
        h = cv2.convexHull(np.array(s["prism"], np.float32))[:, 0].astype(float); a, b = h, np.roll(h, -1, 0); c = h.mean(0); n = np.stack([(b - a)[:, 1], -(b - a)[:, 0]], 1); n /= np.linalg.norm(n, axis=1, keepdims=True); n *= np.sign(((a - c) * n).sum(1))[:, None]
        return ((P[:, None, [0, 2]] - a[None]) * n[None]).sum(2).max(1) <= g if True else None
    H = corners(s); T = []; n = len(H)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                q = np.cross(H[j] - H[i], H[k] - H[i]); L = np.linalg.norm(q)
                if L < 1e-9: continue
                q /= L; d = (H - H[i]) @ q
                if d.max() < 1e-6: T.append((q, H[i]))
                elif d.min() > -1e-6: T.append((-q, H[i]))
    return np.max([(P - a) @ q for q, a in T], axis=0) <= g


def in_env(P, ob, g=0.0):
    r = np.zeros(len(P), bool)
    for s in ob["env"]:
        k = inside(P, s, g)
        if "prism" in s: k &= (P[:, 1] >= s["y"][0] - g) & (P[:, 1] <= s["y"][1] + g)
        r |= k
    return r


def camera(c, a):
    R, C = np.array(a["R"]), np.array(a["C"]); f = np.array([c["fx"], c["fy"]]) * a["zoom"]; return lambda P: ((lambda Y: (np.stack([f[0] * Y[:, 0] / Y[:, 2] + c["cx"], f[1] * Y[:, 1] / Y[:, 2] + c["cy"]], 1), Y[:, 2]))((np.asarray(P, float) - C) @ R.T)), C, f[0]


def outline(ob, proj, crop, scale, g):
    x0, y0, x1, y1 = crop; m = np.zeros((max(1, round((y1 - y0) * scale)), max(1, round((x1 - x0) * scale))), np.uint8)
    for s in ob["env"]: uv, z = proj(corners(s, g)); h = cv2.convexHull(((uv - [x0, y0]) * scale).astype(np.float32)); cv2.fillPoly(m, [np.round(h[:, 0]).astype(np.int32)], 255)
    return m > 0


def load(o):
    d = M.OBJ / o.object; ob = json.load(open(d / "object.json", encoding="utf-8")); A = json.load(open(d / f"{o.align}.json"))["cams"]; cams = {c["name"]: c for c in SP.cameras()}; L = []; E = np.concatenate([corners(s) for s in ob["env"]]); ctr = (E.min(0) + E.max(0)) / 2
    for n, a in A.items():
        if M.excluded(n, ob) or (o.only and not any(n.startswith(q) for q in o.only.split(","))): continue
        pr, C, f = camera(cams[n], a); uv, z = pr(E); pxm = f / np.linalg.norm(C - ctr); w, h = cams[n]["w"], cams[n]["h"]
        if (z <= .1).any() or pxm < o.min_pxm: continue
        x0, y0 = np.maximum(uv.min(0) - .8 * pxm, 0).astype(int); x1, y1 = np.minimum(uv.max(0) + .8 * pxm, [w, h]).astype(int)
        if x1 - x0 < 32 or y1 - y0 < 24 or ((uv > 0) & (uv < [w, h])).all(1).mean() < .5: continue
        L.append(dict(name=n, proj=pr, C=C, pxm=pxm, crop=(int(x0), int(y0), int(x1), int(y1)), w=w, h=h))
    z = np.load(Path(o.points) / "points.npz"); z = {k: z[k] for k in ("X", "sd", "op", "oc", "ouv", "names")}; return d, ob, L, z


def spread(uv, n, rng):
    """n of the points, far apart in the picture"""
    if len(uv) <= n: return np.arange(len(uv))
    s = [int(rng.integers(len(uv)))]; d = np.linalg.norm(uv - uv[s[0]], axis=1)
    while len(s) < n: j = int((d * rng.uniform(.6, 1, len(d))).argmax()); s.append(j); d = np.minimum(d, np.linalg.norm(uv - uv[j], axis=1))
    return np.array(s)


def label(im, t, y=11, c=(90, 255, 90)):
    for col, w in (((0, 0, 0), 3), (c, 1)): cv2.putText(im, t, (3, y), 0, .36, col, w, cv2.LINE_AA)


def mosaic(T, w, cols, path):
    rows = []
    for i in range(0, len(T), cols): r = T[i:i + cols]; h = max(t.shape[0] for t in r); r = [cv2.copyMakeBorder(t, 0, h - t.shape[0] + 3, 0, 3, cv2.BORDER_CONSTANT) for t in r]; r += [np.zeros((h + 3, w + 3, 3), np.uint8)] * (cols - len(r)); rows.append(np.hstack(r))
    cv2.imwrite(path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def env_sheet(o):
    d, ob, L, z = load(o); X = z["X"]; ins = in_env(X, ob, .03); near = in_env(X, ob, .6) & ~in_env(X, ob, .12); nm = [str(n) for n in z["names"]]; L.sort(key=lambda r: -r["pxm"]); cnt, T = {}, []
    for r in L:
        s = SP.scene_of(r["name"])
        if cnt.get(s, 0) >= o.per: continue
        cnt[s] = cnt.get(s, 0) + 1; x0, y0, x1, y1 = r["crop"]; im = cv2.imdecode(np.fromfile(IMG / r["name"], np.uint8), 1)[y0:y1, x0:x1]; s_ = o.w / im.shape[1]; im = cv2.resize(im, None, fx=s_, fy=s_, interpolation=cv2.INTER_AREA if s_ < 1 else cv2.INTER_CUBIC)
        for j, q in enumerate(ob["env"]): uv, _ = r["proj"](corners(q)); h = cv2.convexHull(((uv - [x0, y0]) * s_).astype(np.float32)); cv2.polylines(im, [np.round(h).astype(np.int32)], True, [(0, 255, 255), (255, 200, 0), (255, 0, 255), (0, 160, 255), (120, 255, 120)][j % 5], 1, cv2.LINE_AA)
        k = z["oc"] == nm.index(r["name"])
        for (u, v), i in zip(z["ouv"][k], z["op"][k]):
            if ins[i] or near[i]: cv2.circle(im, (int((u - x0) * s_), int((v - y0) * s_)), 2, (0, 255, 0) if ins[i] else (0, 0, 255), -1, cv2.LINE_AA)
        label(im, f"{r['name'][:40]} {r['pxm']:.0f}px/m"); T.append(im)
    T = T[o.skip:o.skip + o.max]; mosaic(T, o.w, o.cols, o.sheet); print(f"{len(T)} photos of {len(L)}; {ins.sum()} points in the envelope; shots {cnt}")


def sam_masks(o):
    d, ob, L, z = load(o); torch.set_num_threads(o.threads); X, sd = z["X"], z["sd"].max(1); ins = in_env(X, ob, .03) & (sd < .2); out = ~in_env(X, ob, .15); nm = [str(n) for n in z["names"]]; md = d / o.masks; md.mkdir(exist_ok=True); i, n = (int(v) for v in o.part.split("/")); L = sorted(L, key=lambda r: r["name"])[i::n]
    import config
    from ultralytics import SAM
    sam = SAM(config.SAM_MODEL); rows = []; t0 = time.time(); hand = np.array(ob.get("pos", []), float).reshape(-1, 3)
    for q, r in enumerate(L):
        if o.resume and (md / (r["name"] + ".png")).is_file(): continue
        x0, y0, x1, y1 = r["crop"]; k = z["oc"] == nm.index(r["name"]); uv, op = z["ouv"][k].astype(float), z["op"][k]; inc = (uv[:, 0] > x0) & (uv[:, 0] < x1) & (uv[:, 1] > y0) & (uv[:, 1] < y1); P, N = uv[inc & ins[op]] - [x0, y0], uv[inc & out[op]] - [x0, y0]; im = cv2.imdecode(np.fromfile(IMG / r["name"], np.uint8), 1)[y0:y1, x0:x1]; sil = outline(ob, r["proj"], r["crop"], 1.0, o.grow); tight = outline(ob, r["proj"], r["crop"], 1.0, .03); rng = np.random.default_rng(q)
        if len(P) < 3 and len(hand): P = np.concatenate([P, r["proj"](hand)[0] - [x0, y0]])
        if len(P) < 3: continue
        kp, kn = rng.random(len(P)) < .33, rng.random(len(N)) < .33
        if (~kp).sum() < 3: kp[:] = False
        Pp, Pn = P[~kp], N[~kn]; ys, xs = np.nonzero(tight); box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]; j = []; near = Pn[np.array([sil[int(b), int(a)] for a, b in Pn], bool)] if len(Pn) else Pn
        lo, hi = Pp.min(0), Pp.max(0); pb = [float(max(lo[0] - .1 * r["pxm"], 0)), float(max(lo[1] - .1 * r["pxm"], 0)), float(hi[0] + .1 * r["pxm"]), float(hi[1] + .1 * r["pxm"])]
        for v in range(o.tries): a = Pp[spread(Pp, (4, 8, 12, 6)[v % 4], rng)]; b = near[spread(near, (3, 6, 8, 0)[v % 4], rng)] if len(near) else near; j.append((box if v % 3 else pb, [list(map(float, p)) for p in np.concatenate([a, b])], [1] * len(a) + [0] * len(b)))
        mx = max(len(a[1]) for a in j); res = sam(np.ascontiguousarray(im), bboxes=[a[0] for a in j], points=[a[1] + [[0., 0.]] * (mx - len(a[1])) for a in j], labels=[a[2] + [-1] * (mx - len(a[2])) for a in j], conf=.01, verbose=False, device=o.dev)[0]
        if res.masks is None: continue
        ms = []
        for m in res.masks.data.cpu().numpy() > .5: ms.append(m if m.shape == sil.shape else cv2.resize(m.astype(np.uint8), sil.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0)
        def hit(m, Q, w): m = cv2.dilate(m.astype(np.uint8), np.ones((w, w), np.uint8)) if w > 1 else m; return np.array([m[min(int(b), m.shape[0] - 1), min(int(a), m.shape[1] - 1)] for a, b in Q], bool).mean() if len(Q) else np.nan
        tp, tn = (P[kp] if kp.sum() >= 4 else P), (N[kn] if kn.sum() >= 4 else N); S = [(np.nan_to_num(hit(m, tp, 3)) - np.nan_to_num(hit(m & sil, tn, 1)) - .5 * (m & ~sil).sum() / max(m.sum(), 1), m) for m in ms]; S.sort(key=lambda a: -a[0]); top = [m for s, m in S if s > S[0][0] - .12][:6]; p = np.mean([m & sil for m in top], 0)
        ob_ = M.tidy(p > .5, max(12, .01 * r["pxm"] ** 2)); unk = (p > .15) & ~ob_ | (ob_ & (p < .75)) & False
        for a, b in P:
            if not ob_[min(int(b), ob_.shape[0] - 1), min(int(a), ob_.shape[1] - 1)]: g = np.zeros_like(sil, np.uint8); cv2.circle(g, (int(a), int(b)), max(2, int(.2 * r["pxm"])), 1, -1); unk |= (g > 0) & sil & ~ob_
        cov, bad, leak = hit(ob_, tp, 3), hit(ob_, tn, 1), 1 - np.mean([(m & sil).sum() / max(m.sum(), 1) for m in top]); full = np.zeros((r["h"], r["w"]), np.uint8); full[y0:y1, x0:x1] = np.where(ob_, 255, np.where(unk, 110, 0)); cv2.imwrite(str(md / (r["name"] + ".png")), full); rows.append((r["name"], len(P), len(N), round(float(np.nan_to_num(cov)), 3), round(float(np.nan_to_num(bad)), 3), round(float(leak), 3), round(float(ob_.sum() / max(tight.sum(), 1)), 3), round(float(r["pxm"]), 1)))
        if q % 25 == 24: print(f"{q + 1}/{len(L)} ({time.time() - t0:.0f} s)", flush=True)
    with open(md / f"score_{i}.csv", "w", encoding="utf-8") as f: f.write("photo,points,around,kept_back_covered,around_covered,leak,fill,px_per_m\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n")
    a = np.array([r[3:7] for r in rows]) if rows else np.zeros((1, 4)); print(f"{len(rows)} masks; kept-back points of the part covered: median {np.median(a[:, 0]):.2f}, worst tenth {np.percentile(a[:, 0], 10):.2f}; points around it covered: mean {a[:, 1].mean():.3f}; ({time.time() - t0:.0f} s)")


def sheet(o):
    d, ob, L, z = load(o); R = {}
    for f in (d / o.masks).glob("score_*.csv"):
        for l in list(open(f, encoding="utf-8"))[1:]: q = l.strip().split(","); R[q[0]] = [float(v) for v in q[1:]]
    L = [r for r in L if r["name"] in R]; key = {"worst": lambda r: R[r["name"]][2] - R[r["name"]][3], "best": lambda r: -r["pxm"], "name": lambda r: r["name"]}[o.order]; L.sort(key=key); T, cnt = [], {}
    for r in L:
        s = SP.scene_of(r["name"])
        if cnt.get(s, 0) >= o.per: continue
        cnt[s] = cnt.get(s, 0) + 1; x0, y0, x1, y1 = r["crop"]; im = cv2.imdecode(np.fromfile(IMG / r["name"], np.uint8), 1)[y0:y1, x0:x1]; m = cv2.imread(str(d / o.masks / (r["name"] + ".png")), 0)[y0:y1, x0:x1]; s_ = o.w / im.shape[1]; im = cv2.resize(im, None, fx=s_, fy=s_, interpolation=cv2.INTER_AREA if s_ < 1 else cv2.INTER_CUBIC); m = cv2.resize(m, im.shape[1::-1], interpolation=cv2.INTER_NEAREST); im[m == 255] = (.65 * im[m == 255] + .35 * np.array([40, 40, 255])).astype(np.uint8); im[m == 110] = (.65 * im[m == 110] + .35 * np.array([0, 220, 220])).astype(np.uint8); q = R[r["name"]]; cs, _ = cv2.findContours((m == 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, (0, 255, 0), 1); label(im, f"{r['name'][:36]} {r['pxm']:.0f}px/m"); label(im, f"n{q[0]:.0f} covered {q[2]:.2f} around {q[3]:.2f} leak {q[4]:.2f}", 23); T.append(im)
    T = T[o.skip:o.skip + o.max]; mosaic(T, o.w, o.cols, o.sheet); print(len(T), "of", len(L), "photos drawn")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("env", "sam", "sheet")); ap.add_argument("object"); ap.add_argument("sheet", nargs="?"); ap.add_argument("--align", default="align_p"); ap.add_argument("--points", default="work-rs-data2/ship-points/p5"); ap.add_argument("--masks", default="masks_auto"); ap.add_argument("--part", default="0/1"); ap.add_argument("--dev", default="cuda"); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--tries", type=int, default=12); ap.add_argument("--grow", type=float, default=.12); ap.add_argument("--min-pxm", type=float, default=9); ap.add_argument("--only"); ap.add_argument("--resume", action="store_true"); ap.add_argument("--per", type=int, default=2); ap.add_argument("--cols", type=int, default=5); ap.add_argument("--w", type=int, default=400); ap.add_argument("--skip", type=int, default=0); ap.add_argument("--max", type=int, default=30); ap.add_argument("--order", default="worst"); o = ap.parse_args(); dict(env=env_sheet, sam=sam_masks, sheet=sheet)[o.cmd](o)
