"""Fit a parametric part (box, tube, frame: anything with known edges) to its edges in all photos at once.

The parts put back into the ship's mesh (oil-recovery arms, gangway, towrope guides, compass-deck house ...) were measured in a
few photos through the cameras of run31. With the ship-wide cameras of control-mesh-ba13 the photos agree to about 3 cm, so a
part can be fitted to every photo that sees it: its edges are projected, the strongest step in brightness near each edge is
found, and position, size and turn of the part are solved from all of them (robust least squares, a few rounds with a
shrinking search width).

as a module:
    F = Fitter(blocker=sdf)                 sdf(P) -> signed distance (m) of the ship, to leave out photos where it hides the part
    r = F.fit(name, segs, free="dx dy dz sx", start=..., view=(side vector, max angle), ...)
        segs: (n, 2, 3) ends of the edges in metres; normals: (n, 2, 3) of the two faces at each edge (0 0 0 = always drawn),
        or tubes=[(path (m, 3), radius), ...] whose outline is used
    r.move(P) -> P in the fitted place; r.report -> one line; F.sheet(r, out.jpg) -> overlay to look at
X' = c + diag(1 + sx, 1 + sy, 1 + sz) Rot(wx, wy, wz) (X - c) + (dx, dy, dz)          c = centre of the part"""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from tools_sil_eval import read_cameras

BA = Path("work-rs-data2/control-mesh-ba13")
TRUST = Path("work-rs-data2/shipsdf/run32_inputs/photo_trust_ba13.txt")
PAR = ["dx", "dy", "dz", "sx", "sy", "sz", "wx", "wy", "wz"]
PRIOR = dict(dx=.6, dy=.6, dz=.4, sx=.04, sy=.06, sz=.06, wx=.03, wy=.03, wz=.03)


def scene(n):
    return "_".join(n.split("_")[:-1]) if "_s0" in n else n


def rot(w):
    return cv2.Rodrigues(np.asarray(w, float))[0]


def box_edges(c):
    """12 edges and their two face normals of a hexahedron c[2, 2, 2, 3]"""
    c = np.asarray(c, float); ctr = c.reshape(-1, 3).mean(0); S, N = [], []

    def nrm(ax, i):
        f = np.take(c, i, ax).reshape(4, 3); n = np.cross(f[1] - f[0], f[2] - f[0]); n /= max(np.linalg.norm(n), 1e-9)
        return n if n @ (f.mean(0) - ctr) > 0 else -n
    for ax in range(3):
        o = [k for k in range(3) if k != ax]
        for i in range(2):
            for j in range(2):
                a = [0, 0, 0]; a[o[0]], a[o[1]] = i, j; b = list(a); a[ax], b[ax] = 0, 1
                S.append((c[tuple(a)], c[tuple(b)])); N.append((nrm(o[0], i), nrm(o[1], j)))
    return np.array(S), np.array(N)


class Result:
    def __init__(self, name, c0, p):
        self.name, self.c0, self.p = name, np.asarray(c0, float), dict(p)

    def mats(self):
        p = self.p
        return np.diag([1 + p["sx"], 1 + p["sy"], 1 + p["sz"]]) @ rot([p["wx"], p["wy"], p["wz"]]), np.array([p["dx"], p["dy"], p["dz"]])

    def move(self, P):
        A, d = self.mats(); P = np.asarray(P, float)
        return self.c0 + (P - self.c0) @ A.T + d

    def back(self, P):
        A, d = self.mats(); P = np.asarray(P, float)
        return self.c0 + (P - self.c0 - d) @ np.linalg.inv(A).T


class Fitter:
    def __init__(self, blocker=None, ba=BA, trust=TRUST, limit=.6):
        self.ba, self.blocker = Path(ba), blocker; self.cams = read_cameras(ba); tr = {}
        for l in open(trust, encoding="utf-8"):
            f = l.rstrip("\n").split("\t")
            if len(f) > 1:
                try:
                    tr[f[0].casefold()] = float(f[1])
                except ValueError:
                    pass
        self.cams = [c for c in self.cams if tr.get(c["name"].casefold(), 9) <= limit]
        for c in self.cams:
            c["C"] = -c["R"].T @ c["t"]
        self.im, self.mk = {}, {}

    def photo(self, c):
        n = c["name"]
        if n not in self.im:
            a = cv2.imread(str(self.ba / "dense/images" / n)); self.im[n] = cv2.imread(str(self.ba / "realityscan/input" / n)) if a is None else a
        return self.im[n]

    def mask(self, c):
        """the photo's ship mask, grown a little (what stands in front of the ship is cut out of it)"""
        n = c["name"]
        if n not in self.mk:
            m = cv2.imread(str(self.ba / "fusion-masks-orig" / (n + ".png")), 0); self.mk[n] = None if m is None else cv2.dilate((m > 127).astype(np.uint8), np.ones((9, 9), np.uint8))
        return self.mk[n]

    def on_ship(self, c, uv):
        m = self.mask(c)
        if m is None:
            return np.ones(len(uv), bool)
        x, y = (uv[:, 0] * m.shape[1] / c["w"]).astype(int).clip(0, m.shape[1] - 1), (uv[:, 1] * m.shape[0] / c["h"]).astype(int).clip(0, m.shape[0] - 1); return m[y, x] > 0

    def proj(self, c, P):
        Y = P @ c["R"].T + c["t"]; z = np.maximum(Y[..., 2], .05)
        return np.stack([c["fx"] * Y[..., 0] / z + c["cx"], c["fy"] * Y[..., 1] / z + c["cy"]], -1), Y[..., 2]

    def free_line(self, C, P, box, reach=45.0, step=.35):
        """share of the points P that see camera C without the ship in between (the part's own box is passed over)"""
        if self.blocker is None:
            return np.ones(len(P), bool)
        d = C - P; L = np.linalg.norm(d, axis=1); d /= L[:, None]; s = np.arange(.4, min(reach, L.min() - 1), step); Q = P[:, None] + s[None, :, None] * d[:, None]; lo, hi = box
        out = ~((Q > lo) & (Q < hi)).all(-1) & (Q[..., 2] < 32) & (np.abs(Q[..., 1]) < 11) & (Q[..., 0] > -2) & (Q[..., 0] < 102); hid = np.zeros(out.shape, bool)
        if out.any():
            hid[out] = self.blocker(Q[out]) < -.06
        return ~(hid.sum(1) >= 2)

    def choose(self, S, view, top, min_px, per_scene, names, skip, inside=.6):
        ctr = S.reshape(-1, 3).mean(0); P = np.concatenate([S[:, 0], S[:, 1], S.mean(1)]); box = (P.min(0) - .5, P.max(0) + .5); out = []
        for c in self.cams:
            n = c["name"].casefold()
            if names and not any(n.startswith(q.casefold()) for q in names) or any(n.startswith(q.casefold()) for q in skip):
                continue
            v = c["C"] - ctr; d = np.linalg.norm(v)
            if view is not None and np.degrees(np.arccos(np.clip(v @ view[0] / d / np.linalg.norm(view[0]), -1, 1))) > view[1]:
                continue
            uv, z = self.proj(c, P); inn = (z > .5) & (uv[:, 0] > 5) & (uv[:, 0] < c["w"] - 6) & (uv[:, 1] > 5) & (uv[:, 1] < c["h"] - 6); px = c["fx"] / d
            if px < min_px or inn.mean() < inside:
                continue
            out.append((min(px, 60) * inn.mean(), c, px))
        out.sort(key=lambda r: -r[0]); seen, sel = {}, []
        for sc, c, px in out:
            k = scene(c["name"])
            if seen.get(k, 0) >= per_scene:
                continue
            q = P[:: max(1, len(P) // 60)]
            if self.on_ship(c, self.proj(c, q)[0]).mean() < .6:
                continue
            f = self.free_line(c["C"], q, box)
            if f.mean() < .5:
                continue
            seen[k] = seen.get(k, 0) + 1; sel.append((c, px, float(f.mean())))
            if len(sel) == top:
                break
        return sel

    def outline(self, c, S, N, tubes):
        """edges of the part that this camera can see: (n, 2, 3)"""
        out = []
        if S is not None and len(S):
            m = S.mean(1); v = c["C"] - m
            if N is None:
                out.append(S)
            else:
                f = np.einsum("nki,ni->nk", N, v) > 0; z = (np.abs(N).sum(-1) == 0).any(1); out.append(S[z | f.any(1)])
        for path, r in tubes or []:
            a, b = path[:-1], path[1:]; t = b - a; v = c["C"] - (a + b) / 2; n = np.cross(t, v); L = np.linalg.norm(n, axis=1); k = L > 1e-6; n = n[k] / L[k][:, None] * r
            out += [np.stack([a[k] + n, b[k] + n], 1), np.stack([a[k] - n, b[k] - n], 1)]
        return np.concatenate(out)

    def measure(self, c, px, E, width, bit=.35):
        """for bits of the edges: photo offset (px) along the edge's normal to the strongest step, with weight"""
        img = self.photo(c); rows = []
        for a, b in E:
            L = np.linalg.norm(b - a)
            if L < .12:
                continue
            k = max(1, int(round(L / bit)))
            for i in range(k):
                p, q = a + (b - a) * i / k, a + (b - a) * (i + 1) / k; uv, z = self.proj(c, np.array([p, q, (p + q) / 2]))
                if (z < .5).any():
                    continue
                t = uv[1] - uv[0]; l = np.linalg.norm(t)
                if l < 2.5 or not ((uv > 4) & (uv < [c["w"] - 5, c["h"] - 5])).all():
                    continue
                rows.append((uv[2], t / l, l, (p + q) / 2))
        if not rows:
            return None
        ok = self.on_ship(c, np.array([r[0] for r in rows])); rows = [r for r, k in zip(rows, ok) if k]
        if not rows:
            return None
        m = np.array([r[0] for r in rows]); t = np.array([r[1] for r in rows]); l = np.array([r[2] for r in rows]); X = np.array([r[3] for r in rows]); n = np.c_[-t[:, 1], t[:, 0]]; W = max(3.0, width * px); d = np.arange(-W - 1, W + 1.01, .5); s = np.linspace(-.42, .42, 9)
        G = m[:, None, None] + s[None, :, None, None] * (l[:, None] * t)[:, None, None] + d[None, None, :, None] * n[:, None, None]; g = cv2.remap(img, G[..., 0].reshape(len(m), -1).astype(np.float32), G[..., 1].reshape(len(m), -1).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        p = g.reshape(len(m), len(s), len(d), 3).astype(np.float32).mean(1); sig = max(1.2, .012 * px / .5); p = cv2.GaussianBlur(p, (0, 0), sigmaX=sig, sigmaY=1e-6) if False else np.stack([cv2.GaussianBlur(p[..., q], (2 * int(3 * sig) + 1, 1), sig) for q in range(3)], -1)
        e = np.linalg.norm(np.gradient(p, axis=1) / .5, axis=2); w = e * np.exp(-.5 * (d / (.55 * W)) ** 2); w[:, np.abs(d) > W] = 0; j = np.argmax(w, 1); return X, n, m, d[j], e[np.arange(len(j)), j]

    def fit(self, name, segs=None, normals=None, tubes=None, free="dx dy dz", start=None, view=None, top=14, min_px=14, per_scene=1, names=None, skip=(), widths=(.30, .22, .15, .11, .08, .08), prior=None, inside=.6, photos=None):
        t0 = time.time(); S0 = np.zeros((0, 2, 3)) if segs is None else np.asarray(segs, float); T0 = [(np.asarray(q, float), r) for q, r in tubes or []]; allp = np.concatenate([S0.reshape(-1, 3)] + [q for q, _ in T0]); c0 = (allp.min(0) + allp.max(0)) / 2
        R = Result(name, c0, {k: 0.0 for k in PAR}); R.p.update(start or {}); free = free.split(); pr = dict(PRIOR, **(prior or {})); p0 = dict(R.p); st = lambda: np.concatenate([R.move(S0.reshape(-1, 3)).reshape(-1, 2, 3)] + [np.stack([R.move(q[:-1]), R.move(q[1:])], 1) for q, _ in T0])
        sel = photos or self.choose(st(), view, top, min_px, per_scene, names, skip, inside); R.sel, R.segs, R.normals, R.tubes = sel, S0, normals, T0; R.err_cm, R.n = np.nan, 0
        if len(sel) < 2:
            R.report = f"{name}: only {len(sel)} photos"; return R
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(lambda q: self.photo(q[0]), sel))
        for it, wd in enumerate(widths):
            A, D = R.mats(); Sm = R.move(S0.reshape(-1, 3)).reshape(-1, 2, 3); Nm = None if normals is None else np.einsum("nki,ji->nkj", np.asarray(normals, float), np.linalg.inv(A).T); Tm = [(R.move(q), r) for q, r in T0]
            with ThreadPoolExecutor(6) as ex:
                got = list(ex.map(lambda q: self.measure(q[0], q[1], self.outline(q[0], Sm, Nm, Tm), wd), sel))
            J, r, w, who = [], [], [], []
            for i, g in enumerate(got):
                if g is None:
                    continue
                X, n, m, off, e = g; c, px = sel[i][0], sel[i][1]; Y = X @ c["R"].T + c["t"]; z = Y[:, 2]; dU = (c["fx"] * (c["R"][0] - (Y[:, 0] / z)[:, None] * c["R"][2]) / z[:, None], c["fy"] * (c["R"][1] - (Y[:, 1] / z)[:, None] * c["R"][2]) / z[:, None]); dn = n[:, :1] * dU[0] + n[:, 1:] * dU[1]
                B = R.back(X) - c0; rb = B @ rot([R.p["wx"], R.p["wy"], R.p["wz"]]).T; cols = []
                for k in free:
                    v = np.zeros_like(X); a = "xyz".index(k[1])
                    if k[0] == "d":
                        v[:, a] = 1
                    elif k[0] == "s":
                        v[:, a] = rb[:, a]
                    else:
                        ax = np.zeros(3); ax[a] = 1; v = np.cross(ax, rb)
                    cols.append((dn * v).sum(1))
                cm = 100 / px; J.append(np.array(cols).T * cm); r.append(off * cm); w.append(np.minimum(e, 25) / 25 / (1.0 + cm ** 2) / np.sqrt(len(off))); who += [i] * len(off)
            J, r, w, who = np.concatenate(J), np.concatenate(r), np.concatenate(w), np.array(who); w = w / w.mean(); x = np.zeros(len(free)); now = np.array([R.p[k] - p0[k] for k in free]); ps = np.array([pr[k] for k in free]); sc = max(3.0, 100 * wd / 3)
            nph = len(sel); cnt = np.maximum(np.bincount(who, minlength=nph), 1)
            for _ in range(25):
                e = r - J @ x; hitp = np.bincount(who, np.abs(e) < 1.2 * sc, nph) / cnt; pw = np.clip((hitp - .25) / .35, .05, 1) if it > 0 else np.ones(nph); v = w * pw[who] / (1 + (e / sc) ** 2) ** 2; H = (J * v[:, None]).T @ J / 9 + np.diag(1 / ps ** 2); x = np.linalg.solve(H, (J * v[:, None]).T @ r / 9 - now / ps ** 2)
            for k, q in zip(free, x):
                R.p[k] += float(q)
            e = r - J @ x; good = np.abs(e) < sc
        cov = np.linalg.inv(H); per = np.array([np.median(e[who == i]) if (who == i).sum() > 3 else np.nan for i in range(len(sel))]); R.sure = {k: float(np.sqrt(cov[i, i] * len(sel) / 4)) for i, k in enumerate(free)}
        R.err_cm, R.n, R.on = float(np.median(np.abs(e[good]))), len(sel), float((v[good].sum()) / max(v.sum(), 1e-9)); R.hit = float(np.mean(np.abs(e[pw[who] > .3]) < 4)); R.used = int((pw > .3).sum()); R.pw = [round(float(q), 2) for q in pw]; R.per = [(sel[i][0]["name"], None if np.isnan(per[i]) else round(float(per[i]), 1)) for i in range(len(sel))]; f = lambda k: f"{k} {100 * R.p[k]:+.1f}" + (" cm" if k[0] == "d" else " %" if k[0] == "s" else " crad")
        R.report = f"{name}: {R.used} of {R.n} photos, {100 * R.hit:.0f} % of the edge bits within 4 cm, these are {R.err_cm:.1f} cm off (median); " + ", ".join(f(k) + f" (+-{100 * R.sure[k]:.1f})" for k in free) + f" ({time.time() - t0:.0f} s)"
        return R

    def sheet(self, R, out, h=360, cols=3, top=9, pad=.6, before=False, others=()):
        """the part's outline drawn into its photos: red = fitted, yellow = where it started (before=True)"""
        tiles = []
        for c, px, fr in R.sel[:top]:
            img = self.photo(c).copy(); A, _ = R.mats(); Sm = R.move(R.segs.reshape(-1, 3)).reshape(-1, 2, 3); Nm = None if R.normals is None else np.einsum("nki,ji->nkj", np.asarray(R.normals, float), np.linalg.inv(A).T); E = self.outline(c, Sm, Nm, [(R.move(q), r) for q, r in R.tubes]); uv, z = self.proj(c, E); m = uv.reshape(-1, 2); g = pad * px
            x0, y0 = np.maximum(m.min(0) - g, 0).astype(int); x1, y1 = np.minimum(m.max(0) + g, [c["w"], c["h"]]).astype(int)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            s = min(h / (y1 - y0), 2.2 * h / (x1 - x0)); cr = cv2.resize(img[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC); dr = lambda E, col: [cv2.line(cr, tuple(int(v) for v in (a - [x0, y0]) * s * 8), tuple(int(v) for v in (b - [x0, y0]) * s * 8), col, 1, cv2.LINE_AA, 3) for a, b in E]
            if before:
                q, _ = self.proj(c, self.outline(c, R.segs, R.normals, R.tubes)); dr(q, (0, 220, 255))
            for o in others:
                q, _ = self.proj(c, o); dr(q, (255, 160, 0))
            dr(uv, (0, 0, 255)); cv2.putText(cr, f"{c['name'][:30]} {px:.0f} px/m", (4, 14), 0, .42, (0, 0, 0), 3); cv2.putText(cr, f"{c['name'][:30]} {px:.0f} px/m", (4, 14), 0, .42, (0, 255, 0), 1); tiles.append(cr)
        if not tiles:
            return
        rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]; rows = [np.hstack([cv2.copyMakeBorder(t, 0, max(q.shape[0] for q in r) - t.shape[0], 0, 5, cv2.BORDER_CONSTANT) for t in r]) for r in rows]; W = max(r.shape[1] for r in rows); cv2.imwrite(str(out), np.vstack([cv2.copyMakeBorder(r, 0, 5, 0, W - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 90])
