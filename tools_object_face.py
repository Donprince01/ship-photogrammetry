"""Find a flat printed face of an object (the DREGGEN boom side: lettering + load plate) in every photo (2026-12-24).

Why: run31's cameras are right on the hull but 0.2-2 m off at the crane in many photos, which blurs the object run. The
lettering is flat and sharp, so its place in a photo measures that photo's error at the crane.

How: the face is a vertical plane y = const (BA12 m). Each photo's face region is straightened with the run's camera into
plane coordinates (right along the ship as seen from outside, down). A template of the lettering is searched there
(normalised cross-correlation over shift and scale), then fitted by Gauss-Newton on the printed parts only (shift, two
scales, roll, slant; the last four stay near the run's camera). The template is averaged over the best photos, which
sharpens it and removes any single photo's lighting and wires; its mean scale, roll and slant are those of the cameras.

faces.json in the object folder: {face: {"y": m, "side": "S"|"P", "x": [x0, x1], "z": [z0, z1],
    "points": {name: [x, z]}, "core": [x0, x1] of the lettering, "boxes": [[[x0, x1], [z0, z1]], ...] printed parts,
    "template": "start.png" or "seed": {photo: {name: [u, v]}}}}          seed = hand-measured rectified px

usage (PYTHONPATH=.): python tools_object_face.py <object> <face> [--rounds 3] [--min-pxm 10]
writes <object>/face_<face>.csv (per photo: score, shift in m, scales, px positions of the points), face_<face>.json (the
points on the final template), face_<face>_template.png and face_<face>_sheet.jpg (straightened matches, best first)."""
import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

import tools_object_masks as M

RUN = Path("work-rs-data2/shipsdf/run31")
RHO = 48.0                                                    # template resolution, px per metre
PRIOR = np.array([1e3, 1e3, 0.05, 0.04, 0.04, 0.06])          # a, b free; scales, roll and slant stay near the camera
cv2.setNumThreads(1)                                           # the photos are spread over threads instead


def pose(c):
    return c["R"] @ cv2.Rodrigues(-np.asarray(c["rot"], np.float64))[0]


class Face:
    def __init__(self, f):
        self.y, self.sgn = f["y"], 1.0 if f["side"] == "S" else -1.0      # seen from starboard the bow is on the right
        self.x0, self.x1 = f["x"]; self.z0, self.z1 = f["z"]
        self.left = self.x0 if self.sgn > 0 else self.x1                    # ship x of the template's left edge
        self.w, self.h = self.x1 - self.x0, self.z1 - self.z0
        self.mid = np.array([self.w / 2, self.h / 2])
        self.pts = {n: self.to_ab(*p) for n, p in f["points"].items()}
        self.seed, self.template = f.get("seed", {}), f.get("template")
        k = f.get("core", f["x"])                                             # the lettering (the plate changed over the years)
        self.core = sorted(self.to_ab(x, self.z1)[0] for x in k)
        self.boxes = [sorted(self.to_ab(x, 0)[0] for x in b[0]) + sorted(self.to_ab(0, z)[1] for z in b[1]) for b in f["boxes"]]
        self.off = [b[2] if len(b) > 2 else 0.0 for b in f["boxes"]]          # a part that stands off the face (m outward): the load plate

    def to_ab(self, x, z):
        """ship (x, z) -> metres right / down from the template's top-left corner"""
        return np.array([(x - self.left) * self.sgn, self.z1 - z])

    def mask(self, shape, rho):
        m = np.zeros(shape, bool)
        for a0, a1, b0, b1 in self.boxes:
            m[max(0, int(round(b0 * rho))):int(round(b1 * rho)) + 1, max(0, int(round(a0 * rho))):int(round(a1 * rho)) + 1] = True
        return m

    def out(self, ab):
        """how far the template places ab stand off the face (m)"""
        ab = np.atleast_2d(ab); o = np.zeros(len(ab))
        for (a0, a1, b0, b1), h in zip(self.boxes, self.off):
            if h:
                o[(ab[:, 0] >= a0) & (ab[:, 0] <= a1) & (ab[:, 1] >= b0) & (ab[:, 1] <= b1)] = h
        return o

    def project(self, c, ab, out=0.0):
        """plane metres (n, 2) -> rectified photo px with the run's camera"""
        ab = np.atleast_2d(ab)
        X = np.c_[self.left + self.sgn * ab[:, 0], np.full(len(ab), self.y) - self.sgn * out, self.z1 - ab[:, 1]]
        q = (X - c["C"]) @ pose(c).T
        return np.c_[c["fx"] * q[:, 0] / q[:, 2] + c["cx"], c["fy"] * q[:, 1] / q[:, 2] + c["cy"]], q[:, 2]

    def affine(self, p):
        """p = shift right, shift down (m), log scales, roll, slant about the template's middle -> 2x3 template m -> photo's plane m"""
        L = np.array([[np.exp(p[2]), p[5]], [p[4], np.exp(p[3])]])
        return np.c_[L, self.mid + p[:2] - L @ self.mid]


@lru_cache(maxsize=None)
def photo(name):
    return cv2.imdecode(np.fromfile(str(M.BA / "dense/images" / name), np.uint8), cv2.IMREAD_GRAYSCALE)


def straighten(face, c, im, rect, rho, A=None):
    """the photo resampled on the plane window rect = (a0, b0, a1, b1) m at rho px/m; A (2x3) maps template metres to the
    metres where the photo really shows them"""
    a0, b0, a1, b1 = rect
    nx, ny = int(round((a1 - a0) * rho)), int(round((b1 - b0) * rho))
    ga, gb = np.meshgrid(a0 + (np.arange(nx) + 0.5) / rho, b0 + (np.arange(ny) + 0.5) / rho)
    ab = np.c_[ga.ravel(), gb.ravel()]; h = face.out(ab)
    if A is not None:
        ab = ab @ A[:, :2].T + A[:, 2]
    uv, z = face.project(c, ab, h)
    if (z <= 0).any():
        return None, None
    u, v = uv[:, 0].reshape(ny, nx).astype(np.float32), uv[:, 1].reshape(ny, nx).astype(np.float32)
    # photo px per output px: blur the photo first when it is finer than the output
    k = max(np.hypot(np.diff(u, axis=1).mean(), np.diff(v, axis=1).mean()), np.hypot(np.diff(u, axis=0).mean(), np.diff(v, axis=0).mean()))
    x0, y0 = int(max(0, u.min() - 8)), int(max(0, v.min() - 8))
    x1, y1 = int(min(im.shape[1], u.max() + 9)), int(min(im.shape[0], v.max() + 9))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None, None
    crop = im[y0:y1, x0:x1].astype(np.float32)
    if k > 1.2:
        crop = cv2.GaussianBlur(crop, (0, 0), 0.45 * np.sqrt(k * k - 1))
    out = cv2.remap(crop, u - x0, v - y0, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, (u >= 0) & (v >= 0) & (u < im.shape[1] - 1) & (v < im.shape[0] - 1)


def ncc(a, b, m):
    if m.sum() < 20:
        return 0.0
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def down(t, rho):
    return t if rho >= RHO else cv2.resize(t, None, fx=rho / RHO, fy=rho / RHO, interpolation=cv2.INTER_AREA)


def seed_template(face, cams):
    """mean of the hand-measured photos, each straightened with the affine that puts its measured points in place"""
    acc = []
    for ph, picks in face.seed.items():
        c, names, dst = cams[ph], [n for n in picks if n in face.pts], []
        src = np.array([face.pts[n] for n in names])
        for n in names:                                                     # px -> plane metres by Newton
            ab = face.pts[n].copy()
            for _ in range(12):
                p, _ = face.project(c, ab); J = np.zeros((2, 2))
                for k in range(2):
                    e = np.zeros(2); e[k] = 1e-3; J[:, k] = (face.project(c, ab + e)[0][0] - p[0]) / 1e-3
                ab = ab + np.linalg.solve(J, np.array(picks[n]) - p[0])
            dst.append(ab)
        A = np.linalg.lstsq(np.c_[src, np.ones(len(src))], np.array(dst), rcond=None)[0].T
        t, _ = straighten(face, c, photo(ph), (0, 0, face.w, face.h), RHO, A)
        acc.append((t - t.mean()) / t.std())
    return np.mean(acc, 0).astype(np.float32)


def coarse(face, c, im, tmpl, pxm, reach=(2.8, 1.2)):
    """shift and scales by normalised cross-correlation in a window around the expected place -> start parameters"""
    rho = float(np.clip(pxm * 0.9, 8, 24)); ra, rb = reach
    win, ok = straighten(face, c, im, (-ra, -rb, face.w + ra, face.h + rb), rho)
    if win is None or ok.mean() < 0.5:
        return None
    win = np.where(ok, win, np.median(win[ok])).astype(np.float32); t0 = down(tmpl, rho); best = (-1,)
    for sx in (0.90, 0.93, 0.96, 0.98, 1.0, 1.02, 1.04, 1.07, 1.10):
        for sz in (0.96, 1.03):
            t = cv2.resize(t0, (int(round(t0.shape[1] * sx)), int(round(t0.shape[0] * sz))), interpolation=cv2.INTER_LINEAR)
            if t.shape[0] >= win.shape[0] or t.shape[1] >= win.shape[1]:
                continue
            _, v, _, (px, py) = cv2.minMaxLoc(cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED))
            if v > best[0]:
                best = (v, sx, sz, (px + t.shape[1] / 2) / rho - ra, (py + t.shape[0] / 2) / rho - rb)
    v, *q = best
    return np.array([q[2] - face.mid[0], q[3] - face.mid[1], np.log(q[0]), np.log(q[1]), 0.0, 0.0]) if v > 0 else None


def refine(face, c, im, t, m, rho, p):
    """Gauss-Newton on the masked, brightness-normalised difference between the photo and the template"""
    rect = (0, 0, t.shape[1] / rho, t.shape[0] / rho)
    tn = (t[m] - t[m].mean()) / t[m].std(); g = 1 / 4 / 0.15                     # about 4 px per independent sample

    def patch(q):
        w, ok = straighten(face, c, im, rect, rho, face.affine(q))
        if w is None or not (ok[:t.shape[0], :t.shape[1]] | ~m).all():
            return None
        w = w[:t.shape[0], :t.shape[1]][m]; return (w - w.mean()) / (w.std() + 1e-6)

    w = patch(p)
    if w is None:
        return None
    cost = lambda w, q: ((w - tn) ** 2).sum() * g + ((q / PRIOR) ** 2).sum()
    e, lam, step = cost(w, p), 1e-3, np.array([0.3 / rho, 0.3 / rho, 0.004, 0.012, 0.004, 0.012])
    for _ in range(20):
        J = []
        for k in range(6):
            d = np.zeros(6); d[k] = step[k]; w1 = patch(p + d)
            if w1 is None:
                return p
            J.append((w1 - w) / step[k])
        J = np.array(J).T; H = J.T @ J * g + np.diag(1 / PRIOR ** 2); r = J.T @ (tn - w) * g - p / PRIOR ** 2
        for _ in range(5):
            q = p + np.linalg.solve(H + lam * np.diag(np.diag(H)), r); w1 = patch(q); e1 = cost(w1, q) if w1 is not None else 1e18
            if e1 < e:
                break
            lam *= 6
        else:
            return p
        small = e - e1 < 2e-4 * e; p, w, e, lam = q, w1, e1, lam / 4
        if small:
            return p
    return p


def fit(face, c, im, tmpl, pxm, start=None):
    p = coarse(face, c, im, tmpl, pxm) if start is None else start
    if p is None:
        return None
    rho = float(np.clip(pxm, 10, RHO)); t = down(tmpl, rho).astype(np.float32); m = face.mask(t.shape, rho)
    p = refine(face, c, im, t, m, rho, p)
    if p is None:
        return None
    w, ok = straighten(face, c, im, (0, 0, t.shape[1] / rho, t.shape[0] / rho), rho, face.affine(p))
    w = w[:t.shape[0], :t.shape[1]]; ok = ok[:t.shape[0], :t.shape[1]] & m; k0, k1 = (int(round(k * rho)) for k in face.core)
    return dict(p=p, score=ncc(t, w, ok), core=ncc(t[:, k0:k1], w[:, k0:k1], ok[:, k0:k1]))


def corners(face, t):
    """outer corners of the lettering (bottom-left, bottom-right) and of the plate (top-left, bottom-right) on the template,
    in the order of face.pts, from the 50 % crossings between the light board and the dark print"""
    def edge(line, i0, i1, falling):                                     # px-edge coordinate of the crossing nearest to the expected place
        i0, i1 = max(0, int(i0)), min(len(line), int(i1)); l = line[i0:i1]; m = (np.percentile(l, 96) + np.percentile(l, 4)) / 2
        k = np.flatnonzero((l[:-1] >= m) & (l[1:] < m) if falling else (l[:-1] < m) & (l[1:] >= m))
        if not len(k):
            return np.nan
        k = k[np.argmin(np.abs(k + 0.5 - (i1 - i0) / 2))]; return i0 + k + 0.5 + (m - l[k]) / (l[k + 1] - l[k])

    q = [np.array(v) * RHO for v in face.pts.values()]; r = 0.10 * RHO; med = lambda v: float(np.nanmedian(v))
    (ax, ay), (bx, by), (cx, cy), (ex, ey) = q
    L = med([edge(t[j], ax - r, ax + r, True) for j in range(int(ay - 0.30 * RHO), int(ay - 0.08 * RHO))])                    # D: left edge of the stem
    Lb = med([edge(t[:, i], ay - r, ay + r, False) for i in range(int(L + 2), int(L + 4))])
    N = med([edge(t[j], bx - r, bx + r, False) for j in range(int(by - 0.30 * RHO), int(by - 0.08 * RHO))])                   # N: right edge of the stem
    Nb = med([edge(t[:, i], by - r, by + r, False) for i in range(int(N - 4), int(N - 1))])
    pl = med([edge(t[j], cx - r, cx + r, True) for j in range(int(cy + 4), int(ey - 4))]); pr = med([edge(t[j], ex - r, ex + r, False) for j in range(int(cy + 4), int(ey - 4))])
    pt = med([edge(t[:, i], cy - r, cy + r, True) for i in range(int(cx + 6), int(ex - 6))]); pb = med([edge(t[:, i], ey - r, ey + r, False) for i in range(int(cx + 6), int(ex - 6))])
    new = [np.array(v) / RHO for v in ((L, Lb), (N, Nb), (pl, pt), (pr, pb))]
    print("  corners on the template moved by " + ", ".join(f"{(a - b / RHO)[0] * 100:+.1f}/{(a - b / RHO)[1] * 100:+.1f} cm" for a, b in zip(new, q))
          + f"; lettering {(N - L) / RHO:.3f} m, plate {(pr - pl) / RHO:.3f} x {(pb - pt) / RHO:.3f} m")
    return {n: (v if np.isfinite(v).all() else np.array(face.pts[n])) for n, v in zip(face.pts, new)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("object"); ap.add_argument("face")
    ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--min-pxm", type=float, default=10)
    ap.add_argument("--good", type=float, default=0.75, help="score of the photos averaged into the next template")
    ap.add_argument("--good-pxm", type=float, default=25, help="and their resolution")
    o = ap.parse_args(); t_start = time.time()
    d, _ = M.load_object(o.object)
    face = Face(json.load(open(d / "faces.json", encoding="utf-8"))[o.face])
    cams = {c["name"]: c for c in M.cameras(RUN)[0]}
    if face.template:
        g = cv2.imread(str(d / face.template), cv2.IMREAD_GRAYSCALE).astype(np.float32); tmpl = (g - g.mean()) / g.std()
    else:
        tmpl = seed_template(face, cams)
    cand = []
    for n, c in cams.items():
        X = np.array([face.left + face.sgn * face.w / 2, face.y, face.z1 - face.h / 2]); w = c["C"] - X; dist = np.linalg.norm(w)
        uv, z = face.project(c, face.mid[None]); pxm = c["fx"] / dist
        if z[0] > 0 and -face.sgn * w[1] / dist > 0.10 and pxm >= o.min_pxm and -3 * pxm < uv[0, 0] < c["w"] + 3 * pxm and -3 * pxm < uv[0, 1] < c["h"] + 3 * pxm:
            cand.append((n, c, pxm, float(np.degrees(np.arctan2(face.sgn * w[0], -face.sgn * w[1])))))
    print(f"{len(cand)} photos look at the {o.face} face (>= {o.min_pxm:.0f} px/m)")
    res = {}
    for rnd in range(o.rounds):
        todo = [q for q in cand if rnd == 0 or (q[0] in res and res[q[0]]["score"] > 0.4)]       # later rounds start where the last one ended
        with ThreadPoolExecutor(8) as ex:
            new = list(ex.map(lambda q: fit(face, q[1], photo(q[0]), tmpl, q[2], res[q[0]]["p"] if rnd else None), todo))
        res = {q[0]: dict(r, pxm=q[2], az=q[3]) for q, r in zip(todo, new) if r}
        s = np.array([r["score"] for r in res.values()])
        print(f"round {rnd + 1}: {len(res)} fitted; score >= 0.8: {(s >= .8).sum()}, >= 0.7: {(s >= .7).sum()}, >= 0.6: {(s >= .6).sum()}  ({time.time() - t_start:.0f} s)")
        if rnd == o.rounds - 1:
            break
        good = sorted((n for n in res if res[n]["score"] >= o.good and res[n]["pxm"] >= o.good_pxm and abs(res[n]["az"]) < 55), key=lambda n: -res[n]["pxm"] * res[n]["score"])
        scenes, use = {}, []
        for n in good:                                                        # at most 3 frames per video scene
            if scenes.get(M.scene_of(n), 0) < 3 and len(use) < 16:
                scenes[M.scene_of(n)] = scenes.get(M.scene_of(n), 0) + 1; use.append(n)
        if len(use) < 4:
            continue
        # mean scale, roll and slant of the used photos (each source counts once) -> into the template, so it has the cameras' frame
        by = {}
        for n in use:
            by.setdefault(M.scene_of(n), []).append(res[n]["p"])
        pm = np.median([np.mean(v, 0) for v in by.values()], 0); pm[:2] = 0
        L = face.affine(pm)[:, :2]; B = np.c_[np.linalg.inv(L), face.mid - np.linalg.inv(L) @ face.mid]
        acc = []
        for n in use:
            A = face.affine(res[n]["p"]); w, ok = straighten(face, cams[n], photo(n), (0, 0, face.w, face.h), RHO, np.c_[A[:, :2] @ B[:, :2], A[:, :2] @ B[:, 2] + A[:, 2]])
            if w is not None and ok.all():
                acc.append((w - w.mean()) / (w.std() + 1e-6))
        tmpl = np.median(acc, 0).astype(np.float32)
        face.pts = {n: L @ (q - face.mid) + face.mid for n, q in face.pts.items()}
        for r in res.values():
            r["p"] = np.r_[r["p"][:2], r["p"][2:] - pm[2:]]
        print(f"  new template from {len(acc)} photos of {len(scenes)} sources; its scales, roll and slant corrected by {pm[2:].round(3)}")
    cv2.imwrite(str(d / f"face_{o.face}_template.png"), cv2.normalize(tmpl, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8))
    face.pts = corners(face, tmpl)
    names = list(face.pts); P = np.array([face.pts[n] for n in names])
    json.dump({"y": face.y, "points_xz": {n: [float(face.left + face.sgn * q[0]), float(face.z1 - q[1])] for n, q in face.pts.items()}, "left": face.left, "top": face.z1, "sgn": face.sgn, "rho": RHO},
              open(d / f"face_{o.face}.json", "w"), indent=1)
    order = sorted(res.items(), key=lambda kv: -kv[1]["score"])
    with open(d / f"face_{o.face}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["photo", "px_per_m", "azimuth_off_normal", "score", "core", "shift_right_m", "shift_down_m", "scale_x", "scale_z", "roll", "slant"] + [f"{n}_{k}" for n in names for k in "uv"])
        for n, r in order:
            A = face.affine(r["p"]); uv, _ = face.project(cams[n], P @ A[:, :2].T + A[:, 2], face.out(P))
            w.writerow([n, round(r["pxm"], 1), round(r["az"], 1), round(r["score"], 3), round(r["core"], 3)] + [round(float(v), 4) for v in (r["p"][0], r["p"][1], np.exp(r["p"][2]), np.exp(r["p"][3]), r["p"][4], r["p"][5])]
                       + [round(float(v), 2) for v in uv.ravel()])
    tiles = []
    for n, r in order:
        w, ok = straighten(face, cams[n], photo(n), (-0.4, -0.3, face.w + 0.4, face.h + 0.3), 40, face.affine(r["p"]))
        if w is None:
            continue
        lo, hi = np.percentile(w[ok], (1, 99)) if ok.any() else (0, 255)
        t = cv2.cvtColor(np.clip((w - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        for q in P:
            cv2.drawMarker(t, tuple(int(round(v)) for v in ((q + (0.4, 0.3)) * 40)), (0, 0, 255), cv2.MARKER_CROSS, 9, 1)
        for col, k in (((0, 0, 0), 3), ((0, 255, 255), 1)):
            cv2.putText(t, f"{r['score']:.2f}/{r['core']:.2f} {n[:30]}", (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, k, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % 6:
        tiles.append(np.full_like(tiles[0], 30))
    cv2.imwrite(str(d / f"face_{o.face}_sheet.jpg"), np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {d / ('face_' + o.face + '.csv')}, template and sheet ({len(res)} photos, {time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
