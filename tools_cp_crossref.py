"""Reference existing control points in aligned pictures where they are not clicked yet.

    python tools_cp_crossref.py <run-tag> <project.rsproj> <in.csv> <out.csv> [max_err_px]

Uses the cameras of gcp_curate3/<run-tag>_out/cams (selected component) and the clicks in in.csv.
For every point that triangulates well (>= 3 aligned clicks, inliers within 4 px, median <= max_err,
default 3 px at 1920 width):
  - it is projected into every aligned picture without a click for it (in frame, in front),
  - only pictures looking at it from a similar direction as one of the clicked pictures (< 35 deg)
    are tried, so a point that is only visible from one side is not referenced from the other side,
  - the clicked picture with the closest direction is the reference: its image is warped into the
    target view through a plane at the point (normal = mean of both viewing directions), and that
    41x41 patch is searched within +-25 px (1920 scale) of the projection (NCC > 0.82, clear peak),
  - finally the point is triangulated again with the new click; new clicks > 4 px off are dropped.
Images switched off as duplicates are skipped. Writes out.csv (old + new clicks), out.csv.log and
crossref_<point>.jpg check sheets (reference | new) in <run-tag>_out/crossref/.
"""
import collections
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import tools_save_analyse as T
from tools_auto_cp import imread_u
from tools_gcp_from_hull import read_cam

W = T.W.resolve()
RP, RS = 20, 25          # patch / search radius at 1920 width
MAX_ANGLE = 35.0


def K_of(c, w, h):
    s = max(w, h)
    return np.array([[c["f"] * s, 0, w / 2 + c["pp"][0] * s], [0, c["f"] * s, h / 2 + c["pp"][1] * s], [0, 0, 1.0]])


def proj(c, K, X):
    x = K @ (c["R"] @ (X - c["C"]))
    return x[:2] / x[2], x[2]


def grey(I):
    g = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 6)


class Img:
    cache = {}

    @classmethod
    def get(cls, p):
        if p not in cls.cache:
            I = imread_u(p)
            cls.cache[p] = (I, grey(I))
            if len(cls.cache) > 60:
                cls.cache.pop(next(iter(cls.cache)))
        return cls.cache[p]


def warp_ref(ref, cr, Kr, ct, Kt, X, n, u0, v0, r):
    """Reference image seen from the target camera around target pixel (u0, v0), radius r."""
    us, vs = np.meshgrid(np.arange(u0 - r, u0 + r + 1), np.arange(v0 - r, v0 + r + 1))
    pix = np.stack([us.ravel(), vs.ravel(), np.ones(us.size)])
    d = ct["R"].T @ (np.linalg.inv(Kt) @ pix)
    t = (n @ (X - ct["C"])) / (n @ d)
    P = ct["C"][:, None] + d * t
    q = Kr @ (cr["R"] @ (P - cr["C"][:, None]))
    mx = (q[0] / q[2]).reshape(us.shape).astype(np.float32)
    my = (q[1] / q[2]).reshape(us.shape).astype(np.float32)
    return cv2.remap(ref, mx, my, cv2.INTER_LINEAR, borderValue=np.nan)


def main(tag, proj_file, inp, outp, max_err=3.0):
    max_err = float(max_err)
    out = T.G / f"{tag}_out"
    (out / "crossref").mkdir(exist_ok=True)
    t = Path(proj_file).read_text(encoding="utf-8")
    base = Path(proj_file).parent
    files = [(base / f.replace("\\", "/")).resolve() for f in re.findall(r'<input [^>]*?fileName="([^"]*)"', t)]
    names = collections.Counter(f.name for f in files)
    usable = {f.as_posix().lower(): f for f in files if names[f.name] == 1 or "/input/" in f.as_posix()}
    cams = {}
    for x in (out / "cams").rglob("*.xmp"):
        c = read_cam(x)
        k = (W / x.relative_to(out / "cams")).with_suffix(".jpg").as_posix().lower()
        if c and c["f"] * 36 < 150 and k in usable:
            cams[k] = c
    size = {}

    def wh(k):
        if k not in size:
            size[k] = Image.open(usable[k]).size
        return size[k]

    rows = []
    for l in Path(inp).read_text(encoding="utf-8").splitlines():
        p = [q.strip() for q in l.split(",")]
        if len(p) >= 4:
            rows.append([p[0], p[1], float(p[2]), float(p[3])])
    clicks = collections.defaultdict(dict)       # point -> {img key: (u, v)}
    for path, pt, u, v in rows:
        clicks[pt][Path(path).resolve().as_posix().lower()] = (u, v)

    log, new_rows, stats = [], [], collections.Counter()
    for pt in sorted(clicks, key=lambda s: int(s.split()[-1])):
        obs = []
        for k, (u, v) in clicks[pt].items():
            if k in cams:
                w, h = wh(k)
                obs.append((k, u, v, cams[k], w, h, T.Pmat(cams[k], w, h)))
        if len(obs) < 3:
            continue
        X, e = T.robust(obs, tol=4.0)
        sc = np.array([1920 / max(o[4], o[5]) for o in obs])
        inl = [o for o, ee, s in zip(obs, e, sc) if ee * s < 4]
        if len(inl) < 3 or np.median(e * sc) > max_err:
            log.append(f"{pt}: not used (median {np.median(e * sc):.1f} px, {len(inl)} inliers)")
            continue
        X = T.triangulate(inl)
        dirs = {o[0]: (o[3]["C"] - X) / np.linalg.norm(o[3]["C"] - X) for o in inl}
        sheet, added = [], []
        for k, ct in cams.items():
            if k in clicks[pt]:
                continue
            w, h = wh(k)
            Kt = K_of(ct, w, h)
            (u0, v0), z = proj(ct, Kt, X)
            s = max(w, h) / 1920
            r, R = int(round(RP * s)), int(round(RS * s))
            if z <= 0 or not (r + R + 2 < u0 < w - r - R - 2 and r + R + 2 < v0 < h - r - R - 2):
                continue
            dt = (ct["C"] - X) / np.linalg.norm(ct["C"] - X)
            ang = {kk: np.degrees(np.arccos(np.clip(dt @ dd, -1, 1))) for kk, dd in dirs.items()}
            kr = min(ang, key=ang.get)
            if ang[kr] > MAX_ANGLE:
                stats["other side / too different"] += 1
                continue
            o = next(o for o in inl if o[0] == kr)
            cr, Kr = o[3], K_of(o[3], o[4], o[5])
            nrm = dt + dirs[kr]
            nrm /= np.linalg.norm(nrm)
            _, gref = Img.get(usable[kr])
            # reference patch around the reference click, seen from the target camera
            ur, vr = clicks[pt][kr]
            Xr = X                       # plane through X; the patch is centred on the projection of X
            patch = warp_ref(gref, cr, Kr, ct, Kt, Xr, nrm, int(round(u0)), int(round(v0)), r)
            if np.isnan(patch).any() or patch.std() < 3:
                stats["no texture / outside ref"] += 1
                continue
            # the reference click may not be exactly at the projection of X: shift by its offset
            (pu, pv), _ = proj(cr, Kr, X)
            off_ref = np.array([ur - pu, vr - pv])
            _, gt = Img.get(usable[k])
            ui, vi = int(round(u0)), int(round(v0))
            area = gt[vi - r - R:vi + r + R + 1, ui - r - R:ui + r + R + 1]
            res = cv2.matchTemplate(area, patch.astype(np.float32), cv2.TM_CCOEFF_NORMED)
            _, best, _, (px, py) = cv2.minMaxLoc(res)
            if best < 0.82:
                stats["no match"] += 1
                continue
            r2 = res.copy()
            r2[max(0, py - 4):py + 5, max(0, px - 4):px + 5] = -1
            if r2.max() > best - 0.07:
                stats["ambiguous"] += 1
                continue
            dx = dy = 0.0
            if 0 < px < res.shape[1] - 1:
                a, b, c = res[py, px - 1], res[py, px], res[py, px + 1]
                dx = 0.5 * (a - c) / (a - 2 * b + c + 1e-9)
            if 0 < py < res.shape[0] - 1:
                a, b, c = res[py - 1, px], res[py, px], res[py + 1, px]
                dy = 0.5 * (a - c) / (a - 2 * b + c + 1e-9)
            # matched position of X's patch centre; the reference click offset is tiny (inlier) - ignore it
            mu, mv = ui - R + px + dx + (u0 - ui), vi - R + py + dy + (v0 - vi)
            added.append((k, mu, mv, best, kr, ct, w, h))
        if not added:
            continue
        # consistency: triangulate with the new clicks, drop new ones > 4 px (1920)
        allo = inl + [(k, mu, mv, ct, w, h, T.Pmat(ct, w, h)) for k, mu, mv, _, _, ct, w, h in added]
        X2 = T.triangulate(allo)
        keep = []
        for k, mu, mv, best, kr, ct, w, h in added:
            (pu, pv), _ = proj(ct, K_of(ct, w, h), X2)
            if np.hypot(pu - mu, pv - mv) * 1920 / max(w, h) < 4:
                keep.append((k, mu, mv, best, kr))
            else:
                stats["inconsistent"] += 1
        for k, mu, mv, best, kr in keep:
            new_rows.append([str(usable[k]).replace("/", "\\"), pt, mu, mv])
            log.append(f"{pt}: + {usable[k].name} (ncc {best:.2f}, ref {usable[kr].name})")
            if len(sheet) < 16:
                I, _ = Img.get(usable[k])
                Ir, _ = Img.get(usable[kr])
                tiles = []
                for J, (a, b) in ((Ir, clicks[pt][kr]), (I, (mu, mv))):
                    s = max(J.shape[:2]) / 1920
                    R2 = int(60 * s)
                    Jp = cv2.copyMakeBorder(J, R2, R2, R2, R2, cv2.BORDER_CONSTANT)
                    c = cv2.resize(Jp[int(b) :int(b) + 2 * R2, int(a):int(a) + 2 * R2], (160, 160))
                    cv2.drawMarker(c, (80, 80), (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
                    tiles.append(c)
                tile = np.hstack(tiles)
                cv2.putText(tile, usable[k].stem[-26:], (2, 156), 0, 0.35, (0, 255, 255), 1)
                sheet.append(tile)
        stats["added"] += len(keep)
        if sheet:
            while len(sheet) % 4:
                sheet.append(np.zeros_like(sheet[0]))
            cv2.imwrite(str(out / "crossref" / f"crossref_{pt.replace(' ', '_')}.jpg"),
                        np.vstack([np.hstack(sheet[i:i + 4]) for i in range(0, len(sheet), 4)]))
        print(f"{pt}: +{len(keep)}", flush=True)
    with open(outp, "w", encoding="utf-8") as f:
        for path, pt, u, v in rows + new_rows:
            f.write(f"{path}, {pt}, {u:.2f}, {v:.2f}\n")
    Path(str(outp) + ".log").write_text("\n".join(log) + "\n", encoding="utf-8")
    print(dict(stats))


if __name__ == "__main__":
    main(*sys.argv[1:])
