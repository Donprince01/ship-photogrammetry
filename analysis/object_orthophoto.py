"""True orthophotos of an object: its mesh gives the depth of every pixel, the photos with cameras corrected at the object
give the colour. Every part then sits at its exact place (no parallax), so the picture can be traced in Rhino at true scale.

usage (PYTHONPATH=.): python analysis/object_orthophoto.py <object> <mesh.obj> <out folder> [--views s,p,a,t] [--ppm 100]
    [--box x0,x1,y0,y1,z0,z1] [--photos a.jpg,b.jpg] [--top 6] [--masks masks_parts4]
writes <out>/<view>.png (with alpha: transparent where no photo sees the mesh), <view>_depth.npy and orthophoto.json
(BA metres of the picture corners). The best photo wins per pixel (pixels per metre x sharpness x how square-on), the next
ones fill what it does not see."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools_object_masks as M  # noqa: E402
from analysis.object_shaded import NAME, VIEW  # noqa: E402
from tools_sil_eval import read_obj  # noqa: E402


def surface(V, F, step, seed=0):
    """points on the mesh about every `step` metres, with their face"""
    T = V[F]; A = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    k = np.maximum(1, np.ceil(3 * A / step ** 2)).astype(int); i = np.repeat(np.arange(len(F)), k)
    rng = np.random.default_rng(seed); a, b = rng.random(len(i)), rng.random(len(i)); f = a + b > 1; a[f], b[f] = 1 - a[f], 1 - b[f]
    return T[i, 0] + a[:, None] * (T[i, 1] - T[i, 0]) + b[:, None] * (T[i, 2] - T[i, 0]), i


def ortho_depth(P, lo, hi, view, ppm):
    """coordinate towards the eye of the nearest surface point per pixel (nan = empty); picture x, y axes in the BA frame"""
    r, u, e = (np.array(a, float) for a in VIEW[view]); q = np.array([lo, hi])
    x0, y1 = (q @ r).min(), (q @ u).max(); W, H = (int(np.ceil(abs((hi - lo) @ np.abs(a)) * ppm)) for a in (r, u))
    ix, iy = ((P @ r - x0) * ppm).astype(int), ((y1 - P @ u) * ppm).astype(int); ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    D = np.full(H * W, -1e9); np.maximum.at(D, (iy * W + ix)[ok], (P @ e)[ok]); D = D.reshape(H, W).astype(np.float32)
    empty = D < -1e8; fill = cv2.dilate(D, np.ones((3, 3), np.uint8))                                        # one-pixel gaps between samples
    n = cv2.blur((~empty).astype(np.float32), (3, 3)); D = np.where(empty & (n > 0.45), fill, D)
    m = cv2.medianBlur(D, 5); D = np.where((D > -1e8) & (m > -1e8), m, D)
    return np.where(D < -1e8, np.nan, D), (r, u, e, x0, y1)


def photo_maps(c, X, ok, P):
    """photo pixel of every orthophoto pixel (points X where ok) and whether the photo sees it (z-buffer of surface points P)"""
    f = lambda Y: (Y - c["C"]) @ np.asarray(c["R"]).T
    q = f(P); z = q[:, 2]; u, v = c["fx"] * q[:, 0] / z + c["cx"], c["fy"] * q[:, 1] / z + c["cy"]
    x0, y0 = int(max(0, u.min() - 4)), int(max(0, v.min() - 4)); x1, y1 = int(min(c["w"], u.max() + 4)), int(min(c["h"], v.max() + 4))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    W, H = x1 - x0, y1 - y0; k = (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
    Z = np.full(W * H, 1e9); np.minimum.at(Z, ((v[k] - y0).astype(int) * W + (u[k] - x0).astype(int)), z[k])
    Z = cv2.erode(Z.reshape(H, W).astype(np.float32), np.ones((3, 3), np.uint8))
    q = f(X); zz = q[..., 2]; mu, mv = c["fx"] * q[..., 0] / zz + c["cx"], c["fy"] * q[..., 1] / zz + c["cy"]
    inside = ok & (mu >= x0) & (mu < x1 - 1) & (mv >= y0) & (mv < y1 - 1)
    iu, iv = np.where(inside, mu - x0, 0).astype(int), np.where(inside, mv - y0, 0).astype(int)
    return mu.astype(np.float32), mv.astype(np.float32), inside & (zz < Z[iv, iu] + 0.10)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("object"); ap.add_argument("mesh"); ap.add_argument("out")
    ap.add_argument("--views", default="s,p,a,t"); ap.add_argument("--ppm", type=float, default=100); ap.add_argument("--box"); ap.add_argument("--align", default="align.json")
    ap.add_argument("--photos"); ap.add_argument("--skip", default="", help="photo names to leave out"); ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--max-angle", type=float, default=35); ap.add_argument("--masks", help="mask folder: only photo pixels on the object itself count")
    o = ap.parse_args()
    d, ob = M.load_object(o.object); out = Path(o.out); out.mkdir(parents=True, exist_ok=True)
    cams = M.cameras(Path("work-rs-data2/shipsdf/run31"), align=d / o.align)[0]
    box = [float(v) for v in o.box.split(",")] if o.box else ob["box"]; lo, hi = np.array(box[0::2], float), np.array(box[1::2], float)
    V, F = (np.asarray(a) for a in read_obj(o.mesh)); V = V.astype(float); F = F.astype(int); c_ = V[F].mean(1); F = F[((c_ >= lo) & (c_ <= hi)).all(1)]
    P, _ = surface(V, F, 1.0 / o.ppm); X0 = (lo + hi) / 2; info = {}
    for view in o.views.split(","):
        D, (r, u, e, x0, y1) = ortho_depth(P, lo, hi, view, o.ppm); H, W = D.shape; ok = np.isfinite(D)
        gx, gy = np.meshgrid(x0 + (np.arange(W) + .5) / o.ppm, y1 - (np.arange(H) + .5) / o.ppm)
        X = gx[..., None] * r + gy[..., None] * u + np.where(ok, D, 0)[..., None] * e
        cand = []
        for c in cams:
            if c["name"] in o.skip.split(",") or (o.photos and c["name"] not in o.photos.split(",")):
                continue
            v = np.asarray(c["C"]) - X0; dist = np.linalg.norm(v); ang = np.degrees(np.arccos(np.clip(v @ e / dist, -1, 1)))
            if ang > o.max_angle:
                continue
            im = cv2.imdecode(np.fromfile(str(M.BA / "dense/images" / c["name"]), np.uint8), 1); q = (X0 - c["C"]) @ np.asarray(c["R"]).T
            a, b = c["fx"] * q[0] / q[2] + c["cx"], c["fy"] * q[1] / q[2] + c["cy"]; pxm = c["fx"] / dist; k = int(4 * pxm)
            g = cv2.cvtColor(im[max(0, int(b) - k // 2):int(b) + k // 2, max(0, int(a) - k):int(a) + k], cv2.COLOR_BGR2GRAY) if im is not None else None
            if g is None or g.size < 400:
                continue
            sh = cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.0), cv2.CV_32F).std() / (g.std() + 1e-3)
            cand.append((pxm * min(sh, 0.25) ** 0.5 * np.cos(np.radians(ang)) ** 2, c, im, ang, pxm))
        cand.sort(key=lambda t: -t[0]); used = []; pic = np.zeros((H, W, 3), np.float32); have = np.zeros((H, W), bool)
        for sc, c, im, ang, pxm in cand[:o.top]:
            mp = photo_maps(c, X, ok, P)
            if mp is None:
                continue
            mu, mv, see = mp
            if o.masks:                                                          # what stands in front of the object is not the object
                mk = cv2.imread(str(d / o.masks / (c["name"] + ".png")), 0) if (d / o.masks / (c["name"] + ".png")).is_file() else None
                if mk is None:
                    continue
                see &= cv2.remap(cv2.erode(mk, np.ones((3, 3), np.uint8)), mu - .5, mv - .5, cv2.INTER_LINEAR, borderValue=0) >= 128
            dd = np.hypot(*(np.nanmedian(np.abs(np.diff(np.where(ok, m, np.nan), axis=1))) for m in (mu, mv)))
            src = cv2.GaussianBlur(im, (0, 0), 0.45 * dd) if dd > 1.4 else im
            col = cv2.remap(src, mu - .5, mv - .5, cv2.INTER_CUBIC, borderValue=(0, 0, 0)).astype(np.float32); new = see & ~have
            if have.any():                                                      # match the brightness of what is there already
                both = see & have
                if both.sum() > 500:
                    for k in range(3):
                        a, b = pic[..., k][both], col[..., k][both]; g_ = np.clip(a.std() / (b.std() + 1e-3), 0.6, 1.6); col[..., k] = (col[..., k] - b.mean()) * g_ + a.mean()
                elif new.sum() < 200:
                    continue
            if new.sum() < 50:
                continue
            w = cv2.GaussianBlur(new.astype(np.float32), (0, 0), 2.0); w = np.where(new, 1.0, np.where(see & have, w, 0))[..., None]     # soft seam
            pic = np.where(have[..., None], pic * (1 - w) + col * w, col * new[..., None]); have |= new
            used.append(f"{c['name']} ({ang:.0f} deg, {pxm:.0f} px/m, fills {100 * new.sum() / max(ok.sum(), 1):.0f}%)")
        img = np.dstack([pic.clip(0, 255), have * 255.0]).astype(np.uint8); cv2.imwrite(str(out / f"{view}.png"), img); np.save(out / f"{view}_depth.npy", D)
        info[view] = dict(name=NAME[view], ppm=o.ppm, size=[W, H], right=r.tolist(), up=u.tolist(), eye=e.tolist(), x0=float(x0), y1=float(y1), box=box, mesh=o.mesh, photos=used)
        print(f"{NAME[view]}: {W} x {H} px, {100 * have.sum() / max(ok.sum(), 1):.0f}% of the mesh coloured from {len(used)} photos: " + "; ".join(used))
    json.dump(info, open(out / "orthophoto.json", "w"), indent=1)


if __name__ == "__main__":
    main()
