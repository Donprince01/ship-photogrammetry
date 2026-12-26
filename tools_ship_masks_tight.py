"""Ship masks that end where the ship ends in the photo  (26 Dec 2026)

The masks of control-mesh-ba12/ba13 were grown by about 4 pixels; the training shrank them by one number per photo, but the growth differs along the outline (4-7 pixels).
Here every place on the outline looks for the strongest change of colour across it, a smooth path along the outline picks the right one, and the mask is cut back to it.

usage: python tools_ship_masks_tight.py <out folder> [--part 0/4] [--names a,b] [--sheet x.jpg]      reads control-mesh-ba13/fusion-masks-orig, writes <out>/<photo>.png and <out>/growth_<part>.tsv"""
import argparse, sys, time
from pathlib import Path

import cv2, numpy as np

import tools_ship_points as SP

LO, HI, ST = -10.0, 3.0, .5                  # looked at from 10 pixels inside to 3 outside the old edge


def path_along(cost, step=.22, far=3):
    """cheapest closed-enough path through cost (n places, k offsets): neighbours may differ by up to `far` offsets, each costs `step`"""
    n, k = cost.shape; best = cost[0].copy(); back = np.zeros((n, k), np.int8); sh = range(-far, far + 1)
    for i in range(1, n):
        c = np.full((len(sh), k), np.inf, np.float32)
        for a, d in enumerate(sh):
            if d < 0: c[a, -d:] = best[:d] + step * -d
            elif d == 0: c[a] = best
            else: c[a, :-d] = best[d:] + step * d
        j = c.argmin(0); back[i] = j - far; best = c[j, np.arange(k)] + cost[i]
    out = np.zeros(n, np.int64); out[-1] = best.argmin()
    for i in range(n - 1, 0, -1): out[i - 1] = out[i] + back[i][out[i]]
    return out


def tight(im, m, every=2, usual=4.0):
    """im BGR, m 0/1 -> new mask, offsets per outline place (pixels to cut), share of places with a clear edge"""
    h, w = m.shape; P = 12; mp = cv2.copyMakeBorder(m, P, P, P, P, cv2.BORDER_REPLICATE); g = cv2.GaussianBlur(mp.astype(np.float32), (0, 0), 3.0); f = cv2.GaussianBlur(im, (0, 0), .9).astype(np.float32); s = np.arange(LO, HI + .01, ST); cs, _ = cv2.findContours(mp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE); at = np.zeros(mp.shape, np.float32); known = np.zeros(mp.shape, np.uint8); every_off, clear = [], []
    for c in cs:
        c = c[:, 0, :]
        if len(c) < 60: continue
        c = c[::every]; x, y = c[:, 0], c[:, 1]; xi, yi = np.clip(x, 1, mp.shape[1] - 2), np.clip(y, 1, mp.shape[0] - 2); gx, gy = g[yi, xi + 1] - g[yi, xi - 1], g[yi + 1, xi] - g[yi - 1, xi]; l = np.hypot(gx, gy) + 1e-6; nx, ny = -gx / l, -gy / l
        X, Y = (x - P + .0)[:, None] + nx[:, None] * (s + .5), (y - P + .0)[:, None] + ny[:, None] * (s + .5); q = cv2.remap(f, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); d = np.zeros((len(c), len(s)), np.float32); d[:, 1:-1] = np.linalg.norm(q[:, 2:] - q[:, :-2], axis=2)
        out = (X.min(1) < 2) | (Y.min(1) < 2) | (X.max(1) > w - 3) | (Y.max(1) > h - 3) | (l < .05); d[out] = 0; top = np.maximum(d.max(1, keepdims=True), 14.0); r = d / top; cost = (1 - r) ** 1.0 + .012 * abs(s + usual)[None]; cost[d.max(1) < 9] = .012 * abs(s + usual)[None]          # no visible edge: near the usual number of pixels, held by its neighbours
        k = path_along(cost.astype(np.float32)); o = -s[k]; ok = ~out & (d.max(1) >= 9); every_off.append(o[ok]); clear.append(ok); known[y, x] = 1; at[y, x] = o; at[y[out], x[out]] = 0
        i2 = np.clip(np.arange(len(c)) + 1, 0, len(c) - 1); known[(y + y[i2]) // 2, (x + x[i2]) // 2] = 1; at[(y + y[i2]) // 2, (x + x[i2]) // 2] = np.where(out, 0, o)
    if not every_off: return m, np.zeros(0), 0.0
    dist = cv2.distanceTransform(mp, cv2.DIST_L2, 5); _, lab = cv2.distanceTransformWithLabels((known == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); v = np.zeros(int(lab.max()) + 1, np.float32); v[lab[known > 0]] = at[known > 0]; near = v[lab]; new = ((mp > 0) & (dist > np.maximum(near, 0) + 1e-3)).astype(np.uint8)
    b = np.zeros_like(new); b[P:-P, P:-P] = 1; e = (mp > 0) & (dist <= 0); new[e] = 0; return new[P:-P, P:-P], np.concatenate(every_off), float(np.concatenate(clear).mean())


def main():
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--part", default="0/1"); p.add_argument("--names", default=""); p.add_argument("--sheet"); p.add_argument("--passes", type=int, default=2); p.add_argument("--src", default=str(SP.BA / "fusion-masks-orig")); o = p.parse_args(); t0 = time.time(); cv2.setNumThreads(1); out = Path(o.out); out.mkdir(parents=True, exist_ok=True); a, n = map(int, o.part.split("/")); N = sorted(q.name[:-4] for q in Path(o.src).glob("*.png")); N = [q for q in N if any(q.startswith(k) for k in o.names.split(","))] if o.names else N[a::n]; rows, tiles = [], []
    for q in N:
        im = cv2.imdecode(np.fromfile(str(SP.BA / "dense/images" / q), np.uint8), 1) if (SP.BA / "dense/images" / q).exists() else None; m = cv2.imread(str(Path(o.src) / (q + ".png")), 0)
        if im is None or m is None or im.shape[:2] != m.shape: continue
        m = (m > 127).astype(np.uint8); t, off, c = tight(im, m)
        for _ in range(o.passes - 1): t = tight(im, t, usual=0.0)[0]          # corners where the old mask ran more than 10 pixels wide
        cv2.imwrite(str(out / (q + ".png")), t * 255); rows.append(f"{q}\t{-np.median(off) if len(off) else 0:.2f}\t{len(off)}\t{c:.2f}\t{np.quantile(off, .1) if len(off) else 0:.1f}\t{np.quantile(off, .9) if len(off) else 0:.1f}")
        if o.sheet:
            v = im.copy()
            for k, col in ((m, (60, 60, 255)), (t, (60, 255, 60))): cs, _ = cv2.findContours(k, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(v, cs, -1, col, 1)
            cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(Path(o.sheet).with_name(Path(o.sheet).stem + f"_{len(tiles)}.jpg"))); tiles.append(q)
    (out / f"growth_{a}.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8"); g = np.array([-float(r.split("\t")[1]) for r in rows]); print(f"{len(rows)} masks; cut back by {np.median(g):.1f} pixels (median), {np.quantile(g, .1):.1f} to {np.quantile(g, .9):.1f} in 80 % of the photos ({time.time() - t0:.0f} s)")


if __name__ == "__main__": main()
