"""Do the ship masks end where the ship ends in the photo?  (26 Dec 2026)  Along the edge of each mask: where is the strongest change of brightness or colour across the
edge?  + = the mask is too wide (the ship ends inside it), - = too narrow, in pixels of the photo.
usage: python analysis/mask_edge_check.py [--n 120] [--box=x0,x1,y0,y1,z0,z1] [--part 0/3]"""
import argparse, sys, time

import cv2, numpy as np

sys.path[:0] = [".", "analysis"]
import tools_ship_points as SP

p = argparse.ArgumentParser(); p.add_argument("--n", type=int, default=120); p.add_argument("--box", default="", help="only where this part of the ship is"); p.add_argument("--part", default="0/1"); p.add_argument("--per", type=int, default=500); p.add_argument("--span", type=float, default=9); p.add_argument("--least", type=float, default=12, help="contrast (0-255)"); o = p.parse_args(); t0 = time.time(); cv2.setNumThreads(2)
M = SP.BA / "fusion-masks-orig"; cams = SP.cameras(); a, n = map(int, o.part.split("/")); pick = np.linspace(0, len(cams) - 1, min(o.n, len(cams))).round().astype(int)[a::n]; rng = np.random.default_rng(0); s = np.arange(-o.span, o.span + .01, .5); rows = []
b = np.array([float(v) for v in o.box.split(",")]) if o.box else None
for i in pick:
    c = cams[i]; m = cv2.imread(str(M / (c["name"] + ".png")), 0); im = cv2.imread(str(SP.BA / "dense/images" / c["name"]))
    if m is None or im is None: continue
    if m.shape != im.shape[:2]: m = cv2.resize(m, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    h, w = m.shape; B = (m > 127).astype(np.uint8); e = (B > 0) & (cv2.erode(B, np.ones((3, 3), np.uint8)) == 0); g = cv2.GaussianBlur(B.astype(np.float32), (0, 0), 3); e[:14] = e[-14:] = False; e[:, :14] = e[:, -14:] = False
    if b is not None:
        R, t = np.asarray(c["R"], float), np.asarray(c["t"], float).reshape(3); G = np.stack(np.meshgrid(*[np.linspace(u, v, 7) for u, v in zip(b[0::2], b[1::2])], indexing="ij"), -1).reshape(-1, 3) @ R.T + t
        if (G[:, 2] < 1).any(): continue
        u = G[:, 0] / G[:, 2] * c["fx"] + c["cx"]; v = G[:, 1] / G[:, 2] * c["fy"] + c["cy"]; k = np.zeros_like(e); k[int(max(v.min(), 0)):int(max(v.max(), 0)), int(max(u.min(), 0)):int(max(u.max(), 0))] = True; e &= k
    ys, xs = np.nonzero(e)
    if len(xs) < 40: continue
    j = rng.choice(len(xs), min(o.per, len(xs)), False); xs, ys = xs[j], ys[j]; gx = g[ys, xs + 1] - g[ys, xs - 1]; gy = g[ys + 1, xs] - g[ys - 1, xs]; l = np.hypot(gx, gy); ok = l > .06; xs, ys, gx, gy, l = xs[ok], ys[ok], gx[ok], gy[ok], l[ok]
    if len(xs) < 30: continue
    nx, ny = -gx / l, -gy / l                                                     # outward
    r = 1 / np.maximum(abs(nx), abs(ny)); X = (xs + nx * r * .5)[:, None] + nx[:, None] * s; Y = (ys + ny * r * .5)[:, None] + ny[:, None] * s        # 0 = the border between the last ship pixel and the next one
    f = cv2.GaussianBlur(im, (0, 0), .8).astype(np.float32); q = cv2.remap(f, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR); d = np.linalg.norm(q[:, 2:] - q[:, :-2], axis=2); top = d.argmax(1); v = d[np.arange(len(d)), top]; side = np.linalg.norm(q[:, :6].mean(1) - q[:, -6:].mean(1), axis=1)
    good = (v > o.least) & (side > o.least) & (top > 1) & (top < d.shape[1] - 2)
    if good.sum() < 25: continue
    off = -s[1:-1][top[good]]; rows.append((c["name"], float(np.median(off)), float(np.mean(abs(off - np.median(off)) < 1.5)), int(good.sum()), w))
v = np.array([r[1] for r in rows]); print(f"{len(rows)} photos: mask too wide by (median per photo) {np.median(v):+.2f} pixels; 10% {np.quantile(v, .1):+.2f}, 25% {np.quantile(v, .25):+.2f}, 75% {np.quantile(v, .75):+.2f}, 90% {np.quantile(v, .9):+.2f} ({time.time() - t0:.0f} s)")
src = {}
for r in rows: src.setdefault(r[0].rsplit("_s0", 1)[0][:16], []).append(r[1])
print("  per source: " + ", ".join(f"{k} {np.median(x):+.1f} ({len(x)})" for k, x in sorted(src.items(), key=lambda q: -len(q[1]))[:22]))
np.savez(f"work-rs-data2/shipsdf/eval/mask_edge_{'box' if o.box else 'all'}_{a}.npz", name=np.array([r[0] for r in rows]), off=v, share=np.array([r[2] for r in rows]))
