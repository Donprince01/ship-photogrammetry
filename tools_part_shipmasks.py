"""Masks for a piece of the ship that is no thing of its own (the stern): from the ship's silhouettes and a run's surface, not SAM (25 Dec 2026).

A pixel belongs to the piece (255) when the silhouette says "ship" and the first surface of the run's mesh along its line lies in the piece's shapes
(object.json "own"); it does not (0) when the silhouette says "no ship" or the first surface is some other part of the ship. Unknown (110): close to the
cut through the hull, close to the silhouette's edge, close to edges that only the run's own surface knows, and where the silhouette sees ship but the run has none.
usage (PYTHONPATH=.): python tools_part_shipmasks.py <object> [--mesh work-rs-data2/shipsdf/run36/sdf_open_fine.npz] [--part i/n] [--threads 4]
                      python tools_part_shipmasks.py <object> --sheet out.jpg      the masks on the photos"""
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np
import torch

import tools_object_masks as M
import tools_part_masks as PM
import tools_ship_points as SP
from tools_shipsdf_parts import room

BA = Path("work-rs-data2/control-mesh-ba13"); GROWTH = Path("work-rs-data2/shipsdf/run32_inputs/mask_growth_ba13.tsv")


def growth():
    g = {}
    for l in open(GROWTH, encoding="utf-8"):
        q = l.split("\t")
        if len(q) > 1 and not l.startswith("#"):
            try: g[q[0]] = -float(q[1])
            except ValueError: pass
    return g


def depth(P, pr, C, x0, y0, W, H, sc):
    uv, z = pr(P); d = np.linalg.norm(P - C, axis=1).astype(np.float32); ok = (z > .05) & (uv[:, 0] >= x0) & (uv[:, 1] >= y0); a = ((uv[ok] - [x0, y0]) * sc).astype(np.int64); k = (a[:, 0] < W) & (a[:, 1] < H); a, d = a[k], d[ok][k]
    D = torch.full((H * W,), 1e9).scatter_reduce_(0, torch.from_numpy(a[:, 1] * W + a[:, 0]), torch.from_numpy(d), "amin").view(1, 1, H, W); return -torch.nn.functional.max_pool2d(-D, 3, 1, 1)[0, 0].numpy()


def main(o):
    d = M.OBJ / o.object; ob = json.load(open(d / "object.json", encoding="utf-8")); A = json.load(open(d / f"{o.align}.json"))["cams"]; cams = {c["name"]: c for c in SP.cameras()}; md = d / o.masks; md.mkdir(exist_ok=True); g = growth(); torch.set_num_threads(o.threads); b = M.box_corners(np.array(ob["box"])); ctr = b.mean(0); t0 = time.time()
    names = sorted(n for n in A if not M.excluded(n, ob)); i, n_ = (int(v) for v in o.part.split("/")); names = names[i::n_]
    if o.sheet: return sheet(o, d, A, cams, b, ctr)
    z = np.load(o.mesh); V, F = z["V"].astype(np.float32), z["F"]; near = ((V > np.array(ob["box"][0::2]) - 60) & (V < np.array(ob["box"][1::2]) + 60)).all(1); P = np.concatenate([V, V[F].mean(1)]).astype(np.float64); r = room(torch.from_numpy(P), ob["own"]).numpy(); zone, rest = P[r < -.1], P[r > .1]; mid = P[np.abs(r) <= .1]; del P, r
    print(f"{len(names)} photos; surface points: {len(zone)} in the piece, {len(mid)} at its cut, {len(rest)} elsewhere ({time.time() - t0:.0f} s)", flush=True); done = 0
    for n in names:
        c = cams[n]; pr, C, f = PM.camera(c, A[n]); uv, zz = pr(b); pxm = f / np.linalg.norm(C - ctr); w, h = c["w"], c["h"]
        if (zz <= .1).any() or pxm < o.min_pxm: continue
        x0, y0 = np.maximum(uv.min(0) - 6, 0).astype(int); x1, y1 = np.minimum(uv.max(0) + 6, [w, h]).astype(int)
        if x1 - x0 < 24 or y1 - y0 < 16: continue
        sm = cv2.imread(str(BA / "fusion-masks-orig" / (n + ".png")), 0)
        if sm is None: continue
        s8 = (sm >= 128).astype(np.uint8); e = g.get(n, 3.5); ins = cv2.distanceTransform(s8, cv2.DIST_L2, 5)[y0:y1, x0:x1]; outs = cv2.distanceTransform(1 - s8, cv2.DIST_L2, 5)[y0:y1, x0:x1]; dist = np.where(ins > 0, ins - max(e, 0), -outs - max(e, 0))          # px inside the true edge
        sc = min(1.0, 28 / pxm); Ws, Hs = int(np.ceil((x1 - x0) * sc)), int(np.ceil((y1 - y0) * sc)); D = np.stack([depth(q, pr, C, x0, y0, Ws, Hs, sc) for q in (zone, mid, rest)]); k = D.argmin(0).astype(np.uint8); k[D.min(0) > 1e8] = 3
        rr = max(1, int(round(o.slack * pxm * sc))); se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1)); mixed = (cv2.dilate((k == 0).astype(np.uint8), se) > 0) & (cv2.dilate((k == 2).astype(np.uint8), se) > 0)      # where a small error of the run's surface would change the answer
        up = lambda a: cv2.resize(a.astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST); k, mixed = up(k), up(mixed) > 0; L = np.full(k.shape, 110, np.uint8); L[k == 0] = 255; L[k == 2] = 0; L[mixed] = 110; L[dist < -o.edge] = 0; L[np.abs(dist) <= o.edge] = 110
        if (L == 255).sum() < 300: continue
        full = np.zeros((h, w), np.uint8); full[y0:y1, x0:x1] = L; cv2.imwrite(str(md / (n + ".png")), full); done += 1
    print(f"{done} masks written ({time.time() - t0:.0f} s)", flush=True)


def sheet(o, d, A, cams, b, ctr):
    T, L = [], []
    for p in (d / o.masks).glob("*.png"):
        n = p.name[:-4]; c = cams[n]; pr, C, f = PM.camera(c, A[n]); L.append((f / np.linalg.norm(C - ctr), n, pr))
    L.sort(key=lambda q: -q[0]); cnt = {}
    for pxm, n, pr in L:
        s = M.scene_of(n); cnt[s] = cnt.get(s, 0) + 1
        if cnt[s] > o.per: continue
        uv, _ = pr(b); c = cams[n]; x0, y0 = np.maximum(uv.min(0) - 6, 0).astype(int); x1, y1 = np.minimum(uv.max(0) + 6, [c["w"], c["h"]]).astype(int); im = cv2.imread(str(BA / "dense/images" / n))[y0:y1, x0:x1].astype(np.float32); m = cv2.imread(str(d / o.masks / (n + ".png")), 0)[y0:y1, x0:x1]
        im[m == 0] *= .35; im[m == 110] = im[m == 110] * .5 + np.array([0, 90, 130]); im = cv2.resize(im.clip(0, 255).astype(np.uint8), (o.w, max(1, int(o.w * im.shape[0] / im.shape[1]))), interpolation=cv2.INTER_AREA); PM.label(im, f"{n[:34]} {pxm:.0f}px/m"); T.append(im)
        if len(T) >= o.most: break
    PM.mosaic(T, o.w, o.cols, o.sheet); print(f"{len(L)} masks, {len(cnt)} scenes; wrote {o.sheet}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("object"); p.add_argument("--mesh", default="work-rs-data2/shipsdf/run36/sdf_open_fine.npz"); p.add_argument("--align", default="align_p"); p.add_argument("--masks", default="masks_auto"); p.add_argument("--part", default="0/1"); p.add_argument("--threads", type=int, default=4); p.add_argument("--min-pxm", type=float, default=9); p.add_argument("--slack", type=float, default=.12, help="m the run's surface may be wrong at its edges"); p.add_argument("--edge", type=float, default=2.0, help="px either side of the silhouette's edge"); p.add_argument("--sheet"); p.add_argument("--per", type=int, default=2); p.add_argument("--most", type=int, default=30); p.add_argument("--cols", type=int, default=5); p.add_argument("--w", type=int, default=400); main(p.parse_args())
