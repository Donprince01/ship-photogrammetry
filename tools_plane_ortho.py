"""True-scale image of a ship plane (helideck, deck, a deckhouse face) from calibrated photos.

    python tools_plane_ortho.py <ba dir> --plane-points 2 23 44 ... --photos a.jpg b.jpg --out o.jpg
        [--res 0.02] [--pad 1.5] [--axes xy|xz|yz]

The plane is fitted (least squares) through the photo-solved control points; every ortho pixel is cast
onto that plane and looked up in each photo with its BA camera. Writes one tile per photo (same grid), so
markings can be measured in metres and compared between photos.
"""
import argparse, json
from pathlib import Path
import cv2
import numpy as np
import config
import tools_ba_cams as B


def fit_plane(P):
    c = P.mean(0); n = np.linalg.svd(P - c)[2][-1]
    return n / np.linalg.norm(n), c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ba", type=Path); ap.add_argument("--plane-points", nargs="+", required=True)
    ap.add_argument("--photos", nargs="+", required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--res", type=float, default=0.02); ap.add_argument("--pad", type=float, default=1.5)
    ap.add_argument("--axes", default="xy"); ap.add_argument("--box", type=float, nargs=4); ap.add_argument("--grid", type=float, default=1.0); ap.add_argument("--vertical", action="store_true", help="plane through the points and the Z axis")
    ap.add_argument("--normal-points", nargs="+", help="take the plane normal from these points (e.g. the level helideck); the plane goes through the mean of --plane-points")
    o = ap.parse_args()
    X, poses = B.load(o.ba)
    P = np.array([X[f"point {p}"] for p in o.plane_points]); n, c = fit_plane(P)
    if o.vertical:
        c = P.mean(0); d = np.linalg.svd(P[:, :2] - c[:2])[2][0]; n = np.array([-d[1], d[0], 0.])
    if o.normal_points:
        n = fit_plane(np.array([X[f"point {p}"] for p in o.normal_points]))[0]; c = P.mean(0)
    ia, ib = ["xyz".index(a) for a in o.axes]; ic = 3 - ia - ib
    lo, hi = P.min(0) - o.pad, P.max(0) + o.pad
    a0, a1, b0, b1 = o.box if o.box else (lo[ia], hi[ia], lo[ib], hi[ib])
    A, Bv = np.meshgrid(np.arange(a0, a1, o.res), np.arange(b1, b0, -o.res))
    W = np.zeros(A.shape + (3,)); W[..., ia] = A; W[..., ib] = Bv
    W[..., ic] = (n @ c - n[ia] * A - n[ib] * Bv) / n[ic]             # on the plane
    pts = W.reshape(-1, 3)
    tiles = []
    for name in o.photos:
        p = next(q for q in (config.ROOT / "work-rs-data2/by_angle").rglob("*") if q.name.casefold() == name.casefold() and "DO NOT USE" not in str(q))
        im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        R, t, cam = poses[name.casefold()]; w, h, f, cx, cy, k = cam
        q = pts @ R.T + t; z = q[:, 2]; a, b = q[:, 0] / z, q[:, 1] / z; r = 1 + k * (a * a + b * b)
        mx = (f * a * r + cx - .5).astype(np.float32).reshape(A.shape); my = (f * b * r + cy - .5).astype(np.float32).reshape(A.shape)
        mx[(z <= 0).reshape(A.shape)] = -1
        tile = cv2.remap(im, mx, my, cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        for gv in np.arange(np.ceil(a0 / o.grid) * o.grid, a1, o.grid):
            x = int((gv - a0) / o.res); cv2.line(tile, (x, 0), (x, tile.shape[0]), (0, 200, 255) if abs(gv * 2 - round(gv * 2)) < 1e-6 else (0, 90, 120), 1)
            if abs(gv * 2 - round(gv * 2)) < 1e-6: cv2.putText(tile, f"{gv:g}", (x + 2, 14), 0, .45, (0, 255, 255), 1)
        for gv in np.arange(np.ceil(b0 / o.grid) * o.grid, b1, o.grid):
            y = int((b1 - gv) / o.res); cv2.line(tile, (0, y), (tile.shape[1], y), (0, 200, 255) if abs(gv * 2 - round(gv * 2)) < 1e-6 else (0, 90, 120), 1)
            if abs(gv * 2 - round(gv * 2)) < 1e-6: cv2.putText(tile, f"{gv:g}", (2, y - 2), 0, .45, (0, 255, 255), 1)
        for l in o.plane_points:
            v = X[f"point {l}"]; x, y = int((v[ia] - a0) / o.res), int((b1 - v[ib]) / o.res)
            cv2.circle(tile, (x, y), 6, (0, 0, 255), 2); cv2.putText(tile, l, (x + 6, y - 6), 0, .6, (0, 0, 255), 2)
        cv2.putText(tile, name[:40], (5, tile.shape[0] - 8), 0, .6, (255, 255, 0), 2)
        tiles.append(tile)
    while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(o.out), np.vstack([np.hstack(tiles[i:i+2]) for i in range(0, len(tiles), 2)]))
    json.dump({"normal": n.tolist(), "centre": c.tolist(), "axes": o.axes, "origin": [a0, b1], "res": o.res}, open(o.out.with_suffix(".json"), "w"))
    print("plane normal", n.round(4), "residuals mm", np.round((P - c) @ n * 1000))


if __name__ == "__main__":
    main()
