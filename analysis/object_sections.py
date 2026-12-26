"""Sections through meshes around an object (tools_shipsdf_object.py): the run's mesh grey, the object mesh red, the
object's own (cut) shapes blue, its box cyan. One image with rows of x-z (constant y), y-z (constant x) and x-y (constant z)
sections.

usage (PYTHONPATH=.): python analysis/object_sections.py <name> --mesh <run mesh obj or cached npz> [--obj <object mesh obj>]
        [--y 8.4,7.6,7.0] [--x 19.5,20.2,21.5,23] [--z 8.5,9.6,10.5,11.6] [--ppm 90] [--out file.jpg]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools_object_masks as M  # noqa: E402
from tools_sil_eval import read_obj  # noqa: E402


def load(path):
    p = Path(path)
    if p.suffix == ".npz":
        z = np.load(p)
        return z["V"].astype(np.float64), z["F"].astype(np.int64)
    V, F = read_obj(str(p))
    return np.asarray(V, np.float64), np.asarray(F, np.int64)


def section(V, F, axis, val, lo, hi):
    """segments (N x 2 x 3) where the plane coordinate[axis] = val cuts the triangles inside the box lo..hi (+0.5 m)"""
    P = V[F]
    c = P.mean(1)
    near = np.all((c > lo - 0.5) & (c < hi + 0.5), 1)
    P = P[near]
    d = P[:, :, axis] - val
    s = np.sign(d)
    cut = (s.max(1) > 0) & (s.min(1) < 0)
    P, d = P[cut], d[cut]
    segs = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        m = (d[:, a] * d[:, b]) < 0
        t = d[:, a] / np.where(m, d[:, a] - d[:, b], 1)
        pt = P[:, a] + (P[:, b] - P[:, a]) * t[:, None]
        segs.append((m, pt))
    out = []
    for i in range(len(P)):
        pts = [pt[i] for m, pt in segs if m[i]]
        if len(pts) >= 2:
            out.append(pts[:2])
    return np.array(out).reshape(-1, 2, 3)


def shape_outline(s, axis, val):
    """2D outline (list of 3D points) of an own shape on the plane, or None"""
    if "box" in s:
        x0, x1, y0, y1, z0, z1 = s["box"]
        lo, hi = np.array([x0, y0, z0]), np.array([x1, y1, z1])
        if not (lo[axis] <= val <= hi[axis]):
            return None
        a, b = [k for k in range(3) if k != axis]
        pts = []
        for ua, ub in ((lo[a], lo[b]), (hi[a], lo[b]), (hi[a], hi[b]), (lo[a], hi[b])):
            p = np.zeros(3); p[axis] = val; p[a] = ua; p[b] = ub; pts.append(p)
        return pts
    cx, cy, r, z0, z1 = s["cyl"]
    ymax, ymin = s.get("ymax", 1e9), s.get("ymin", -1e9)
    if axis == 2:
        if not (z0 <= val <= z1):
            return None
        t = np.linspace(0, 2 * np.pi, 72)
        return [np.array([cx + r * np.cos(a), min(ymax, max(ymin, cy + r * np.sin(a))), val]) for a in t]
    off = val - (cx if axis == 0 else cy)
    if abs(off) > r:
        return None
    h = np.sqrt(r * r - off * off)
    if axis == 0:
        y0_, y1_ = max(ymin, cy - h), min(ymax, cy + h)
        return [np.array([val, y0_, z0]), np.array([val, y1_, z0]), np.array([val, y1_, z1]), np.array([val, y0_, z1])]
    if not (ymin <= val <= ymax):
        return None
    return [np.array([cx - h, val, z0]), np.array([cx + h, val, z0]), np.array([cx + h, val, z1]), np.array([cx - h, val, z1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--obj", action="append", default=[], help="object mesh (repeatable; red, then orange)")
    ap.add_argument("--x", default="19.5,20.2,21.5,23.0"); ap.add_argument("--y", default="8.4,7.6,7.0")
    ap.add_argument("--z", default="8.5,9.6,10.5,11.6")
    ap.add_argument("--ppm", type=float, default=90); ap.add_argument("--pad", type=float, default=0.8)
    ap.add_argument("--out")
    o = ap.parse_args()
    d, ob = M.load_object(o.name)
    blo, bhi = np.array(ob["box"][0::2], float), np.array(ob["box"][1::2], float)
    lo, hi = blo - o.pad, bhi + o.pad
    V, F = load(o.mesh)
    objs = [load(p) for p in o.obj]
    cols = [(60, 60, 235), (0, 140, 255), (200, 0, 200)]
    tiles = []
    for axis, vals, lab in ((1, o.y, "y"), (0, o.x, "x"), (2, o.z, "z")):
        row = []
        for v in [float(t) for t in vals.split(",") if t]:
            a, b = [k for k in range(3) if k != axis]
            if axis == 2:
                a, b = 0, 1
            W = int((hi[a] - lo[a]) * o.ppm); H = int((hi[b] - lo[b]) * o.ppm)
            img = np.full((H + 22, W, 3), 255, np.uint8)

            def px(p):
                # constant y: bow to the left, as seen from port; constant z: port up
                u = (hi[a] - p[a]) * o.ppm if axis == 1 else (p[a] - lo[a]) * o.ppm
                w = (hi[b] - p[b]) * o.ppm + 22
                return int(round(u)), int(round(w))
            # 1 m grid
            for g in np.arange(np.ceil(lo[a]), hi[a] + 1e-6):
                cv2.line(img, px(np.where(np.arange(3) == a, g, lo)), px(np.where(np.arange(3) == a, g, hi)), (232, 232, 232), 1)
            for g in np.arange(np.ceil(lo[b]), hi[b] + 1e-6):
                cv2.line(img, px(np.where(np.arange(3) == b, g, lo)), px(np.where(np.arange(3) == b, g, hi)), (232, 232, 232), 1)
            # box and own shapes
            bo = shape_outline({"box": ob["box"]}, axis, v)
            if bo:
                cv2.polylines(img, [np.array([px(p) for p in bo], np.int32)], True, (220, 200, 0), 1)
            for s in ob["own"]:
                so = shape_outline(s, axis, v)
                if so:
                    cv2.polylines(img, [np.array([px(p) for p in so], np.int32)], True, (230, 120, 0), 1)
            for (VV, FF), col, w in [((V, F), (110, 110, 110), 2)] + [(m_, cols[i % 3], 2) for i, m_ in enumerate(objs)]:
                for sg in section(VV, FF, axis, v, lo, hi):
                    cv2.line(img, px(sg[0]), px(sg[1]), col, w)
            names = {0: "x", 1: "y", 2: "z"}
            how = {1: "seen from port, bow left", 0: "seen from aft, port right", 2: "seen from above, port up, bow right"}[axis]
            cv2.putText(img, f"{lab} = {v:.2f}  ({how}; 1 m grid)", (4, 15), 0, 0.45, (0, 0, 0), 1)
            row.append(img)
        if row:
            Hm = max(t.shape[0] for t in row)
            row = [np.vstack([t, np.full((Hm - t.shape[0], t.shape[1], 3), 255, np.uint8)]) for t in row]
            tiles.append(np.hstack([np.hstack([t, np.full((Hm, 6, 3), 160, np.uint8)]) for t in row]))
    Wm = max(t.shape[1] for t in tiles)
    sheet = np.vstack([np.hstack([t, np.full((t.shape[0], Wm - t.shape[1], 3), 255, np.uint8)]) for t in tiles])
    out = o.out or str(d / "sections.jpg")
    cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", out, sheet.shape)


if __name__ == "__main__":
    main()
