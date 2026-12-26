"""True-scale straightened views of an object: photos warped onto a flat plane with the cameras corrected at the object
(tools_object_align.py), so distances can be read off (or traced) in metres. Only things in that plane are at their exact
place; things in front of or behind it shift with the viewing angle.

usage (PYTHONPATH=.): python analysis/object_ortho.py <object> <out.jpg> <px per m> <photo>@<plane>@<a0,a1,z0,z1> [...]
  plane y=-7.7 (side view, a = x) or x=20 (end view, a = y); bow to the right in side views, starboard to the right in end views
  --grid 0.5 draws a grid, --plain leaves out every mark"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools_object_masks as M  # noqa: E402


def warp(c, plane, r, ppm):
    """photo of camera c on the plane ("y", value) or ("x", value); r = a0, a1, z0, z1"""
    ax, val = plane
    W, H = int(round((r[1] - r[0]) * ppm)), int(round((r[3] - r[2]) * ppm))
    a = r[0] + (np.arange(W) + .5) / ppm if ax == "y" else r[1] - (np.arange(W) + .5) / ppm
    ga, gz = np.meshgrid(a, r[3] - (np.arange(H) + .5) / ppm)
    X = np.c_[ga.ravel(), np.full(ga.size, val), gz.ravel()] if ax == "y" else np.c_[np.full(ga.size, val), ga.ravel(), gz.ravel()]
    q = (X - c["C"]) @ c["R"].T
    mx = (c["fx"] * q[:, 0] / q[:, 2] + c["cx"] - .5).reshape(H, W).astype(np.float32)
    my = (c["fy"] * q[:, 1] / q[:, 2] + c["cy"] - .5).reshape(H, W).astype(np.float32)
    im = cv2.imdecode(np.fromfile(str(M.BA / "dense/images" / c["name"]), np.uint8), 1)
    d = np.hypot(np.diff(mx, axis=1).mean(), np.diff(my, axis=1).mean())                     # photo px per output px: blur first when shrinking
    if d > 1.4:
        im = cv2.GaussianBlur(im, (0, 0), 0.45 * d)
    return cv2.remap(im, mx, my, cv2.INTER_CUBIC, borderValue=(60, 60, 60))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("object"); ap.add_argument("out"); ap.add_argument("ppm", type=float); ap.add_argument("views", nargs="+")
    ap.add_argument("--grid", type=float, default=0); ap.add_argument("--plain", action="store_true"); ap.add_argument("--align", default="align.json")
    o = ap.parse_args()
    d, _ = M.load_object(o.object)
    cams = {c["name"]: c for c in M.cameras(Path("work-rs-data2/shipsdf/run31"), align=d / o.align)[0]}
    tiles = []
    for v in o.views:
        ph, pl, r = v.split("@"); r = [float(a) for a in r.split(",")]; plane = (pl[0], float(pl[2:]))
        t = warp(cams[ph], plane, r, o.ppm); H, W = t.shape[:2]
        if not o.plain:
            px = (lambda a: (a - r[0]) * o.ppm) if plane[0] == "y" else (lambda a: (r[1] - a) * o.ppm)
            pz = lambda z: (r[3] - z) * o.ppm
            if o.grid:
                g = t.copy()
                for a in np.arange(np.ceil(r[0] / o.grid) * o.grid, r[1] + 1e-6, o.grid):
                    cv2.line(g, (int(px(a)), 0), (int(px(a)), H), (0, 255, 255) if abs(a - round(a)) < 1e-6 else (0, 190, 0), 1)
                for z in np.arange(np.ceil(r[2] / o.grid) * o.grid, r[3] + 1e-6, o.grid):
                    cv2.line(g, (0, int(pz(z))), (W, int(pz(z))), (0, 255, 255) if abs(z - round(z)) < 1e-6 else (0, 190, 0), 1)
                t = cv2.addWeighted(g, 0.45, t, 0.55, 0)
            for a in np.arange(np.ceil(r[0]), r[1] + 1e-6, 1):
                for c_, w in (((0, 0, 0), 3), ((0, 255, 255), 1)):
                    cv2.putText(t, f"{a:g}", (int(px(a)) + 2, H - 4), 0, 0.4, c_, w, cv2.LINE_AA)
            for z in np.arange(np.ceil(r[2]), r[3] + 1e-6, 1):
                for c_, w in (((0, 0, 0), 3), ((0, 255, 255), 1)):
                    cv2.putText(t, f"z{z:g}", (2, int(pz(z)) - 2), 0, 0.4, c_, w, cv2.LINE_AA)
            for c_, w in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(t, f"{ph[:60]}  plane {pl}", (40, 13), 0, 0.42, c_, w, cv2.LINE_AA)
        tiles.append(t)
    w = max(t.shape[1] for t in tiles)
    cv2.imwrite(o.out, np.vstack([cv2.copyMakeBorder(t, 0, 0 if o.plain else 4, 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40)) for t in tiles]), [cv2.IMWRITE_JPEG_QUALITY, 93])


if __name__ == "__main__":
    main()
