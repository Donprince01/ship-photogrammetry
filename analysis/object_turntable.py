"""A place on an object seen from all round: every photo is straightened onto the upright plane through that place that faces
the camera, so a round post or a plate edge can be measured in each view from the same upright line.

usage (PYTHONPATH=.): python analysis/object_turntable.py <object> <out.jpg> <x,y> <z0,z1> <half width> <px per m> <photo,photo,...|N>
        [--align align4.json]      N: the N sharpest views, spread over the directions"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools_object_masks as M  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("object"); ap.add_argument("out"); ap.add_argument("xy"); ap.add_argument("z"); ap.add_argument("half", type=float); ap.add_argument("ppm", type=float); ap.add_argument("photos")
ap.add_argument("--align", default="align4.json"); ap.add_argument("--cols", type=int, default=4); ap.add_argument("--grid", type=float, default=0.5); o = ap.parse_args()
d, ob = M.load_object(o.object); cams = {c["name"]: c for c in M.cameras(Path("work-rs-data2/shipsdf/run31"), align=d / o.align)[0]}; x, y = (float(v) for v in o.xy.split(",")); z0, z1 = (float(v) for v in o.z.split(",")); P = np.array([x, y, (z0 + z1) / 2])
def look(c):
    q = P - c["C"]; r = np.linalg.norm(q); p = q @ c["R"].T; return np.degrees(np.arctan2(q[0], q[1])), c["fx"] / r, p[2] > 0 and 0 < c["fx"] * p[0] / p[2] + c["cx"] < c["w"] and 0 < c["fy"] * p[1] / p[2] + c["cy"] < c["h"]
if o.photos.isdigit():
    n = int(o.photos); L = [(look(c), k) for k, c in cams.items()]; S = {}
    for (a, s, ok), k in L:
        if ok and (int((a + 180) * n / 360) not in S or S[int((a + 180) * n / 360)][0] < s): S[int((a + 180) * n / 360)] = (s, k)
    names = [S[k][1] for k in sorted(S)]
else:
    names = [next(k for k in cams if k.startswith(n)) for n in o.photos.split(",")]
T = []; W, H = int(2 * o.half * o.ppm), int((z1 - z0) * o.ppm)
for n in names:
    c = cams[n]; az, s, _ = look(c); a = np.radians(az); right = np.array([np.cos(a), -np.sin(a), 0]) * (1 if (np.array([np.cos(a), -np.sin(a), 0]) @ c["R"][0]) > 0 else -1); u, v = np.meshgrid(-o.half + (np.arange(W) + .5) / o.ppm, z1 - (np.arange(H) + .5) / o.ppm)
    X = np.array([x, y, 0]) + u.reshape(-1, 1) * right + v.reshape(-1, 1) * np.array([0, 0, 1.0]); q = (X - c["C"]) @ c["R"].T; im = cv2.imdecode(np.fromfile(str(M.BA / "dense/images" / n), np.uint8), 1)
    t = cv2.remap(im, (c["fx"] * q[:, 0] / q[:, 2] + c["cx"] - .5).reshape(H, W).astype(np.float32), (c["fy"] * q[:, 1] / q[:, 2] + c["cy"] - .5).reshape(H, W).astype(np.float32), cv2.INTER_CUBIC, borderValue=(90, 60, 90))
    for g in np.arange(np.ceil(-o.half / o.grid) * o.grid, o.half, o.grid): i = int((g + o.half) * o.ppm); cv2.line(t, (i, 0), (i, H), (0, 0, 255) if abs(g) < 1e-6 else (0, 220, 220), 1)
    for g in np.arange(np.ceil(z0 / o.grid) * o.grid, z1, o.grid): j = int((z1 - g) * o.ppm); cv2.line(t, (0, j), (W, j), (0, 220, 0), 1); cv2.putText(t, f"{g:.1f}", (2, j - 2), 0, .4, (0, 120, 0), 1, cv2.LINE_AA)
    bar = np.full((18, W, 3), 255, np.uint8); cv2.putText(bar, f"{n[:30]} az {az:.0f} {s:.0f}px/m r=({right[0]:+.2f},{right[1]:+.2f})", (2, 13), 0, .38, (0, 0, 0), 1, cv2.LINE_AA); T.append(np.vstack([bar, t]))
while len(T) % o.cols: T.append(np.zeros_like(T[0]))
S = np.vstack([np.hstack([np.pad(t, ((0, 4), (0, 4), (0, 0))) for t in T[i:i + o.cols]]) for i in range(0, len(T), o.cols)]); cv2.imwrite(o.out, S, [1, 92]); print(o.out, S.shape, len(names))
