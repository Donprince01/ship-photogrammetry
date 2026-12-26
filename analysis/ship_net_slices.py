"""Quick look at a run's checkpoint on the processor: slices of its signed distance (solid = grey, air = white), run by run.
usage (PYTHONPATH=.): python analysis/ship_net_slices.py <out.png> <run dir>[,run dir...] <slice> [slice...]    slice = y=5.45:x0,x1,z0,z1 | z=8.5:x0,x1,y0,y1 | x=30:y0,y1,z0,z1  [--step 0.04]"""
import sys, cv2, numpy as np; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from ship_edges import Outer
a = sys.argv[1:]; st = float(a[a.index("--step") + 1]) if "--step" in a else .04; a = a[:a.index("--step")] if "--step" in a else a; rows = []
nets = [(r, Outer(r)) for r in a[1].split(",")]
for sl in a[2:]:
    ax, rg = sl.split(":"); k, v = ax.split("="); v = float(v); u0, u1, w0, w1 = map(float, rg.split(",")); U, W = np.meshgrid(np.arange(u0, u1, st), np.arange(w1, w0, -st)); P = np.zeros(U.shape + (3,)); o = {"y": (0, 2, 1), "z": (0, 1, 2), "x": (1, 2, 0)}[k]; P[..., o[0]], P[..., o[1]], P[..., o[2]] = U, W, v; tl = []
    for nm, n in nets:
        d = n.sdf(P.reshape(-1, 3)).reshape(U.shape); im = np.where(d[..., None] < 0, np.array([120, 110, 100]), np.array([255, 255, 255])).astype(np.uint8); im = cv2.resize(im, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST); s = 3 / st
        for x in np.arange(np.ceil(u0), u1, 1): cv2.line(im, (int((x - u0) * s), 0), (int((x - u0) * s), im.shape[0]), (230, 200, 120), 1); cv2.putText(im, f"{x:g}", (int((x - u0) * s) + 2, 12), 0, .4, (0, 0, 255), 1)
        for z in np.arange(np.ceil(w0), w1, 1): cv2.line(im, (0, int((w1 - z) * s)), (im.shape[1], int((w1 - z) * s)), (230, 200, 120), 1); cv2.putText(im, f"{z:g}", (2, int((w1 - z) * s) - 2), 0, .4, (0, 0, 255), 1)
        cv2.putText(im, f"{Path(nm).name}  {ax}", (30, im.shape[0] - 8), 0, .55, (200, 0, 0), 2); tl.append(im)
    rows.append(np.vstack([np.vstack([t, np.zeros((4, t.shape[1], 3), np.uint8)]) for t in tl]))
Wm = max(r.shape[1] for r in rows); cv2.imwrite(a[0], np.vstack([cv2.copyMakeBorder(r, 0, 4, 0, Wm - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]))
