"""Overlay the added parts (vertices after the run mesh) on photo crops. usage: parts_overlay.py out.jpg run nbase x0,x1,z0,z1 side photo ..."""
import sys, numpy as np, cv2
from pathlib import Path
from tools_sil_eval import read_cameras, read_obj
out, run, x0x1 = sys.argv[1], sys.argv[2], [float(v) for v in sys.argv[3].split(",")]; side = int(sys.argv[4])
ba = Path("work-rs-data2/control-mesh-ba12"); cams = read_cameras(ba)
V0, _ = read_obj(f"work-rs-data2/shipsdf/{run}/sdf_recess.obj"); V, F = read_obj(f"work-rs-data2/shipsdf/{run}/sdf_recess_obj.obj")
P = V[len(V0):]; P = P[side * P[:, 1] > 0]
Fp = F[(F >= len(V0)).all(1)]; Fp = Fp[side * V[Fp[:, 0], 1] > 0]
x0, x1, z0, z1 = x0x1
tiles = []
for pre in sys.argv[5:]:
    c = next(c for c in cams if c["name"].startswith(pre))
    im = cv2.imdecode(np.fromfile(str(ba / "dense/images" / c["name"]), np.uint8), cv2.IMREAD_COLOR)
    pj = lambda X: np.c_[c["fx"] * (X @ c["R"].T + c["t"])[:, 0] / (X @ c["R"].T + c["t"])[:, 2] + c["cx"], c["fy"] * (X @ c["R"].T + c["t"])[:, 1] / (X @ c["R"].T + c["t"])[:, 2] + c["cy"]]
    corners = np.array([[x, side * 9.0, z] for x in (x0, x1) for z in (z0, z1)])
    uv = pj(corners); lo = np.maximum(np.floor(uv.min(0)).astype(int) - 40, 0); hi = np.minimum(np.ceil(uv.max(0)).astype(int) + 40, [im.shape[1], im.shape[0]])
    crop = im[lo[1]:hi[1], lo[0]:hi[0]].copy(); s = 1100 / crop.shape[1]
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    ov = crop.copy()
    # draw only outer-facing faces' edges thinly: project face triangles and fill translucent
    C = -c["R"].T @ c["t"]
    tri = V[Fp]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); facing = (n * (C - tri.mean(1))).sum(1) > 0
    q = ((pj(tri[facing].reshape(-1, 3)) - lo) * s).reshape(-1, 3, 2).astype(np.int32)
    cv2.fillPoly(ov, list(q), (0, 200, 255))
    tiles.append(np.vstack([crop, cv2.addWeighted(crop, 0.55, ov, 0.45, 0)]))
W = max(t.shape[1] for t in tiles); tiles = [cv2.copyMakeBorder(t, 0, 4, 0, W - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
cv2.imwrite(out, np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out)
