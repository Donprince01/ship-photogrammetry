"""Rectified side view of a wall plane from one photo, with a metric grid.
usage: rectify.py out.png photo-prefix side x0,x1,z0,z1 res_m wallname [run]
wallname: a recess name in recess_<run>.json whose wall fit defines t(x, z) (t = side * y)"""
import sys, json, numpy as np, cv2
from pathlib import Path
from tools_sil_eval import read_cameras
out, pre, side = sys.argv[1], sys.argv[2], int(sys.argv[3])
x0, x1, z0, z1 = [float(v) for v in sys.argv[4].split(",")]; r = float(sys.argv[5]); wn = sys.argv[6]
run = sys.argv[7] if len(sys.argv) > 7 else "run30"
ba = Path("work-rs-data2/control-mesh-ba12")
J = json.load(open(f"work-rs-data2/shipsdf/recess/recess_{run}.json"))["recesses"]
rr = next(q for q in J if q["name"] == wn); ref = rr["wall_fit"].get("ref", wn)
co = next(q for q in J if q["name"] == ref)["wall_fit"]["coef"]
c = next(c for c in read_cameras(ba) if c["name"].startswith(pre))
im = cv2.imdecode(np.fromfile(str(ba / "dense/images" / c["name"]), np.uint8), cv2.IMREAD_COLOR)
xs = np.arange(x1, x0, -r) if side > 0 else np.arange(x0, x1, r)       # port: bow to the left (as seen from port)
zs = np.arange(z1, z0, -r)
X, Z = np.meshgrid(xs, zs)
Y = side * (co[0] + co[1] * X + co[2] * Z)
P = np.stack([X, Y, Z], -1).reshape(-1, 3)
q = P @ c["R"].T + c["t"]
u = (c["fx"] * q[:, 0] / q[:, 2] + c["cx"]).reshape(X.shape).astype(np.float32)
v = (c["fy"] * q[:, 1] / q[:, 2] + c["cy"]).reshape(X.shape).astype(np.float32)
img = cv2.remap(im, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
for k in np.arange(np.ceil(x0 * 2) / 2, x1 + 1e-6, 0.5):
    j = int(round((x1 - k) / r)) if side > 0 else int(round((k - x0) / r))
    col = (255, 0, 255) if abs(k - round(k)) < 1e-6 else (200, 120, 200)
    cv2.line(img, (j, 0), (j, 8 if col[1] == 120 else 16), col, 1); cv2.line(img, (j, img.shape[0] - 1), (j, img.shape[0] - (8 if col[1] == 120 else 16)), col, 1)
    if abs(k - round(k)) < 1e-6: cv2.putText(img, f"{k:.0f}", (j + 2, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
for k in np.arange(np.ceil(z0 * 2) / 2, z1 + 1e-6, 0.5):
    i = int(round((z1 - k) / r))
    big = abs(k - round(k)) < 1e-6
    cv2.line(img, (0, i), (16 if big else 8, i), (255, 0, 255), 1); cv2.line(img, (img.shape[1] - 1, i), (img.shape[1] - (16 if big else 8), i), (255, 0, 255), 1)
    if big: cv2.putText(img, f"{k:.0f}", (18, i + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
cv2.imwrite(out, img); print(out, img.shape, "photo px per grid px", round(float(np.hypot(np.gradient(u, axis=1), np.gradient(v, axis=1)).mean()), 2))
