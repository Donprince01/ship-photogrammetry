"""Crops of the paravane recess / gangway notch with the cut outlines drawn (wall plane of run30's fits).
usage: recess_crops.py out.jpg side x0,x1,z0,z1 photo-prefix ..."""
import sys, json, numpy as np, cv2
from pathlib import Path
from tools_sil_eval import read_cameras
out, side = sys.argv[1], int(sys.argv[2]); x0, x1, z0, z1 = [float(v) for v in sys.argv[3].split(",")]
ba = Path("work-rs-data2/control-mesh-ba12"); cams = read_cameras(ba)
J = json.load(open("work-rs-data2/shipsdf/recess/recess_run30.json"))["recesses"]
def wall(name, x, z):
    c = next(r for r in J if r["name"] == name)["wall_fit"]["coef"]
    return c[0] + c[1] * x + c[2] * z
polys = []
for r in J:
    if r["side"] != side or not any(k in r["name"] for k in ("paravane", "gangway", "lifeboat")): continue
    if r["shape"] == "rrect": (a, b), (c, d) = r["x"], r["z"]; P = [(b, d), (a, d), (a, c), (b, c)]
    else: P = r["pts"]
    P = np.array(P + [P[0]], float)
    Pd = np.concatenate([np.linspace(P[i], P[i + 1], 20) for i in range(len(P) - 1)])
    ref = r["wall_fit"].get("ref", r["name"])
    t = wall(ref, Pd[:, 0], Pd[:, 1])
    polys.append(np.c_[Pd[:, 0], side * t, Pd[:, 1]])
grid = []                                   # 1 m grid on the wall plane, labelled
for xv in range(int(x0), int(x1) + 1):
    for zv in np.arange(np.ceil(z0), z1 + 1e-9, 1.0):
        grid.append((xv, zv))
tiles = []
for pre in sys.argv[4:]:
    c = next((c for c in cams if c["name"].startswith(pre)), None)
    if c is None: print("no", pre); continue
    im = cv2.imdecode(np.fromfile(str(ba / "dense/images" / c["name"]), np.uint8), cv2.IMREAD_COLOR)
    def pj(X):
        q = X @ c["R"].T + c["t"]; return np.c_[c["fx"] * q[:, 0] / q[:, 2] + c["cx"], c["fy"] * q[:, 1] / q[:, 2] + c["cy"]]
    corners = np.array([[x, side * wall("port_paravane_tall", x, z), z] for x in (x0, x1) for z in (z0, z1)])
    uv = pj(corners); lo = np.floor(uv.min(0)).astype(int); hi = np.ceil(uv.max(0)).astype(int)
    pad = int(0.08 * max(hi - lo)); lo = np.maximum(lo - pad, 0); hi = np.minimum(hi + pad, [im.shape[1], im.shape[0]])
    crop = im[lo[1]:hi[1], lo[0]:hi[0]].copy()
    s = 1100 / max(crop.shape[:2]); crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    raw = crop.copy()
    for P in polys:
        p = ((pj(P) - lo) * s).astype(np.int32); cv2.polylines(crop, [p], False, (0, 255, 255), 1, cv2.LINE_AA)
    for (xv, zv) in grid:
        p = ((pj(np.array([[xv, side * wall("port_paravane_tall", xv, zv), zv]])) - lo) * s).astype(int)[0]
        cv2.drawMarker(crop, tuple(p), (255, 0, 255), cv2.MARKER_CROSS, 6, 1)
        if zv == np.ceil(z0) or xv == int(x0): cv2.putText(crop, f"{xv}" if zv == np.ceil(z0) else f"z{zv:.0f}", (p[0] + 3, p[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 255), 1)
    cv2.putText(raw, f"{c['name'][:50]}  {1 / s * 1:.2f} px", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    tiles.append(np.vstack([raw, crop]))
W = max(t.shape[1] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, 0, 0, W - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
cv2.imwrite(out, np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out, [t.shape for t in tiles])
