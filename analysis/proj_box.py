"""Project a mesh box region and control points into photos (run camera + per-photo correction); contact sheet.
usage: proj_box.py out.jpg run box(x0,x1,y0,y1,z0,z1) pts(comma) photo1 photo2 ..."""
import sys, csv, re, numpy as np, cv2
from pathlib import Path
from tools_sil_eval import read_cameras, read_obj
out, run, box, plist = sys.argv[1], Path(sys.argv[2]), np.array([float(v) for v in sys.argv[3].split(",")]), sys.argv[4].split(",")
names = sys.argv[5:]
ba = Path("work-rs-data2/control-mesh-ba12")
cams = {c["name"]: c for c in read_cameras(ba)}
corr = {}
for l in list(open(run / "camera_corrections.csv", encoding="utf-8"))[1:]:
    f_ = l.strip().split(","); corr[f_[0]] = np.array([float(v) for v in f_[1:4]]) * 1e-3
pts = {r["point"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(open(ba / "ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
pts.update({r["point"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(open("work-rs-data2/shipsdf/cp_overrides_20261219b.csv", encoding="utf-8"))})
V, F = read_obj(run / "sdf_recess.obj")
inb = ((V >= box[[0, 2, 4]]) & (V <= box[[1, 3, 5]])).all(1)
Vb = V[inb]
def proj(X, c, w):
    C = -c["R"].T @ c["t"]; d = X - C; dist = np.linalg.norm(d, axis=1); dn = d / dist[:, None]
    dc = dn - np.cross(np.broadcast_to(w, dn.shape), dn); q = dc @ c["R"].T
    z = np.maximum(q[:, 2], 1e-6)
    return np.c_[c["fx"] * q[:, 0] / z + c["cx"], c["fy"] * q[:, 1] / z + c["cy"]], q[:, 2]
tiles = []
for n in names:
    c = next((cams[k] for k in cams if k.startswith(n)), None)
    if c is None: print("no camera", n); continue
    im = cv2.imdecode(np.fromfile(str(ba / "dense/images" / c["name"]), np.uint8), cv2.IMREAD_COLOR)
    w = corr.get(c["name"], np.zeros(3))
    uv, z = proj(Vb, c, w); ok = z > 0
    ov = im.copy()
    for (u, v) in uv[ok][::3].astype(int):
        if 0 <= u < im.shape[1] and 0 <= v < im.shape[0]: cv2.circle(ov, (u, v), 1, (0, 255, 255), -1)
    im = cv2.addWeighted(im, 0.55, ov, 0.45, 0)
    for k in plist:
        key = f"point {k}"
        if key not in pts: continue
        p, zz = proj(np.array([pts[key]]), c, w)
        if zz[0] > 0:
            u, v = p[0].astype(int); cv2.circle(im, (u, v), 6, (255, 0, 255), 2); cv2.putText(im, k, (u + 7, v - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    s = 900 / max(im.shape[:2]); im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.putText(im, c["name"][:60], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    tiles.append(im)
H = max(t.shape[0] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
rows = [np.hstack(tiles[i:i + 2]) if len(tiles[i:i + 2]) == 2 else np.hstack([tiles[i], np.zeros_like(tiles[i])]) for i in range(0, len(tiles), 2)]
Wm = max(r.shape[1] for r in rows); rows = [cv2.copyMakeBorder(r, 0, 0, 0, Wm - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(out)
