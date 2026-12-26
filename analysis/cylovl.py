"""Overlay vertical-cylinder hypotheses (colour per hypothesis) in photos.
cylovl.py out.jpg photo1,photo2,... box=x0,x1,y0,y1,z0,z1 xc,yc,r,z0,z1 [...]  (red, green, blue, yellow, magenta)"""
import sys, json, numpy as np, cv2
sys.path.insert(0, ".")
from tools_sil_eval import read_cameras
from pathlib import Path
BA = Path("work-rs-data2/control-mesh-ba12")
ov = json.load(open("work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json", encoding="utf-8"))
cams = {c["name"]: c for c in read_cameras(BA)}
for n, e in ov.items():
    if n in cams:
        cams[n].update(R=np.array(e["R"]), t=np.array(e["t"]), fx=e["fx"], fy=e["fy"], cx=e["cx"], cy=e["cy"])
def cam(nm): return cams[[k for k in cams if k.startswith(nm)][0]]
def pr(c, X):
    q = (c["R"] @ np.atleast_2d(X).T).T + c["t"]
    return np.c_[c["fx"] * q[:, 0] / q[:, 2] + c["cx"], c["fy"] * q[:, 1] / q[:, 2] + c["cy"]]
out, names, box = sys.argv[1], sys.argv[2].split(","), [float(v) for v in sys.argv[3][4:].split(",")]
hyps = [list(map(float, s.split(","))) for s in sys.argv[4:]]
COL = [(0, 0, 255), (0, 220, 0), (255, 80, 0), (0, 230, 255), (255, 0, 255)]
tiles = []
for nm in names:
    c = cam(nm); img = cv2.imread(str(BA / "realityscan/input" / c["name"]))
    cor = np.array([[x, y, z] for x in box[:2] for y in box[2:4] for z in box[4:]]); uv = pr(c, cor)
    u0, v0 = np.maximum(np.floor(uv.min(0)).astype(int), 0); u1, v1 = np.minimum(np.ceil(uv.max(0)).astype(int), (img.shape[1], img.shape[0]))
    crop = img[v0:v1, u0:u1].copy(); s = float(__import__("os").environ.get("OVL_H", 420)) / crop.shape[0]
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    C = -c["R"].T @ c["t"]
    for k, (xc, yc, r, z0, z1) in enumerate(hyps):
        col = COL[k % len(COL)]
        a = np.linspace(0, 2 * np.pi, 73)
        for z in (z0, z1):
            P = np.c_[xc + r * np.cos(a), yc + r * np.sin(a), np.full_like(a, z)]
            q = ((pr(c, P) - (u0, v0)) * s).astype(np.int32)
            cv2.polylines(crop, [q], False, col, 1, cv2.LINE_AA)
        d = np.array([xc, yc]) - C[:2]; dn = d / np.linalg.norm(d); perp = np.array([-dn[1], dn[0]])
        for sg in (-1, 1):                     # silhouette generators (approx. tangent points)
            Pt = np.array([xc, yc]) + sg * r * perp
            q = ((pr(c, np.array([[Pt[0], Pt[1], z0], [Pt[0], Pt[1], z1]])) - (u0, v0)) * s).astype(int)
            cv2.line(crop, tuple(q[0]), tuple(q[1]), col, 1, cv2.LINE_AA)
    cv2.putText(crop, c["name"][:34], (4, 14), 0, 0.45, (0, 255, 0), 1)
    tiles.append(crop)
W = max(t.shape[1] for t in tiles); rows = []
for i in range(0, len(tiles), 3):
    row = [np.pad(t, ((0, 0), (0, W - t.shape[1]), (0, 0))) for t in tiles[i:i + 3]]
    row += [np.zeros_like(row[0])] * (3 - len(row)); rows.append(np.hstack(row))
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92]); print(out)
