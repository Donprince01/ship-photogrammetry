"""Crops of a 3D box (BA12 frame) in photos: projects the box corners with each photo's BA12 camera (on-deck overrides
applied) and cuts that part of the undistorted image. Optional 3D points are marked (yellow, labelled).
usage: box_crops.py <out.jpg> x0,x1,y0,y1,z0,z1 <photo> [photo ...] [--h 360] [--cols 3] [--pts name=x,y,z;...]"""
import sys, json, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, ".")
from tools_sil_eval import read_cameras

BA = Path("work-rs-data2/control-mesh-ba12")
argv = sys.argv[1:]
def opt(k, d):
    if k in argv:
        i = argv.index(k); v = argv[i + 1]; del argv[i:i + 2]; return v
    return d
Hh = int(opt("--h", 360)); cols = int(opt("--cols", 3)); pts = opt("--pts", "")
out, box, photos = argv[0], np.array([float(v) for v in argv[1].split(",")]), argv[2:]
P3 = [(p.split("=")[0], np.array([float(v) for v in p.split("=")[1].split(",")])) for p in pts.split(";") if p]
ov = json.load(open("work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json", encoding="utf-8"))
cams = {c["name"]: c for c in read_cameras(BA)}
for n, e in ov.items():
    if n in cams:
        cams[n].update(R=np.array(e["R"]), t=np.array(e["t"]), fx=e["fx"], fy=e["fy"], cx=e["cx"], cy=e["cy"])
corners = np.array([[x, y, z] for x in box[:2] for y in box[2:4] for z in box[4:]])
tiles = []
for nm in photos:
    hits = [k for k in cams if k.casefold().startswith(nm.casefold())]
    if not hits:
        print("no camera:", nm); continue
    c = cams[hits[0]]
    def pr(X):
        q = (c["R"] @ np.atleast_2d(X).T).T + c["t"]
        return np.c_[c["fx"] * q[:, 0] / q[:, 2] + c["cx"], c["fy"] * q[:, 1] / q[:, 2] + c["cy"]], q[:, 2]
    uv, z = pr(corners)
    if (z <= 0).any():
        print("box behind camera:", c["name"]); continue
    img = cv2.imread(str(BA / "realityscan/input" / c["name"]))
    u0, v0 = np.floor(uv.min(0)).astype(int); u1, v1 = np.ceil(uv.max(0)).astype(int)
    u0, v0 = max(u0, 0), max(v0, 0); u1, v1 = min(u1, img.shape[1]), min(v1, img.shape[0])
    if u1 - u0 < 8 or v1 - v0 < 8:
        print("box outside image:", c["name"]); continue
    crop = img[v0:v1, u0:u1].copy()
    s = Hh / crop.shape[0]
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    for lab, X in P3:
        q, zz = pr(X)
        if zz[0] > 0:
            a, b = (q[0] - (u0, v0)) * s
            cv2.circle(crop, (int(a), int(b)), 6, (0, 255, 255), 2); cv2.putText(crop, lab, (int(a) + 7, int(b) - 5), 0, 0.5, (0, 255, 255), 1)
    C = -c["R"].T @ c["t"]
    cv2.putText(crop, f"{c['name'][:34]} {crop.shape[1]/s:.0f}px cam[{C[0]:.0f},{C[1]:.0f},{C[2]:.0f}]", (5, 16), 0, 0.45, (0, 255, 0), 1)
    tiles.append(crop)
    print(c["name"], f"crop {u1-u0}x{v1-v0} px of {img.shape[1]}x{img.shape[0]}, scale {s:.2f}", flush=True)
rows = []
for i in range(0, len(tiles), cols):
    r = tiles[i:i + cols]; rows.append(np.hstack(r))
w = max(r.shape[1] for r in rows)
cv2.imwrite(out, np.vstack([cv2.copyMakeBorder(r, 0, 6, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 90])
print(out)
