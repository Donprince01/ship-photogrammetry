"""boxview.py x0,x1,y0,y1,z0,z1 [name-substring ...]: for every photo (or the named ones) that sees the 3D box: camera
centre, image size, projected box bbox (px) and px per metre at the box centre. Sorted by px/m."""
import sys, json, numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]
sys.path.insert(0, ".")
from pathlib import Path
from tools_sil_eval import read_cameras
import cv2
BA = Path("work-rs-data2/control-mesh-ba12")
ov = json.load(open("work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json", encoding="utf-8"))
cams = {c["name"]: c for c in read_cameras(BA)}
for n, e in ov.items():
    if n in cams:
        cams[n].update(R=np.array(e["R"]), t=np.array(e["t"]), fx=e["fx"], fy=e["fy"], cx=e["cx"], cy=e["cy"])
b = [float(v) for v in sys.argv[1].split(",")]
want = sys.argv[2:]
C = np.array([[x, y, z] for x in b[0:2] for y in b[2:4] for z in b[4:6]])
mid = C.mean(0)
rows = []
for n, c in cams.items():
    if want and not any(w.casefold() in n.casefold() for w in want):
        continue
    if any(s in n for s in ("DO NOT USE", "_doubles", "unplaced")):
        continue
    q = (c["R"] @ C.T).T + c["t"]
    if (q[:, 2] <= 0.5).any():
        continue
    uv = np.c_[c["fx"] * q[:, 0] / q[:, 2] + c["cx"], c["fy"] * q[:, 1] / q[:, 2] + c["cy"]]
    W, H = c.get("w", 2 * c["cx"]), c.get("h", 2 * c["cy"])
    lo, hi = uv.min(0), uv.max(0)
    if hi[0] < 0 or hi[1] < 0 or lo[0] > W or lo[1] > H:
        continue
    vis = (min(hi[0], W) - max(lo[0], 0)) * (min(hi[1], H) - max(lo[1], 0)) / max((hi[0] - lo[0]) * (hi[1] - lo[1]), 1)
    if vis < (0.15 if want else 0.5):
        continue
    qm = c["R"] @ mid + c["t"]
    ppm = c["fx"] / qm[2]
    cc = -c["R"].T @ c["t"]
    rows.append((ppm, n, cc, lo, hi, int(W), int(H), vis))
for ppm, n, cc, lo, hi, W, H, vis in sorted(rows, key=lambda r: -r[0])[:40]:
    print(f"{ppm:6.1f} px/m  {n:60s} cam ({cc[0]:6.1f},{cc[1]:6.1f},{cc[2]:6.1f})  box {lo[0]:.0f},{lo[1]:.0f},{hi[0]:.0f},{hi[1]:.0f}  img {W}x{H}  in {vis:.2f}")
