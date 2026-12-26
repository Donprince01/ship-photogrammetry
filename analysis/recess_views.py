"""Best photos of a side spot + outline drawing of recess polygons. usage: recess_views.py side x z [n]"""
import sys, json, numpy as np, torch
from tools_sil_eval import read_cameras
side, x, z = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); nbest = int(sys.argv[4]) if len(sys.argv) > 4 else 12
ck = torch.load("work-rs-data2/shipsdf/run30/model.pt", map_location="cpu", weights_only=False)
drop = {n for n, d in zip(ck["names"], ck.get("drop", [False] * len(ck["names"]))) if d}
X = np.array([x, side * 9.0, z]); nrm = np.array([0, side, 0.0])
rows = []
for c in read_cameras("work-rs-data2/control-mesh-ba12"):
    if c["name"] in drop: continue
    C = -c["R"].T @ c["t"]; d = C - X; dist = np.linalg.norm(d); cos = d @ nrm / dist
    q = c["R"] @ X + c["t"]
    if q[2] <= 0 or cos < 0.5: continue
    u, v = c["fx"] * q[0] / q[2] + c["cx"], c["fy"] * q[1] / q[2] + c["cy"]
    if not (0.1 * c["w"] < u < 0.9 * c["w"] and 0.1 * c["h"] < v < 0.9 * c["h"]): continue
    rows.append((c["fx"] / dist * cos, c["name"], dist, cos, u, v))
rows.sort(reverse=True)
for r in rows[:nbest]: print(f"{r[0]:6.1f} px/m  {r[1][:60]:60s} dist {r[2]:6.1f} cos {r[3]:.2f}")
