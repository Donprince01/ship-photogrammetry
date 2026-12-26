"""One crop per photo/video shot that sees a box: crane_scan2.py <out> x0,x1,y0,y1,z0,z1 [minsize]"""
import sys, re, json, numpy as np, cv2
sys.path.insert(0, ".")
from pathlib import Path
from tools_sil_eval import read_cameras
BA = Path("work-rs-data2/control-mesh-ba12")
out = sys.argv[1]
cams = read_cameras(BA)
ov = json.load(open("work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json", encoding="utf-8"))
for c in cams:
    if c["name"] in ov:
        e = ov[c["name"]]; c.update(R=np.array(e["R"]), t=np.array(e["t"]), fx=e["fx"], fy=e["fy"], cx=e["cx"], cy=e["cy"])
b = tuple(float(v) for v in sys.argv[2].split(","))
C = np.array([[x, y, z] for x in b[:2] for y in b[2:4] for z in b[4:]])
best = {}
for c in cams:
    n = c["name"]
    if any(s in n for s in ("DO NOT USE", "_doubles", "unplaced")):
        continue
    q = (c["R"] @ C.T).T + c["t"]
    if (q[:, 2] <= 0.5).any():
        continue
    uv = np.c_[c["fx"] * q[:, 0] / q[:, 2] + c["cx"], c["fy"] * q[:, 1] / q[:, 2] + c["cy"]]
    W, H = 2 * c["cx"], 2 * c["cy"]
    lo, hi = uv.min(0), uv.max(0)
    a = (min(hi[0], W) - max(lo[0], 0)) * (min(hi[1], H) - max(lo[1], 0))
    if min(hi[0], W) <= max(lo[0], 0) or min(hi[1], H) <= max(lo[1], 0) or a < 0.3 * (hi - lo).prod():
        continue
    size = np.sqrt(a)
    if size < (float(sys.argv[3]) if len(sys.argv) > 3 else 60):
        continue
    key = re.sub(r"_\d{4}\.jpg$", "", n)          # one per video shot
    if key not in best or size > best[key][0]:
        best[key] = (size, c, lo, hi)
items = sorted(best.values(), key=lambda r: -r[0])
print(len(items), "shots")
tiles = []
for size, c, lo, hi in items[:60]:
    img = cv2.imread(str(BA / "realityscan/input" / c["name"]))
    if img is None:
        continue
    u0, v0 = int(max(lo[0], 0)), int(max(lo[1], 0)); u1, v1 = int(min(hi[0], img.shape[1])), int(min(hi[1], img.shape[0]))
    cr = img[v0:v1, u0:u1]
    s = 240 / max(cr.shape[:2]); cr = cv2.resize(cr, (max(1, int(cr.shape[1] * s)), max(1, int(cr.shape[0] * s))))
    t = np.zeros((256, 240, 3), np.uint8); t[16:16 + cr.shape[0], :cr.shape[1]] = cr
    cv2.putText(t, c["name"][:30], (2, 11), 0, 0.33, (0, 255, 0), 1); tiles.append(t)
rows = [np.hstack(tiles[i:i + 8] + [np.zeros_like(tiles[0])] * (8 - len(tiles[i:i + 8]))) for i in range(0, len(tiles), 8)]
for k in range(0, len(rows), 4):
    cv2.imwrite(f"{out}_{k // 4}.jpg", np.vstack(rows[k:k + 4]), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(f"{out}_{k // 4}.jpg")
