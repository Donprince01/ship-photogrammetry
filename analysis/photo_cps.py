"""One undistorted BA12 photo (crop) with the existing control points drawn in, large. usage: photo_cps.py out.jpg name [x0,y0,x1,y1] [--w 1500]"""
import sys, csv, numpy as np, cv2
from pathlib import Path
from tools_sil_eval import read_cameras
BA = Path("work-rs-data2/control-mesh-ba12")
out, name = sys.argv[1], sys.argv[2]
crop = list(map(int, sys.argv[3].split(","))) if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else None
W = int(sys.argv[sys.argv.index("--w") + 1]) if "--w" in sys.argv else 1500
c = [c for c in read_cameras(BA) if c["name"] == name][0]
im = cv2.imdecode(np.fromfile(str(BA / "dense/images" / name), np.uint8), cv2.IMREAD_COLOR)
pts = {r["point"].split()[-1]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(BA / "ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
x0, y0, x1, y1 = crop or (0, 0, c["w"], c["h"])
img = im[y0:y1, x0:x1].copy(); s = W / img.shape[1]; img = cv2.resize(img, (W, int(img.shape[0] * s)), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
for k, X in pts.items():
    Xc = c["R"] @ X + c["t"]
    if Xc[2] <= 0: continue
    u = c["fx"] * Xc[0] / Xc[2] + c["cx"] - 0.5 - x0; v = c["fy"] * Xc[1] / Xc[2] + c["cy"] - 0.5 - y0
    p = (int(u * s), int(v * s))
    if 0 <= p[0] < img.shape[1] and 0 <= p[1] < img.shape[0]:
        cv2.circle(img, p, 7, (0, 255, 0), 2)
        cv2.putText(img, k, (p[0] + 8, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3); cv2.putText(img, k, (p[0] + 8, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
# pixel ruler every 50 source px for locating features
for gx in range((x0 // 50 + 1) * 50, x1, 50):
    cv2.line(img, (int((gx - x0) * s), 0), (int((gx - x0) * s), 8), (0, 0, 255), 1)
    if gx % 100 == 0: cv2.putText(img, str(gx), (int((gx - x0) * s) + 2, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
for gy in range((y0 // 50 + 1) * 50, y1, 50):
    cv2.line(img, (0, int((gy - y0) * s)), (8, int((gy - y0) * s)), (0, 0, 255), 1)
    if gy % 100 == 0: cv2.putText(img, str(gy), (10, int((gy - y0) * s) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out, img.shape, "photo", c["w"], c["h"])
