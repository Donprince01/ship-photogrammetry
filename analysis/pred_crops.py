"""Crops around the projection of one 3D point in several photos (red cross = projection). usage: pred_crops.py out.jpg x,y,z name..."""
import sys, numpy as np, cv2
from tools_sil_eval import read_cameras
from pathlib import Path
BA = Path("work-rs-data2/control-mesh-ba12")
out = sys.argv[1]; X = np.array(list(map(float, sys.argv[2].split(",")))); names = sys.argv[3:]
cams = {c["name"]: c for c in read_cameras(BA)}
tiles = []
for n in names:
    c = cams[n]; im = cv2.imdecode(np.fromfile(str(BA / "dense/images" / n), np.uint8), cv2.IMREAD_COLOR)
    Xc = c["R"] @ X + c["t"]; u = c["fx"] * Xc[0] / Xc[2] + c["cx"] - 0.5; v = c["fy"] * Xc[1] / Xc[2] + c["cy"] - 0.5
    half = 30 if c["fx"] * 1.0 / Xc[2] < 60 else 60
    crop = cv2.getRectSubPix(im, (2 * half, 2 * half), (float(u), float(v)))
    crop = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_CUBIC)
    cv2.drawMarker(crop, (150, 150), (0, 0, 255), cv2.MARKER_CROSS, 24, 1)
    cv2.putText(crop, f"{n[:30]} {150/half:.1f}x", (3, 292), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
    tiles.append(crop)
while len(tiles) % 4: tiles.append(np.full((300, 300, 3), 255, np.uint8))
cv2.imwrite(out, np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out)
