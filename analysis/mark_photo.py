"""Photo crop (ORIGINAL photo file from by_angle, as the points tool shows it) with lettered arrows at given pixels.
usage: mark_photo.py out.jpg <photo name> x0,y0,x1,y1 W label:u,v[:dx,dy] ...  (u,v in pixels of the undistorted BA12 image)"""
import sys, numpy as np, cv2
from pathlib import Path
out, name, crop, W = sys.argv[1], sys.argv[2], list(map(int, sys.argv[3].split(","))), int(sys.argv[4])
im = cv2.imdecode(np.fromfile(str(Path("work-rs-data2/control-mesh-ba12/dense/images") / name), np.uint8), cv2.IMREAD_COLOR)
x0, y0, x1, y1 = crop
img = im[y0:y1, x0:x1].copy(); s = W / img.shape[1]
img = cv2.resize(img, (W, int(img.shape[0] * s)), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
for spec in sys.argv[5:]:
    parts = spec.split(":"); lab = parts[0]; u, v = map(float, parts[1].split(","))
    dx, dy = map(float, parts[2].split(",")) if len(parts) > 2 else (-60, -60)
    p = (int((u - x0) * s), int((v - y0) * s)); q = (int(p[0] + dx), int(p[1] + dy))
    cv2.arrowedLine(img, q, p, (0, 0, 0), 5, tipLength=0.18); cv2.arrowedLine(img, q, p, (0, 255, 255), 2, tipLength=0.18)
    cv2.circle(img, p, 9, (0, 255, 255), 2)
    cv2.putText(img, lab, (q[0] - 12, q[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6)
    cv2.putText(img, lab, (q[0] - 12, q[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
cv2.putText(img, name, (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
cv2.putText(img, name, (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out)
