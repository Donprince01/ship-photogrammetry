"""zoom of a rectified side view with a 0.1 m grid. usage: rect_zoom.py rect.png out.png side x0full,x1full,z0full,z1full res xa,xb za,zb scale"""
import sys, numpy as np, cv2
im = cv2.imread(sys.argv[1]); out = sys.argv[2]; side = int(sys.argv[3])
X0, X1, Z0, Z1 = [float(v) for v in sys.argv[4].split(",")]; r = float(sys.argv[5])
xa, xb = [float(v) for v in sys.argv[6].split(",")]; za, zb = [float(v) for v in sys.argv[7].split(",")]; s = int(sys.argv[8])
col = lambda x: (X1 - x) / r if side > 0 else (x - X0) / r
row = lambda z: (Z1 - z) / r
c0, c1 = sorted([int(col(xa)), int(col(xb))]); r0, r1 = int(row(zb)), int(row(za))
crop = cv2.resize(im[r0:r1, c0:c1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
for k in np.arange(np.ceil(min(xa, xb) * 10) / 10, max(xa, xb) + 1e-6, 0.1):
    j = int((col(k) - c0) * s); big = abs(k * 2 - round(k * 2)) < 1e-6
    cv2.line(crop, (j, 0), (j, 10 if not big else 22), (255, 0, 255), 1)
    cv2.line(crop, (j, crop.shape[0] - 1), (j, crop.shape[0] - (10 if not big else 22)), (255, 0, 255), 1)
    if big: cv2.putText(crop, f"{k:.1f}", (j + 2, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
for k in np.arange(np.ceil(za * 10) / 10, zb + 1e-6, 0.1):
    i = int((row(k) - r0) * s); big = abs(k * 2 - round(k * 2)) < 1e-6
    cv2.line(crop, (0, i), (10 if not big else 22, i), (255, 0, 255), 1)
    cv2.line(crop, (crop.shape[1] - 1, i), (crop.shape[1] - (10 if not big else 22), i), (255, 0, 255), 1)
    if big: cv2.putText(crop, f"{k:.1f}", (24, i + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
cv2.imwrite(out, crop); print(out, crop.shape)
