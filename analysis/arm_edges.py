"""Detect the arm's top/bottom edges in a rectified side view along columns near a rough line.
usage: arm_edges.py rect.png out.png side X0,X1,Z0,Z1 res xa,za,xb,zb halfwidth"""
import sys, numpy as np, cv2
im = cv2.imread(sys.argv[1]); out = sys.argv[2]; side = int(sys.argv[3])
X0, X1, Z0, Z1 = [float(v) for v in sys.argv[4].split(",")]; r = float(sys.argv[5])
xa, za, xb, zb = [float(v) for v in sys.argv[6].split(",")]; hw = float(sys.argv[7])
g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
col = lambda x: (X1 - x) / r if side > 0 else (x - X0) / r
res = []
for x in np.arange(min(xa, xb), max(xa, xb) + 1e-6, 0.25):
    zc = za + (zb - za) * (x - xa) / (xb - xa)
    j = int(round(col(x)))
    if not (0 <= j < g.shape[1]): continue
    i0, i1 = int((Z1 - (zc + hw)) / r), int((Z1 - (zc - hw)) / r)
    i0, i1 = max(i0, 1), min(i1, g.shape[0] - 2)
    p = g[i0:i1, max(j - 3, 0):j + 4].mean(1)
    d = np.gradient(p)
    top = int(np.argmax(d)); bot = int(np.argmin(d[top + 8:])) + top + 8 if top + 8 < len(d) else top
    zt, zb_ = Z1 - (i0 + top) * r, Z1 - (i0 + bot) * r
    res.append((x, zt, zb_, d[top], d[bot]))
    print(f"x {x:6.2f}  top z {zt:6.3f}  bottom z {zb_:6.3f}  thick {zt - zb_:5.2f}   contrast {d[top]:5.1f} {d[bot]:6.1f}")
vis = im.copy()
for x, zt, zb_, *_ in res:
    j = int(round(col(x)))
    cv2.circle(vis, (j, int((Z1 - zt) / r)), 2, (0, 0, 255), -1); cv2.circle(vis, (j, int((Z1 - zb_) / r)), 2, (255, 0, 0), -1)
cv2.imwrite(out, vis)
