"""max-z height map of a mesh (BA frame) over a box; writes a colour image with labels. usage: topz_map.py mesh.obj out.jpg x0,x1,y0,y1 [res]"""
import sys, numpy as np, cv2
from tools_sil_eval import read_obj
V, F = read_obj(sys.argv[1]); x0, x1, y0, y1 = [float(v) for v in sys.argv[3].split(",")]; r = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
T = V[F]; c = T.mean(1)
sel = (c[:, 0] > x0 - 1) & (c[:, 0] < x1 + 1) & (c[:, 1] > y0 - 1) & (c[:, 1] < y1 + 1)
T = T[sel]
rng = np.random.default_rng(0)
nx, ny = int((x1 - x0) / r), int((y1 - y0) / r)
Z = np.full((ny, nx), np.nan)
for k in range(12):
    a = rng.random((len(T), 2)); m = a.sum(1) > 1; a[m] = 1 - a[m]
    P = T[:, 0] + a[:, :1] * (T[:, 1] - T[:, 0]) + a[:, 1:] * (T[:, 2] - T[:, 0])
    P = np.r_[P, T.reshape(-1, 3)]
    ix = ((P[:, 0] - x0) / r).astype(int); iy = ((y1 - P[:, 1]) / r).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    np.fmax.at(Z, (iy[ok], ix[ok]), P[ok, 2])
print("z range", np.nanmin(Z), np.nanmax(Z))
zl, zh = 14.0, 24.0
n = np.clip((Z - zl) / (zh - zl), 0, 1); n[np.isnan(n)] = 0
img = cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_JET); img[np.isnan(Z)] = 0
sc = max(1, int(1600 / nx)); img = cv2.resize(img, (nx * sc, ny * sc), interpolation=cv2.INTER_NEAREST)
for xv in range(int(np.ceil(x0)), int(x1) + 1):
    X = int((xv - x0) / r * sc); cv2.line(img, (X, 0), (X, 6 if xv % 5 else 14), (255, 255, 255), 1)
    if xv % 5 == 0: cv2.putText(img, str(xv), (X + 2, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
for yv in range(int(np.ceil(y0)), int(y1) + 1):
    Y = int((y1 - yv) / r * sc); cv2.line(img, (0, Y), (6 if yv % 5 else 14, Y), (255, 255, 255), 1)
    cv2.putText(img, str(yv), (16, Y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
# contour labels: print z per 1 m cell centre row y=0, +-3
for yy in (0, 2.5, -2.5):
    iy = int((y1 - yy) / r)
    print(f"y={yy:+.1f}: " + " ".join(f"{x0 + i * r:.0f}:{Z[iy, i]:.1f}" for i in range(0, nx, int(1 / r))))
cv2.imwrite(sys.argv[2], img)
