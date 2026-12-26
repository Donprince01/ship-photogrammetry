"""Gridded crop of a photo around a BA box. usage: grid_crop.py out.jpg photo x0,x1,y0,y1,z0,z1 [zoom] [grid_px]"""
import sys, numpy as np, cv2
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
sys.path.insert(0, "work-rs-data2/points_tool"); import points_tool as PT
photos, _ = PT.catalog()
out, ph, box = sys.argv[1], sys.argv[2].casefold(), [float(v) for v in sys.argv[3].split(",")]
zoom = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0; gp = int(sys.argv[5]) if len(sys.argv) > 5 else 20
B = cv2.imdecode(np.fromfile(str(photos[ph].path), np.uint8), cv2.IMREAD_COLOR); H, W = B.shape[:2]
R, t, (f, cx, cy, kk) = seed[ph]
C = np.array([[x, y, z] for x in box[:2] for y in box[2:4] for z in box[4:]]); q = C @ R.T + t
a, b = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]; d = 1 + kk * (a * a + b * b); u, v = f * a * d + cx, f * b * d + cy
x0, y0, x1, y1 = int(max(0, u.min())), int(max(0, v.min())), int(min(W, u.max())), int(min(H, v.max()))
cr = cv2.resize(B[y0:y1, x0:x1], (int((x1 - x0) * zoom), int((y1 - y0) * zoom)), interpolation=cv2.INTER_CUBIC)
for g in range((x0 // gp + 1) * gp, x1, gp):
    X = int((g - x0) * zoom); cv2.line(cr, (X, 0), (X, cr.shape[0]), (0, 200, 255) if g % (gp * 5) == 0 else (110, 110, 110), 1)
    if g % (gp * 5) == 0: cv2.putText(cr, str(g), (X + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
for g in range((y0 // gp + 1) * gp, y1, gp):
    Y = int((g - y0) * zoom); cv2.line(cr, (0, Y), (cr.shape[1], Y), (0, 200, 255) if g % (gp * 5) == 0 else (110, 110, 110), 1)
    if g % (gp * 5) == 0: cv2.putText(cr, str(g), (2, Y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
cv2.imwrite(out, cr, [cv2.IMWRITE_JPEG_QUALITY, 88]); print(out, cr.shape, "crop", x0, y0, x1, y1)
