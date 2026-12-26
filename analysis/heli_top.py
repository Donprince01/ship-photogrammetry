"""Top-down colour image of the helideck of run11 (BA frame), to see the painted circle and H."""
import json, numpy as np, cv2
S = "C:/Projects/Turva-Photogrammetry/scratch/"
Tb = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
Xr = np.load(S + "run11_verts_rhino.npy").astype(np.float64)
B = ((Xr - np.array(Tb["t"])) / Tb["s"]) @ np.array(Tb["R"])
C = np.load("work-rs-data2/shipsdf/run11/sdf_final_straight_colors.npy")
print("colours", C.shape, C.dtype, C.min(), C.max())
if C.dtype != np.uint8: C = np.clip(C * (255 if C.max() <= 1.0 else 1), 0, 255).astype(np.uint8)
hz = 15.788 + 0.01194 * B[:, 0]
s = (np.abs(B[:, 2] - hz) < 0.15) & (B[:, 0] > 72)
P, c = B[s], C[s]
res = 0.02; x0, x1, y0, y1 = 72.0, 102.0, -12.5, 12.5
W, H = int((x1 - x0) / res), int((y1 - y0) / res)
img = np.full((H, W, 3), 255, np.uint8)
u = ((P[:, 0] - x0) / res).astype(int); v = ((y1 - P[:, 1]) / res).astype(int)   # bow to the right, port (+y) up
ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
for du in (-1, 0, 1):
    for dv in (-1, 0, 1):
        uu, vv = np.clip(u[ok] + du, 0, W - 1), np.clip(v[ok] + dv, 0, H - 1)
        img[vv, uu] = c[ok][:, ::-1]            # RGB -> BGR
for xm in range(74, 102, 2):
    cv2.line(img, (int((xm - x0) / res), 0), (int((xm - x0) / res), 15), (0, 0, 255), 2)
    cv2.putText(img, str(xm), (int((xm - x0) / res) + 3, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
cv2.imwrite(S + "heli_top_run11.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
np.save(S + "heli_pts.npy", np.c_[P, c.astype(np.float64)])
print("wrote", img.shape, len(P), "points")
