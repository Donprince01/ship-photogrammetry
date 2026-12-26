"""Draw the automatic points (|y| > 6.5, x 30-80) on a photo, coloured by |y|, plus the user's CPs 1/6/0/5/55/56/19/22.
usage: side_overlay.py out.jpg photo1 [photo2 ...]"""
import sys, csv, numpy as np, cv2
sys.path.insert(0, ".")
from tools_sil_eval import read_cameras
BA = "work-rs-data2/control-mesh-ba12"
cams = {c["name"]: c for c in read_cameras(BA)}
rows = list(csv.DictReader(open("work-rs-data2/auto_points/auto_all25.csv", encoding="utf-8")))
P = np.array([[float(r[k]) for k in "xyz"] for r in rows])
bp = {r["point"].split()[-1]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f"{BA}/ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
tiles = []
for name in sys.argv[2:]:
    c = cams[name]; im = cv2.imdecode(np.fromfile(f"{BA}/dense/images/{name}", np.uint8), cv2.IMREAD_COLOR)
    def proj(X):
        Xc = (c["R"] @ X.T).T + c["t"]
        return np.c_[c["fx"] * Xc[:, 0] / Xc[:, 2] + c["cx"], c["fy"] * Xc[:, 1] / Xc[:, 2] + c["cy"]], Xc[:, 2]
    C = -c["R"].T @ c["t"]; side = np.sign(C[1])
    sel = (np.abs(P[:, 1]) > 6.5) & (P[:, 0] > 30) & (P[:, 0] < 80) & (np.sign(P[:, 1]) == side)
    uv, dep = proj(P[sel]); ay = np.abs(P[sel, 1])
    ok = (dep > 0) & (uv[:, 0] > 0) & (uv[:, 0] < c["w"]) & (uv[:, 1] > 0) & (uv[:, 1] < c["h"])
    s = max(1, round(c["w"] / 1800))
    for (u, v), a in zip(uv[ok], ay[ok]):
        col = (0, 0, 255) if a > 9.1 else (0, 200, 255) if a > 8.95 else (0, 220, 0) if a > 8.8 else (255, 120, 0) if a > 8.0 else (255, 0, 255)
        cv2.circle(im, (int(u), int(v)), 4 * s, col, -1)
    for k in ("1", "6", "0", "5", "55", "56", "19", "22", "13", "14"):
        if k in bp and np.sign(bp[k][1]) == side:
            uvk, d = proj(bp[k][None]); u, v = uvk[0]
            cv2.drawMarker(im, (int(u), int(v)), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 18 * s, 2 * s)
            cv2.putText(im, k, (int(u) + 8 * s, int(v) - 8 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, (255, 255, 255), 2 * s)
    if ok.sum():
        u0, v0 = uv[ok].min(0) - 150 * s; u1, v1 = uv[ok].max(0) + 150 * s
        im = im[int(max(0, v0)):int(min(c["h"], v1)), int(max(0, u0)):int(min(c["w"], u1))]
    im = cv2.resize(im, (1400, int(1400 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.putText(im, f"{name[:60]}  cam y {C[1]:+.0f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    tiles.append(im)
cv2.imwrite(sys.argv[1], np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85]); print("wrote", sys.argv[1])
