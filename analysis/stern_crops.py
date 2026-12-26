"""Stern crops: clicks (green ring) vs BA12 projection (red cross) per point; red line joins them."""
import csv, ntpath, sys, numpy as np, cv2
sys.path.insert(0, "C:/Projects/Turva-Photogrammetry"); sys.path.insert(0, "C:/Projects/Turva-Photogrammetry/work-rs-data2/points_tool")
import tools_ba_cams as B, points_tool as T
X, pose = B.load("work-rs-data2/control-mesh-ba12")
photos, _ = T.catalog()
rows = list(csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")))
SHOW = {"point 7", "point 8", "point 24", "point 32", "point 25", "point 69", "point 71", "point 3", "point 4", "point 35", "point 68"}
out_name, keys = sys.argv[1], sys.argv[2:]
tiles = []
for key in keys:
    im = cv2.imdecode(np.fromfile(photos[key].path, np.uint8), cv2.IMREAD_COLOR)
    clicks = {r[1].strip(): (float(r[2]), float(r[3])) for r in rows if len(r) >= 4 and ntpath.basename(r[0]).casefold() == key}
    pts = []
    for lab, uv in clicks.items():
        if lab in SHOW and lab in X:
            pts.append((lab, np.array(uv), B.project(pose[key], X[lab])))
    allxy = np.array([p for _, a, b in pts for p in (a, b)])
    c = allxy.mean(0); span = max(np.ptp(allxy[:, 0]), np.ptp(allxy[:, 1]) * 1.6, 160) * 1.5
    x0, x1 = int(max(0, c[0] - span / 2)), int(min(im.shape[1], c[0] + span / 2))
    y0, y1 = int(max(0, c[1] - span / 3.2)), int(min(im.shape[0], c[1] + span / 3.2))
    s = 760 / (x1 - x0)
    crop = cv2.resize(im[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    for lab, a, b in pts:
        A = tuple(int(v) for v in (a - [x0, y0]) * s); Bp = tuple(int(v) for v in (b - [x0, y0]) * s)
        cv2.line(crop, A, Bp, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(crop, Bp, (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
        cv2.circle(crop, A, 7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(crop, lab[6:], (A[0] + 8, A[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(crop, lab[6:], (A[0] + 8, A[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.rectangle(crop, (0, 0), (760, 24), (0, 0, 0), -1)
    cv2.putText(crop, f"{key}  (x{s:.1f})", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    tiles.append(crop)
H = max(t.shape[0] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 4, cv2.BORDER_CONSTANT) for t in tiles]
rows_ = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
W = max(r.shape[1] for r in rows_)
sheet = np.vstack([cv2.copyMakeBorder(r, 0, 4, 0, W - r.shape[1], cv2.BORDER_CONSTANT) for r in rows_])
cv2.imwrite(f"{sys.argv[0].rsplit('/', 1)[0]}/{out_name}", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]); print(sheet.shape)
