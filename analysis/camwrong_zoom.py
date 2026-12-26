import sys, numpy as np, cv2
sys.path.insert(0, "C:/Projects/Turva-Photogrammetry/work-rs-data2/points_tool")
import points_tool as T
S = "C:/Projects/Turva-Photogrammetry/scratch"
photos, _ = T.catalog()
keys = sys.argv[2:]
tiles = []
for k in keys:
    im = cv2.imdecode(np.fromfile(photos[k].path, np.uint8), cv2.IMREAD_COLOR)
    rd = cv2.imdecode(np.fromfile(T.RENDERS / f"{k}.png", np.uint8), cv2.IMREAD_UNCHANGED)
    print(k, "photo", im.shape, "render", rd.shape)
    rd = cv2.resize(rd, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_AREA)
    if rd.ndim == 3 and rd.shape[2] == 4:
        mask = rd[:, :, 3] > 0; rgb = rd[:, :, :3]
    else:
        rgb = rd; mask = np.abs(rgb.astype(int) - [60, 40, 30]).sum(2) > 12; mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    # silhouette outline only (clearer than all mesh edges)
    m8 = mask.astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad = int(0.06 * (x1 - x0))
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad); x1, y1 = min(im.shape[1], x1 + pad), min(im.shape[0], y1 + pad)
    out = im.copy()
    cv2.drawContours(out, cnts, -1, (0, 0, 255), 2)
    crop = out[y0:y1, x0:x1]
    s = 1100 / crop.shape[1]
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    cv2.putText(crop, f"{k}  (x{s:.2f})", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    tiles.append(crop)
W = max(t.shape[1] for t in tiles)
sheet = np.vstack([cv2.copyMakeBorder(t, 0, 6, 0, W - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles])
cv2.imwrite(f"{S}/{sys.argv[1]}", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]); print(sheet.shape)
