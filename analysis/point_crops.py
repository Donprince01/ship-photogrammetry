"""Context crops of automatic points: for each listed point, its seed photo and the 3 other photos furthest apart in the
obs list, 220 px around the matched pixel, point marked. usage: point_crops.py <auto.csv> <out.jpg> <idx,idx,...> [label,label,...]"""
import sys, csv, numpy as np, cv2
from pathlib import Path
BA = Path("work-rs-data2/control-mesh-ba12/dense/images")
f, out, ids = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(",")]
labs = sys.argv[4].split(",") if len(sys.argv) > 4 else [""] * len(ids)
rows = {int(r["point"].split()[-1]): r for r in csv.DictReader(open(f, encoding="utf-8"))}
H = 220; cell = 260; strips = []
for k, lab in zip(ids, labs):
    r = rows[k]
    obs = [(o.split("@")[0], np.array([float(v) for v in o.split("@")[1].split(",")])) for o in r["obs"].split(";")]
    pick = [0] + list(np.linspace(1, len(obs) - 1, min(3, len(obs) - 1)).round().astype(int)) if len(obs) > 1 else [0]
    tiles = []
    for q in pick:
        n, uv = obs[q]
        im = cv2.imdecode(np.fromfile(str(BA / n), np.uint8), cv2.IMREAD_COLOR)
        c = cv2.getRectSubPix(im, (H, H), (float(uv[0] - 0.5), float(uv[1] - 0.5)))
        c = cv2.resize(c, (cell, cell), interpolation=cv2.INTER_CUBIC)
        cv2.circle(c, (cell // 2, cell // 2), 9, (0, 0, 255), 1); cv2.drawMarker(c, (cell // 2, cell // 2), (0, 255, 255), cv2.MARKER_CROSS, 6, 1)
        cv2.putText(c, n[:30], (3, cell - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        tiles.append(c)
    while len(tiles) < 4: tiles.append(np.full((cell, cell, 3), 255, np.uint8))
    L = np.full((cell, 200, 3), 255, np.uint8)
    for li, t in enumerate([f"auto {k} {lab}", r["region"], f"x {float(r['x']):.2f} y {float(r['y']):.2f}", f"z {float(r['z']):.2f}",
                            f"search dist {r['dist_cm']} cm", f"{r['views']} photos"]):
        cv2.putText(L, t, (4, 22 + 24 * li), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    strips.append(np.hstack([L] + tiles))
cv2.imwrite(out, np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 85]); print("wrote", out)
