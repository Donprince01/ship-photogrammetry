"""Contact sheet of clicks for one point: python tools_cp_sheet.py <clicks.csv> <point n> <out.jpg> [report.csv] [max tiles]
Each tile: 160x160 crop around the click (at 1920 px scale), red cross; title = image stem and, with the report, the error."""
import csv, sys, collections
from pathlib import Path
import cv2, numpy as np

def main(inp, pt, out, rep="", maxn=120):
    pt = f"point {pt}"
    err = {}
    if rep:
        for r in csv.DictReader(open(rep, encoding="utf-8")):
            if r["point"] == pt and r["err_px"]:
                err[r["image"].split(":")[-1]] = float(r["err_px"])
    rows = [r for r in csv.reader(open(inp, encoding="utf-8")) if len(r) == 4 and r[1].strip() == pt]
    rows.sort(key=lambda r: -err.get(Path(r[0]).stem, -1))
    tiles = []
    for r in rows[:int(maxn)]:
        im = cv2.imdecode(np.fromfile(r[0].strip(), np.uint8), 1)
        if im is None: continue
        s = 1920 / im.shape[1]; im = cv2.resize(im, None, fx=s, fy=s)
        u, v = float(r[2]) * s, float(r[3]) * s
        im = cv2.copyMakeBorder(im, 80, 80, 80, 80, cv2.BORDER_CONSTANT)
        t = im[int(v):int(v) + 160, int(u):int(u) + 160].copy()
        cv2.drawMarker(t, (80, 80), (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
        e = Path(r[0].strip()).stem
        cv2.putText(t, e[-22:], (2, 150), 0, 0.33, (0, 255, 255), 1)
        if e in err: cv2.putText(t, f"{err[e]:.0f}px", (2, 12), 0, 0.4, (0, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % 10: tiles.append(np.zeros((160, 160, 3), np.uint8))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)]))
    print(len(rows), "clicks ->", out)

if __name__ == "__main__":
    main(*sys.argv[1:])
