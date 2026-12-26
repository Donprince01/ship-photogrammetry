import csv, re, sys, collections
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, r"C:\Projects\Turva-Photogrammetry")
from tools_auto_cp import imread_u

G = Path(r"C:\Projects\Turva-Photogrammetry\work-rs-data2\gcp_curate3")
err = {r["image"].split(":")[-1]: float(r["err_px"]) for r in csv.DictReader(open(G / "t6_out/cp_report.csv", encoding="utf-8"))
       if r["point"] == "point 0" and r["err_px"]}
rows = [[q.strip() for q in l.split(",")] for l in open(G / "p05/cp_p05.csv", encoding="utf-8") if l.strip()]
rows = [r for r in rows if r[1] == "point 0" and Path(r[0]).stem in err]
by = collections.defaultdict(list)
for r in rows:
    by[re.sub(r"_\d{4}$", "", Path(r[0]).stem)].append(r)
tiles = []
for shot, rs in sorted(by.items()):
    rs = sorted(rs, key=lambda r: err[Path(r[0]).stem])
    for r in [rs[0], rs[len(rs) // 2], rs[-1]][:len(rs)]:
        I = imread_u(r[0]); s = 1920 / I.shape[1]; I = cv2.resize(I, None, fx=s, fy=s)
        u, v = float(r[2]) * s, float(r[3]) * s
        J = cv2.copyMakeBorder(I, 50, 50, 50, 50, cv2.BORDER_CONSTANT)
        c = cv2.resize(J[int(v):int(v) + 100, int(u):int(u) + 100], (300, 300), interpolation=cv2.INTER_CUBIC)
        for a, b in (((150, 135), (150, 145)), ((150, 155), (150, 165)), ((135, 150), (145, 150)), ((155, 150), (165, 150))):
            cv2.line(c, a, b, (0, 0, 255), 1)
        cv2.putText(c, f"{Path(r[0]).stem[-26:]} {err[Path(r[0]).stem]:.0f}px", (2, 292), 0, 0.42, (0, 255, 255), 1)
        tiles.append(c)
while len(tiles) % 6: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(str(G / "p05/point0_groups.jpg"), np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
print(len(tiles))
