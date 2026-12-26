import collections, re, sys, json
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, r"C:\Projects\Turva-Photogrammetry")
import tools_cp_crossref as X_, tools_save_analyse as T
from tools_gcp_from_hull import read_cam

G = T.G.resolve(); out = G / "t6_out"
t = (G / "t6_copy.rsproj").read_text(encoding="utf-8")
files = [(G / f.replace("\\", "/")).resolve() for f in re.findall(r'<input [^>]*?fileName="([^"]*)"', t)]
names = collections.Counter(f.name for f in files)
usable = {f.as_posix().lower(): f for f in files if names[f.name] == 1 or "/input/" in f.as_posix()}
cams = {}
for x in (out / "cams").rglob("*.xmp"):
    c = read_cam(x); k = (X_.W / x.relative_to(out / "cams")).with_suffix(".jpg").as_posix().lower()
    if c and k in usable: cams[k] = c
n = np.array([0.003, 0.03, -1.0]); n /= np.linalg.norm(n)
XS = {"point 47": np.array([4.81, -44.09, 10.8]), "point 48": np.array([-4.79, -43.68, 10.72])}
tiles, meta = [], []
for pt, X in XS.items():
    for k, c in sorted(cams.items()):
        d = (c["C"] - X) / np.linalg.norm(c["C"] - X)
        a = np.degrees(np.arccos(d @ n))
        if a > 75: continue
        I = X_.Img.get(usable[k])[0]; h, w = I.shape[:2]
        (u, v), z = X_.proj(c, X_.K_of(c, w, h), X)
        if z <= 0 or not (40 < u < w - 40 and 40 < v < h - 40): continue
        s = 1920 / w
        J = cv2.copyMakeBorder(cv2.resize(I, None, fx=s, fy=s), 60, 60, 60, 60, cv2.BORDER_CONSTANT)
        cc = cv2.resize(J[int(v * s):int(v * s) + 120, int(u * s):int(u * s) + 120], (360, 360), interpolation=cv2.INTER_CUBIC)
        for i in range(0, 360, 30):
            cv2.line(cc, (i, 0), (i, 4), (0, 255, 0), 1); cv2.line(cc, (0, i), (4, i), (0, 255, 0), 1)
        cv2.drawMarker(cc, (180, 180), (0, 0, 255), cv2.MARKER_CROSS, 20, 1)
        cv2.putText(cc, f"#{len(tiles)} {pt[-2:]} {usable[k].stem[-22:]} {a:.0f}d", (2, 352), 0, 0.42, (0, 255, 255), 1)
        tiles.append(cc); meta.append((pt, str(usable[k]), float(u), float(v), s))
while len(tiles) % 6: tiles.append(np.zeros_like(tiles[0]))
for i in range(0, len(tiles), 36):
    cv2.imwrite(str(G / f"p05/p4748_{i // 36}.jpg"), np.vstack([np.hstack(tiles[j:j + 6]) for j in range(i, min(i + 36, len(tiles)), 6)]))
json.dump(meta, open(G / "p05/p4748_meta.json", "w"))
print(len(meta))
