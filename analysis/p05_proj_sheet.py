import collections, re, sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, r"C:\Projects\Turva-Photogrammetry")
import tools_cp_crossref as X_, tools_save_analyse as T
from tools_gcp_from_hull import read_cam

G = T.G.resolve(); out = G / "t4_out"
t = (G / "t4_copy.rsproj").read_text(encoding="utf-8")
files = [(G / f.replace("\\", "/")).resolve() for f in re.findall(r'<input [^>]*?fileName="([^"]*)"', t)]
names = collections.Counter(f.name for f in files)
usable = {f.as_posix().lower(): f for f in files if names[f.name] == 1 or "/input/" in f.as_posix()}
cams = {}
for x in (out / "cams").rglob("*.xmp"):
    c = read_cam(x); k = (X_.W / x.relative_to(out / "cams")).with_suffix(".jpg").as_posix().lower()
    if c and k in usable: cams[k] = c
clk = collections.defaultdict(set)
for l in open(G / "p05/cp_p05.csv", encoding="utf-8"):
    p = [q.strip() for q in l.split(",")]
    clk[p[1]].add(Path(p[0]).resolve().as_posix().lower())
X5 = np.array([-8.47, -18.5, 12.0]); X0 = np.array([9.17, -18.09, 11.46])
for pt, X, n in [("point 5", X5, X5 - X0), ("point 0", X0, X0 - X5)]:
    n = n / np.linalg.norm(n); tiles = []
    for k, c in sorted(cams.items()):
        if k in clk[pt]: continue
        d = (c["C"] - X) / np.linalg.norm(c["C"] - X); a = np.degrees(np.arccos(d @ n))
        if a > 60 or (c["R"] @ (X - c["C"]))[2] <= 0: continue
        I = X_.Img.get(usable[k])[0]; h, w = I.shape[:2]
        (u, v), _ = X_.proj(c, X_.K_of(c, w, h), X)
        s = 1920 / w
        J = cv2.copyMakeBorder(cv2.resize(I, None, fx=s, fy=s), 120, 120, 120, 120, cv2.BORDER_CONSTANT)
        if not (0 <= u * s < 1920 and 0 <= v * s < h * s): continue
        tl = J[int(v * s):int(v * s) + 240, int(u * s):int(u * s) + 240].copy()
        cv2.drawMarker(tl, (120, 120), (0, 0, 255), cv2.MARKER_CROSS, 16, 1)
        cv2.putText(tl, f"{usable[k].stem[-24:]} {a:.0f}d", (2, 232), 0, 0.38, (0, 255, 255), 1)
        tiles.append(tl)
    while len(tiles) % 8: tiles.append(np.zeros((240, 240, 3), np.uint8))
    for i in range(0, len(tiles), 48):
        cv2.imwrite(str(G / f"p05/open_{pt.replace(' ', '_')}_{i // 48}.jpg"),
                    np.vstack([np.hstack(tiles[j:j + 8]) for j in range(i, min(i + 48, len(tiles)), 8)]))
    print(pt, len(tiles))
