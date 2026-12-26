"""2x zoom pairs: [closest original click of the same shot | new click] for every new click of a point."""
import re, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, r"C:\Projects\Turva-Photogrammetry")
from tools_auto_cp import imread_u

G = Path(r"C:\Projects\Turva-Photogrammetry\work-rs-data2\gcp_curate3")
pt = f"point {sys.argv[1]}"
log = (G / "p05/cp_p05.csv.log").read_text(encoding="utf-8").splitlines()
new = {l.split("+ ")[1].split(" (")[0].lower() for l in log if l.startswith(pt + ": +")}
rows = [[q.strip() for q in l.split(",")] for l in open(G / "p05/cp_p05.csv", encoding="utf-8") if l.strip()]
rows = [r for r in rows if r[1] == pt]
old = [r for r in rows if Path(r[0]).name.lower() not in new]
nw = [r for r in rows if Path(r[0]).name.lower() in new]


def crop(r):
    I = imread_u(r[0]); s = 1920 / I.shape[1]
    I = cv2.resize(I, None, fx=s, fy=s)
    u, v = float(r[2]) * s, float(r[3]) * s
    J = cv2.copyMakeBorder(I, 60, 60, 60, 60, cv2.BORDER_CONSTANT)
    c = cv2.resize(J[int(v):int(v) + 120, int(u):int(u) + 120], (240, 240), interpolation=cv2.INTER_CUBIC)
    cv2.line(c, (120, 108), (120, 116), (0, 0, 255), 1); cv2.line(c, (120, 124), (120, 132), (0, 0, 255), 1)
    cv2.line(c, (108, 120), (116, 120), (0, 0, 255), 1); cv2.line(c, (124, 120), (132, 120), (0, 0, 255), 1)
    cv2.putText(c, Path(r[0]).stem[-24:], (2, 234), 0, 0.38, (0, 255, 255), 1)
    return c


def shot_idx(p):
    m = re.match(r"(.+)_(\d{4})$", Path(p).stem)
    return (m.group(1), int(m.group(2))) if m else (Path(p).stem, 0)


pairs = []
for r in nw:
    sh, i = shot_idx(r[0])
    same = [o for o in old if shot_idx(o[0])[0] == sh]
    ref = min(same, key=lambda o: abs(shot_idx(o[0])[1] - i)) if same else None
    a = crop(ref) if ref else np.zeros((240, 240, 3), np.uint8)
    pairs.append(np.hstack([a, np.full((240, 4, 3), 255, np.uint8), crop(r)]))
while len(pairs) % 4: pairs.append(np.zeros_like(pairs[0]))
for k in range(0, len(pairs), 24):
    ch = pairs[k:k + 24]
    cv2.imwrite(str(G / f"p05/pairs_{pt.replace(' ', '_')}_{k // 24}.jpg"),
                np.vstack([np.hstack(ch[j:j + 4]) for j in range(0, len(ch), 4)]))
print(len(nw), "new")
