"""What is on the compass deck centreline near x 65 (run16/17 show a 15-19 cm ridge)? Crops of the photos that look down on
it from above, with the centreline x 62..67 and the ridge point marked (CPU only)."""
import sys, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, ".")
from tools_sil_eval import read_cameras
BA = "work-rs-data2/control-mesh-ba12"
inp = Path(BA) / "realityscan/input"
excl = set(l.strip().casefold() for l in open("work-rs-data2/cameras_wrong_user.txt", encoding="utf-8") if l.strip()) if Path("work-rs-data2/cameras_wrong_user.txt").exists() else set()
cams = read_cameras(BA)
X0 = np.array([65.0, 0.0, 23.15])
line = np.array([[x, 0.0, 23.0] for x in np.arange(61.0, 67.6, 0.5)])
cands = []
for c in cams:
    if c["name"].casefold() in excl:
        continue
    C = -c["R"].T @ c["t"]
    if C[2] < 24.5:                                     # only views from above the compass deck
        continue
    Xc = c["R"] @ X0 + c["t"]
    if Xc[2] <= 1:
        continue
    u, v = c["fx"] * Xc[0] / Xc[2] + c["cx"], c["fy"] * Xc[1] / Xc[2] + c["cy"]
    if not (60 < u < c["w"] - 60 and 60 < v < c["h"] - 60):
        continue
    mpp = Xc[2] / c["fx"]                               # metres per pixel at the point
    cands.append((mpp, c, u, v, C))
cands.sort(key=lambda t: t[0])
print(f"{len(cands)} photos see the point from above; best m/px: " + ", ".join(f"{c['name']} {m*100:.1f} cm" for m, c, *_ in cands[:10]))
tiles = []
for mpp, c, u, v, C in cands[:8]:
    p = inp / c["name"]
    img = cv2.imread(str(p))
    if img is None:
        continue
    half = int(min(220, max(80, 3.0 / mpp)))              # about +-3 m around the point
    for X in line:
        Xc = c["R"] @ X + c["t"]; uu, vv = c["fx"] * Xc[0] / Xc[2] + c["cx"], c["fy"] * Xc[1] / Xc[2] + c["cy"]
        cv2.circle(img, (int(uu), int(vv)), 2, (0, 255, 255), -1)
    cv2.circle(img, (int(u), int(v)), 9, (0, 0, 255), 2)
    x0, y0 = int(max(0, u - half)), int(max(0, v - half))
    crop = img[y0:int(v + half), x0:int(u + half)]
    crop = cv2.resize(crop, (440, 440))
    cv2.putText(crop, f"{c['name'][:34]} {mpp*100:.1f}cm/px", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1)
    tiles.append(crop)
while len(tiles) % 4:
    tiles.append(np.full((440, 440, 3), 255, np.uint8))
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
out = sys.argv[1]
cv2.imwrite(out, np.vstack(rows)); print("wrote", out)
