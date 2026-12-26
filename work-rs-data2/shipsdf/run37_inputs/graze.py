"""photos that look along the hull side at the side doors: graze.py <out.jpg> <port|stbd> [least degrees off square]; the crop holds the box x 44-58, z 9.5-16.5 with run 36's outline points drawn as small dots"""
import sys, re, numpy as np, cv2
sys.path[:0] = ["analysis", "."]; import tools_ship_points as SP
side = 1 if sys.argv[2] == "port" else -1; lo = float(sys.argv[3]) if len(sys.argv) > 3 else 62; hi = float(sys.argv[4]) if len(sys.argv) > 4 else 84
C = SP.cameras(); Q = np.array([[x, side * 8.72, z] for x in (45, 51, 57) for z in (10, 13, 16)]); c0 = np.array([51., side * 8.72, 13.]); L = []
for c in C:
    o = -c["R"].T @ c["t"]; v = o - c0; dist = np.linalg.norm(v); a = np.degrees(np.arccos(np.clip(v[1] * side / dist, -1, 1)))
    if not lo < a < hi or abs(v[2]) / dist > .5: continue
    p = (c["R"] @ Q.T).T + c["t"]
    if p[:, 2].min() < 1: continue
    uv = np.c_[c["fx"] * p[:, 0] / p[:, 2] + c["cx"], c["fy"] * p[:, 1] / p[:, 2] + c["cy"]]; inn = ((uv > 0) & (uv < [c["w"], c["h"]])).all(1)
    if inn.sum() < 7: continue
    L.append((c["fx"] / dist, a, c, uv, "ahead" if v[0] > 0 else "astern"))
L.sort(key=lambda r: -r[0]); seen, pick = set(), []
for r in L:
    s = (re.sub(r"_\d+\.jpg$", "", r[2]["name"]), r[4])
    if s in seen: continue
    seen.add(s); pick.append(r)
pick = pick[:8]; tiles = []
for pm, a, c, uv, wh in pick:
    im = cv2.imread(str(SP.BA / "dense/images" / c["name"])); x0, y0 = np.maximum(uv.min(0) - 60, 0).astype(int); x1, y1 = (uv.max(0) + 60).astype(int); im = im[y0:y1, x0:x1]; s = min(820 / im.shape[1], 560 / im.shape[0]); im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC); t = np.full((580, 830, 3), 255, np.uint8); t[:im.shape[0], :im.shape[1]] = im
    cv2.putText(t, f"{c['name']} {pm:.0f} px/m, {a:.0f} deg off square, from {wh}", (6, 574), 0, .45, (0, 0, 200), 1, cv2.LINE_AA); tiles.append(t); print(c["name"], round(pm), round(a), wh)
while len(tiles) % 2: tiles.append(np.full((580, 830, 3), 255, np.uint8))
cv2.imwrite(sys.argv[1], np.concatenate([np.concatenate(tiles[i:i + 2], 1) for i in range(0, len(tiles), 2)], 0), [1, 88])
