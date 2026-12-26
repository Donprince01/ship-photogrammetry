import sys, ntpath, numpy as np, cv2
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
A = np.array([41.113, 8.359, 16.943]); Bp = np.array([37.505, 8.37, 16.893])
def proj(key, X):
    R, t, (f, cx, cy, kk) = seed[key]; q = R @ X + t; a, b = q[0] / q[2], q[1] / q[2]; d = 1 + kk * (a * a + b * b)
    return f * a * d + cx, f * b * d + cy
asg = np.load(f"{S}/split57_assign.npy", allow_pickle=True)
def crop(path, pts, half=None):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    us = [p[0] for p, _, _ in pts]; vs = [p[1] for p, _, _ in pts]
    cu, cv_ = np.mean(us), np.mean(vs)
    h = half or max(120, int(0.9 * (max(us) - min(us))) + 80)
    x0, y0 = int(max(cu - h, 0)), int(max(cv_ - h * 0.75, 0)); x1, y1 = int(min(cu + h, img.shape[1])), int(min(cv_ + h * 0.75, img.shape[0]))
    c = img[y0:y1, x0:x1].copy(); s = 420 / max(c.shape[1], 1); c = cv2.resize(c, None, fx=s, fy=s)
    for (u, v), col, txt in pts:
        p = (int((u - x0) * s), int((v - y0) * s)); cv2.drawMarker(c, p, col, cv2.MARKER_CROSS, 22, 2)
        cv2.putText(c, txt, (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    return cv2.copyMakeBorder(c, 0, max(0, 330 - c.shape[0]), 0, 0, cv2.BORDER_CONSTANT)[:330]
tiles, labels = [], []
# references: solved photos with one click each of A and B
ref = {}
for path, u, v, lab in asg:
    key = ntpath.basename(path).casefold()
    if lab in ("A", "B") and key in seed and key.startswith(("2wvuv9ymxco", "kzpvxwsr3ra", "c-kt0ka8kuw")) and lab not in ref.get(key[:11], {}):
        ref.setdefault(key[:11], {})[lab] = (path, key, u, v)
for src_, d in list(ref.items())[:3]:
    for lab, (path, key, u, v) in d.items():
        pts = [(proj(key, A), (0, 255, 0), "A"), (proj(key, Bp), (0, 0, 255), "B"), ((u, v), (255, 0, 255), "click")]
        tiles.append(crop(path, pts)); labels.append(f"{key[:26]} click={lab}")
for path, u, v, lab in asg:
    if lab not in ("no camera", "unclear"): continue
    key = ntpath.basename(path).casefold()
    tiles.append(crop(path, [((u, v), (255, 0, 255), "click")], half=260)); labels.append(f"{key[:30]} ?")
for t_, l in zip(tiles, labels): cv2.putText(t_, l, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
rows = [np.hstack(tiles[i:i + 3] + [np.zeros_like(tiles[0])] * (3 - len(tiles[i:i + 3]))) for i in range(0, len(tiles), 3)]
cv2.imwrite(f"{S}/split57_sheet.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(len(tiles), "tiles")
