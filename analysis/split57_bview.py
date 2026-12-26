import ntpath, numpy as np, cv2
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
A = np.array([41.113, 8.359, 16.943]); Bp = np.array([37.505, 8.37, 16.893])
def proj(key, X):
    R, t, (f, cx, cy, kk) = seed[key]; q = R @ X + t; a, b = q[0] / q[2], q[1] / q[2]; d = 1 + kk * (a * a + b * b)
    return f * a * d + cx, f * b * d + cy
asg = np.load(f"{S}/split57_assign.npy", allow_pickle=True)
picked, tiles = set(), []
for path, u, v, lab in asg:
    key = ntpath.basename(path).casefold(); s_ = src(key)
    if lab != "B" or key not in seed or s_ in picked: continue
    picked.add(s_)
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    pa, pb = proj(key, A), proj(key, Bp)
    span = max(abs(pa[0] - pb[0]), 60); h = int(span * 1.1)
    cu = (pa[0] + pb[0]) / 2; cv_ = (pa[1] + pb[1]) / 2
    x0, y0 = int(max(cu - h, 0)), int(max(cv_ - h * 0.7, 0)); x1, y1 = int(min(cu + h, img.shape[1])), int(min(cv_ + h * 0.7, img.shape[0]))
    c = img[y0:y1, x0:x1].copy(); sc_ = 600 / c.shape[1]; c = cv2.resize(c, None, fx=sc_, fy=sc_, interpolation=cv2.INTER_CUBIC)
    for (x, y), col, t in ((pa, (0, 255, 0), "57 A"), (pb, (0, 0, 255), "B"), ((u, v), (255, 0, 255), "")):
        p = (int((x - x0) * sc_), int((y - y0) * sc_)); cv2.circle(c, p, 9, col, 2); cv2.putText(c, t, (p[0] + 8, p[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    cv2.putText(c, key[:34], (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    tiles.append(cv2.copyMakeBorder(c, 0, max(0, 420 - c.shape[0]), 0, 0, cv2.BORDER_CONSTANT)[:420])
    if len(tiles) == 6: break
rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles) - len(tiles) % 2, 2)]
cv2.imwrite(f"{S}/split57_B.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(len(tiles))
