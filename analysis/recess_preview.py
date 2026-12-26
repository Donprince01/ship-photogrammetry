"""Project the recess outlines (on the fitted wall) into photos to check them. usage: recess_preview.py recess.json out.jpg name:photo ..."""
import sys, json, numpy as np, cv2
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
sys.path.insert(0, "work-rs-data2/points_tool"); import points_tool as PT
sys.argv_save = sys.argv
import importlib.util
src = open("work-rs-data2/shipsdf/recess/build_recess.py", encoding="utf-8").read()
ns = {"np": np}; exec("def rounded_outline" + src.split("def rounded_outline")[1].split("def sd2")[0], ns)
ro = ns["rounded_outline"]
J = json.load(open(sys.argv[1])); R_ = {d["name"]: d for d in J["recesses"]}
photos, _ = PT.catalog()
tiles = []
for a in sys.argv[3:]:
    nm, ph = a.split(":", 1); d = R_[nm]; key = ph.casefold()
    c = np.array(d["wall_fit"]["coef"])
    feats = (lambda q: np.c_[np.ones(len(q)), q]) if len(c) == 3 else (lambda q: np.c_[np.ones(len(q)), q, q[:, 0] ** 2, q[:, 0] * q[:, 1], q[:, 1] ** 2])
    R, t, (f, cx, cy, kk) = seed[key]
    def proj(X):
        q = X @ R.T + t; a_, b_ = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]; dd = 1 + kk * (a_ * a_ + b_ * b_); return np.c_[f * a_ * dd + cx, f * b_ * dd + cy]
    B = cv2.imdecode(np.fromfile(str(photos[key].path), np.uint8), cv2.IMREAD_COLOR)
    lines = []
    for poly, col in [(ro(d), (0, 255, 255))] + ([(ro(d["zone"]), (255, 255, 0))] if d.get("zone") else []):
        P = np.c_[poly[:, 0], d["side"] * (feats(poly) @ c), poly[:, 1]]; lines.append((proj(P), col))
        if col == (0, 255, 255):    # the back of the cut (depth) too, thin
            Pb = np.c_[poly[:, 0], d["side"] * (feats(poly) @ c - d["depth"]), poly[:, 1]]; lines.append((proj(Pb), (0, 140, 255)))
    allp = np.vstack([l[0] for l in lines]); x0, y0 = allp.min(0) - 25; x1, y1 = allp.max(0) + 25
    x0, y0 = int(max(0, x0)), int(max(0, y0)); x1, y1 = int(min(B.shape[1], x1)), int(min(B.shape[0], y1))
    sc = 420 / max(1, (x1 - x0)); crop = cv2.resize(B[y0:y1, x0:x1], (int((x1 - x0) * sc), int((y1 - y0) * sc)), interpolation=cv2.INTER_CUBIC)
    clean = crop.copy()
    for uv, col in lines:
        pts = ((uv - [x0, y0]) * sc).astype(np.int32); cv2.polylines(crop, [pts], True, col, 1 if col == (0, 140, 255) else 2, cv2.LINE_AA)
    cv2.putText(crop, f"{nm}  {ph[:36]}", (3, 13), 0, 0.4, (0, 255, 255), 1)
    tile = np.hstack([clean, crop]); tiles.append(tile)
w = max(t_.shape[1] for t_ in tiles); tiles = [cv2.copyMakeBorder(t_, 0, 4, 0, w - t_.shape[1], cv2.BORDER_CONSTANT) for t_ in tiles]
cv2.imwrite(sys.argv[2], np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(sys.argv[2])
