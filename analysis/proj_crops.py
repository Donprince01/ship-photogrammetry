"""Crops of photos around the projection of a 3D point (BA12 frame), with the mask outline.
usage: proj_crops.py out.jpg x,y,z half photo..."""
import sys, numpy as np, cv2
import tools_auto_points as A
from tools_sil_eval import read_cameras
out, X, half = sys.argv[1], np.array(list(map(float, sys.argv[2].split(",")))), int(sys.argv[3])
cams = A.Cams(read_cameras(A.BA))
tiles = []
for name in sys.argv[4:]:
    if name not in cams.name:
        print("not in BA12", name); continue
    i = cams.name.index(name)
    uv, z = cams.project(i, X[None]); u, v = uv[0]
    img = cv2.imdecode(np.fromfile(str(A.BA / "dense/images" / name), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        print("no image", name); continue
    import glob
    mk = glob.glob(f"work-rs-data2/by_angle/*/{name}.mask.png")
    if mk:
        m = cv2.imread(mk[0], 0)
        if m is not None and m.shape[:2] == img.shape[:2]:
            cs, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, (0, 200, 255), 1)
    H, W = img.shape[:2]
    x0, y0 = int(max(0, min(W - 2 * half, u - half))), int(max(0, min(H - 2 * half, v - half)))
    c = img[y0:y0 + 2 * half, x0:x0 + 2 * half].copy()
    cv2.circle(c, (int(u - x0), int(v - y0)), 6, (0, 0, 255), 2)
    c = cv2.resize(c, (400, 400)); cv2.putText(c, name[:30], (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    tiles.append(c); print(name, "uv", round(u), round(v), "depth", round(float(z[0]), 1))
rows = [np.hstack(tiles[k:k + 3] + [np.zeros_like(tiles[0])] * (3 - len(tiles[k:k + 3]))) for k in range(0, len(tiles), 3)]
cv2.imwrite(out, np.vstack(rows)); print("wrote", out)
