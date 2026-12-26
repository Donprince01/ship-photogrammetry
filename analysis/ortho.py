"""ortho.py <out.jpg> z0 x0,x1,y0,y1 res photo,photo,... [--mark "x,y;x,y"]: warp photos onto the plane z = z0
(top view, x to the right, y up = port), one panel per photo; grid every metre, labels every 2 m."""
import sys, json, numpy as np, cv2
sys.path.insert(0, ".")
from pathlib import Path
from tools_sil_eval import read_cameras
BA = Path("work-rs-data2/control-mesh-ba12")
args = sys.argv[1:]
mark = []
if "--mark" in args:
    i = args.index("--mark"); mark = [tuple(map(float, p.split(","))) for p in args[i + 1].split(";") if p]; del args[i:i + 2]
out, z0 = args[0], float(args[1]); x0, x1, y0, y1 = map(float, args[2].split(",")); res = float(args[3]); names = args[4].split(",")
ov = json.load(open("work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json", encoding="utf-8"))
cams = {c["name"]: c for c in read_cameras(BA)}
for n, e in ov.items():
    if n in cams:
        cams[n].update(R=np.array(e["R"]), t=np.array(e["t"]), fx=e["fx"], fy=e["fy"], cx=e["cx"], cy=e["cy"])
W, H = int((x1 - x0) / res), int((y1 - y0) / res)
xs = x0 + (np.arange(W) + 0.5) * res; ys = y1 - (np.arange(H) + 0.5) * res
X, Y = np.meshgrid(xs, ys)
P = np.stack([X, Y, np.full_like(X, z0)], -1).reshape(-1, 3)
panels = []
for nm in names:
    hits = [k for k in cams if k.casefold().startswith(nm.casefold())]
    if not hits:
        print("no camera", nm); continue
    c = cams[hits[0]]
    img = cv2.imread(str(BA / "realityscan/input" / c["name"]))
    q = (c["R"] @ P.T).T + c["t"]
    u = (c["fx"] * q[:, 0] / q[:, 2] + c["cx"]).astype(np.float32).reshape(H, W)
    v = (c["fy"] * q[:, 1] / q[:, 2] + c["cy"]).astype(np.float32).reshape(H, W)
    pan = cv2.remap(img, u, v, cv2.INTER_LINEAR, borderValue=(40, 40, 40))
    for gx in range(int(np.ceil(x0)), int(x1) + 1):
        px = int((gx - x0) / res); cv2.line(pan, (px, 0), (px, H), (0, 255, 255) if gx % 2 == 0 else (0, 150, 150), 1)
        if gx % 2 == 0: cv2.putText(pan, str(gx), (px + 2, H - 4), 0, 0.45, (0, 255, 255), 1)
    for gy in range(int(np.ceil(y0)), int(y1) + 1):
        py = int((y1 - gy) / res); cv2.line(pan, (0, py), (W, py), (0, 255, 255) if gy % 2 == 0 else (0, 150, 150), 1)
        if gy % 2 == 0: cv2.putText(pan, str(gy), (2, py - 2), 0, 0.45, (0, 255, 255), 1)
    for mx, my in mark:
        cv2.circle(pan, (int((mx - x0) / res), int((y1 - my) / res)), 6, (0, 0, 255), 2)
    cc = -c["R"].T @ c["t"]
    cv2.putText(pan, f"{c['name'][:34]} z={z0} cam({cc[0]:.0f},{cc[1]:.0f},{cc[2]:.0f})", (4, 16), 0, 0.5, (0, 255, 0), 1)
    panels.append(pan)
cols = 2
rows = [np.hstack(panels[i:i + cols] + [np.zeros_like(panels[0])] * (cols - len(panels[i:i + cols]))) for i in range(0, len(panels), cols)]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out)
