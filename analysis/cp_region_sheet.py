"""Best photos of a region (BA box) with the existing control points drawn in: to choose new control points.
usage: cp_region_sheet.py <out.jpg> x0,x1,y0,y1,z0,z1 [--n 6] [--run run14]"""
import sys, csv, argparse, numpy as np, torch, cv2
from pathlib import Path
import tools_shipsdf as T
from tools_sil_eval import read_cameras
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("box"); ap.add_argument("--n", type=int, default=6)
ap.add_argument("--run", default="run14"); ap.add_argument("--w", type=int, default=760); ap.add_argument("--exclude", default="")
o = ap.parse_args()
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.12)
BA = "work-rs-data2/control-mesh-ba12"
x0, x1, y0, y1, z0, z1 = map(float, o.box.split(","))
corners = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]); cen = corners.mean(0)
pts = {r["point"].split()[-1]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f"{BA}/ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
ck = torch.load(f"work-rs-data2/shipsdf/{o.run}/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
excl = set(x for x in o.exclude.split(",") if x)
cams = [c for c in read_cameras(BA) if (Path(BA) / "images" / c["name"]).exists() and not any(c["name"].startswith(e) for e in excl)]
def proj(c, X):
    Xc = X @ c["R"].T + c["t"]
    return np.c_[c["fx"] * Xc[:, 0] / Xc[:, 2] + c["cx"], c["fy"] * Xc[:, 1] / Xc[:, 2] + c["cy"]], Xc[:, 2]
# visibility of sample points in the box face nearest each camera: march from the camera to the point through the model
grid = np.stack(np.meshgrid(np.linspace(x0, x1, 5), np.linspace(y0, y1, 3), np.linspace(z0, z1, 3), indexing="ij"), -1).reshape(-1, 3)
score = []
for c in cams:
    uv, z = proj(c, corners)
    if (z <= 0.5).any():
        score.append(-1); continue
    lo_, hi_ = uv.min(0), uv.max(0)
    inside = (lo_[0] > -0.15 * c["w"]) & (hi_[0] < 1.15 * c["w"]) & (lo_[1] > -0.15 * c["h"]) & (hi_[1] < 1.15 * c["h"])
    if not inside:
        score.append(-1); continue
    C = -c["R"].T @ c["t"]
    with torch.no_grad():
        P = torch.tensor(grid, dtype=torch.float32, device=dev); Cc = torch.tensor(C, dtype=torch.float32, device=dev)
        L = (P - Cc).norm(dim=-1); d = (P - Cc) / L[:, None]
        ts = torch.arange(0.0, 1.0, 0.004, device=dev)
        Q = Cc + d[:, None] * (L[:, None, None] * ts[None, :, None]) * 1.0
        s = (m.sdf((Q.reshape(-1, 3) - T.CENTER.to(dev)) / T.SCALE) * T.SCALE).view(len(P), -1)
        near_end = (L[:, None] * (1 - ts[None])) < 1.2                     # ignore the last 1.2 m (the region's own surface)
        blocked = ((s < -0.05) & ~near_end).any(1)
    vis = float((~blocked).float().mean())
    area = (hi_ - lo_).prod() / (c["w"] * c["h"])
    score.append(vis * min(area, 1.0) if vis > 0.3 else -1)
score = np.array(score); order = np.argsort(-score)
chosen, dirs = [], []
for i in order:
    if score[i] <= 0 or len(chosen) >= o.n:
        break
    c = cams[i]; C = -c["R"].T @ c["t"]; v = (cen - C) / np.linalg.norm(cen - C)
    if any(v @ d_ > np.cos(np.radians(12)) for d_ in dirs):                 # different viewing directions
        continue
    chosen.append(i); dirs.append(v)
tiles = []
for i in chosen:
    c = cams[i]
    img = cv2.imread(str(Path(BA) / "images" / c["name"]))
    uv, _ = proj(c, corners)
    a = np.clip(uv.min(0) - 40, 0, [c["w"] - 1, c["h"] - 1]).astype(int); b = np.clip(uv.max(0) + 40, 0, [c["w"] - 1, c["h"] - 1]).astype(int)
    crop = img[a[1]:b[1], a[0]:b[0]]
    s_ = o.w / max(1, crop.shape[1]); crop = cv2.resize(crop, (o.w, max(1, int(crop.shape[0] * s_))), interpolation=cv2.INTER_AREA)
    for k, X in pts.items():
        p, z = proj(c, X[None]); p = (p[0] - a) * s_
        if z[0] > 0 and 0 <= p[0] < crop.shape[1] and 0 <= p[1] < crop.shape[0]:
            cv2.circle(crop, tuple(int(t) for t in p), 6, (0, 255, 0), 2)
            cv2.putText(crop, k, (int(p[0]) + 7, int(p[1]) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(crop, k, (int(p[0]) + 7, int(p[1]) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
    cv2.rectangle(crop, (0, 0), (o.w, 22), (255, 255, 255), -1)
    cv2.putText(crop, f"{c['name']}  crop x{a[0]}-{b[0]} y{a[1]}-{b[1]} scale {s_:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 160), 1)
    tiles.append(crop)
    print(f"{c['name']}: score {score[i]:.3f}, crop x {a[0]}-{b[0]} y {a[1]}-{b[1]}, scale {s_:.3f}")
H = max(t.shape[0] for t in tiles)
rows = [np.concatenate([np.pad(t, ((0, H - t.shape[0]), (0, 0), (0, 0)), constant_values=255) for t in tiles[k:k + 2]] + ([np.full((H, o.w, 3), 255, np.uint8)] if len(tiles[k:k + 2]) == 1 else []), 1) for k in range(0, len(tiles), 2)]
cv2.imwrite(o.out, np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85]); print("wrote", o.out)
