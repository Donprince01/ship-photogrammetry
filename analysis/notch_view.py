"""Local mesh (small box, GPU-light) of a run with and without the recess cut, rendered from photo cameras.
usage: preview_carve.py run carve.npz out_prefix box(x0,x1,y0,y1,z0,z1) step photo1 photo2 ..."""
import sys, numpy as np, torch, cv2
torch.cuda.set_per_process_memory_fraction(0.08)
import tools_shipsdf as T
import tools_shipsdf_carve as TC
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
sys.path.insert(0, "work-rs-data2/points_tool"); import points_tool as PT
import tools_sil_eval as E
run, cpath, outp = sys.argv[1], sys.argv[2], sys.argv[3]; box = [float(v) for v in sys.argv[4].split(",")]; step = float(sys.argv[5])
dev = T.DEV
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", map_location=dev, weights_only=False)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
z = np.load(cpath)
TC.CARVE = [(torch.as_tensor(np.asarray(z[f"grid_{i}"], dtype=np.float32), device=dev).permute(2, 1, 0).contiguous(),
             torch.as_tensor(np.asarray(z[f"org_{i}"], dtype=np.float32), device=dev), float(z[f"step_{i}"])) for i in range(int(z["n"]))]
lo, hi = [box[0], -max(abs(box[2]), abs(box[3])), box[4]], [box[1], max(abs(box[2]), abs(box[3])), box[5]]
TC.BOX_LO = [lo[0], 0.0, lo[2]]
meshes = {}
with torch.no_grad():
    T.fill_voids = TC._fill_voids
    meshes["before"] = T.extract(m, lo, hi, step, chunk=65536, fill=True)
    T.fill_voids = TC.fill_voids_then_carve
    meshes["cut"] = T.extract(m, lo, hi, step, chunk=65536, fill=True)
for k, (V, F) in meshes.items():
    T.write_obj(f"{outp}_{k}.obj", V, F); print(k, len(V), "vertices")
photos, _ = PT.catalog()
rows = []
for ph in sys.argv[6:]:
    key = ph.casefold(); B = cv2.imdecode(np.fromfile(str(photos[key].path), np.uint8), cv2.IMREAD_COLOR); H, W = B.shape[:2]
    R, t, (f, cx, cy, kk) = seed[key]
    C8 = np.array([[x, y, zz] for x in box[:2] for y in box[2:4] for zz in box[4:]]); q = C8 @ R.T + t
    a, b = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]; d = 1 + kk * (a * a + b * b); u, v = f * a * d + cx, f * b * d + cy
    x0, y0, x1, y1 = int(max(0, u.min())), int(max(0, v.min())), int(min(W, u.max())), int(min(H, v.max()))
    sc = min(4.0, 560 / max(1, x1 - x0)); Wr, Hr = int((x1 - x0) * sc), int((y1 - y0) * sc)
    tiles = [cv2.resize(B[y0:y1, x0:x1], (Wr, Hr), interpolation=cv2.INTER_CUBIC)]
    for k, (V, F) in meshes.items():
        Sp = E.surface_samples(V, F, 3_000_000, dev)
        Rt, tt = torch.tensor(R, dtype=torch.float32, device=dev), torch.tensor(t, dtype=torch.float32, device=dev)
        qq = Sp @ Rt.T + tt; zz = qq[:, 2]; ok = zz > 1; aa, bb = qq[:, 0] / zz, qq[:, 1] / zz; dd = 1 + kk * (aa * aa + bb * bb)
        uu, vv = ((f * aa * dd + cx) - x0) * sc, ((f * bb * dd + cy) - y0) * sc
        iu, iv = uu.floor().long(), vv.floor().long(); ok &= (iu >= 0) & (iu < Wr) & (iv >= 0) & (iv < Hr)
        dep = torch.full((Hr * Wr,), float("inf"), device=dev).scatter_reduce(0, (iv * Wr + iu)[ok], zz[ok], reduce="amin").reshape(Hr, Wr).cpu().numpy()
        msk = np.isfinite(dep); D = np.where(msk, dep, 0).astype(np.float32)
        k3 = np.ones((3, 3), np.float32); num = cv2.filter2D(D, -1, k3); den = cv2.filter2D(msk.astype(np.float32), -1, k3)
        D = np.where(msk, D, np.where(den > 3, num / np.maximum(den, 1), 0)); msk = D > 0
        uu_, vv_ = np.meshgrid((np.arange(Wr) + 0.5) / sc + x0, (np.arange(Hr) + 0.5) / sc + y0)
        X = np.stack([(uu_ - cx) / f * D, (vv_ - cy) / f * D, D], -1)
        gx = np.zeros_like(X); gy = np.zeros_like(X); gx[:, 1:-1] = X[:, 2:] - X[:, :-2]; gy[1:-1] = X[2:] - X[:-2]
        n = np.cross(gx, gy); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        up = R @ np.array([0, 0, 1.0]); L = -np.array([0, 0, 1.0]) * 0.8 + up * 0.6; L /= np.linalg.norm(L)
        img = (np.clip(0.2 + 0.8 * np.abs(n @ L), 0, 1) * 235).astype(np.uint8); img[~msk] = 30
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR); cv2.putText(img, f"{run} {k}", (3, 13), 0, 0.45, (0, 255, 255), 1); tiles.append(img)
    side = 1.0 if "stbd" not in outp else -1.0
    def P2(X):
        X = np.asarray(X, float); q = X @ R.T + t; a_, b_ = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]; dd_ = 1 + kk * (a_ * a_ + b_ * b_)
        return np.c_[(f * a_ * dd_ + cx - x0) * sc, (f * b_ * dd_ + cy - y0) * sc]
    wall = lambda x, z: side * (10.03794 + 0.00066 * x - 0.10461 * z)
    for xg in np.arange(np.ceil(box[0]), box[1] + 0.01, 1.0):
        zz_ = np.linspace(box[4], box[5], 40); pts = P2(np.c_[np.full(40, xg), wall(xg, zz_), zz_]).astype(np.int32)
        cv2.polylines(tiles[0], [pts], False, (0, 220, 255) if int(xg) % 2 == 0 else (0, 120, 160), 1, cv2.LINE_AA)
        if int(xg) % 2 == 0: cv2.putText(tiles[0], f"x{int(xg)}", tuple(int(v) for v in pts[-1]), 0, 0.35, (0, 255, 255), 1)
    for zg in np.arange(np.ceil(box[4]), box[5] + 0.01, 1.0):
        xx_ = np.linspace(box[0], box[1], 60); pts = P2(np.c_[xx_, wall(xx_, zg), np.full(60, zg)]).astype(np.int32)
        cv2.polylines(tiles[0], [pts], False, (255, 160, 0) if int(zg) % 2 == 0 else (150, 90, 0), 1, cv2.LINE_AA)
        if int(zg) % 2 == 0: cv2.putText(tiles[0], f"z{int(zg)}", tuple(int(v) for v in pts[0]), 0, 0.35, (255, 200, 0), 1)
    cv2.putText(tiles[0], ph[:40], (3, 13), 0, 0.4, (0, 255, 255), 1)
    rows.append(np.hstack(tiles))
w = max(r.shape[1] for r in rows); rows = [cv2.copyMakeBorder(r, 0, 4, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
cv2.imwrite(f"{outp}.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(f"{outp}.jpg")
