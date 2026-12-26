"""Shaded renders of several runs' meshes from a photo's own (seed) camera, next to the photo crop, for recess checks.
usage: render_recess.py out_prefix runs(comma) region=name:x0,x1,y0,y1,z0,z1:photo1;photo2 ..."""
import csv, ntpath, sys, numpy as np, torch, cv2
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
import tools_sil_eval as E
sys.path.insert(0, "work-rs-data2/points_tool"); import points_tool as PT
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
out, runs = sys.argv[1], sys.argv[2].split(",")
regions = []
for a in sys.argv[3:]:
    nm, box, phs = a.split(":"); regions.append((nm, [float(v) for v in box.split(",")], phs.split(";")))
photos, _ = PT.catalog()
def imread(p): return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
def crop_box(key, box, W, H):
    R, t, (f, cx, cy, kk) = seed[key]
    C = np.array([[x, y, z] for x in box[:2] for y in box[2:4] for z in box[4:]])
    q = C @ R.T + t; a, b = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]; d = 1 + kk * (a * a + b * b)
    u, v = f * a * d + cx, f * b * d + cy
    return int(max(0, u.min())), int(max(0, v.min())), int(min(W, u.max())), int(min(H, v.max()))
def render(Sp, key, cb, scale):
    R, t, (f, cx, cy, kk) = seed[key]; x0, y0, x1, y1 = cb
    Wr, Hr = int((x1 - x0) * scale), int((y1 - y0) * scale)
    Rt, tt = torch.tensor(R, dtype=torch.float32, device=dev), torch.tensor(t, dtype=torch.float32, device=dev)
    q = Sp @ Rt.T + tt; z = q[:, 2]; ok = z > 1
    a, b = q[:, 0] / z, q[:, 1] / z; d = 1 + kk * (a * a + b * b)
    u, v = ((f * a * d + cx) - x0) * scale, ((f * b * d + cy) - y0) * scale
    iu, iv = u.floor().long(), v.floor().long(); ok &= (iu >= 0) & (iu < Wr) & (iv >= 0) & (iv < Hr)
    idx = (iv * Wr + iu)[ok]; zz = z[ok]
    dep = torch.full((Hr * Wr,), float("inf"), device=dev).scatter_reduce(0, idx, zz, reduce="amin").reshape(Hr, Wr).cpu().numpy()
    # fill 1-px holes, then normals from the depth map
    m = np.isfinite(dep); d2 = np.where(m, dep, 0).astype(np.float32)
    k = np.ones((3, 3), np.float32); num = cv2.filter2D(d2, -1, k); den = cv2.filter2D(m.astype(np.float32), -1, k)
    dep = np.where(m, dep, np.where(den > 3, num / np.maximum(den, 1), np.inf))
    m = np.isfinite(dep); D = np.where(m, dep, 0)
    uu, vv = np.meshgrid((np.arange(Wr) + 0.5) / scale + x0, (np.arange(Hr) + 0.5) / scale + y0)
    X = np.stack([(uu - cx) / f * D, (vv - cy) / f * D, D], -1)
    gx = np.zeros_like(X); gy = np.zeros_like(X); gx[:, 1:-1] = X[:, 2:] - X[:, :-2]; gy[1:-1] = X[2:] - X[:-2]
    n = np.cross(gx, gy); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    up = R @ np.array([0, 0, 1.0]); L = -np.array([0, 0, 1.0]) * 0.8 + up * 0.6; L /= np.linalg.norm(L)
    sh = 0.2 + 0.8 * np.abs(n @ L)
    img = (np.clip(sh, 0, 1) * 235).astype(np.uint8); img[~m] = 30
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
allbox = np.array([r[1] for r in regions])
meshes = {}
for run in runs:
    V, F = E.read_obj(f"work-rs-data2/shipsdf/{run}/sdf_final.obj", False)
    c = V[F].mean(1); per = []
    for nm, box, _ in regions:
        sel = (c[:, 0] > box[0] - 1) & (c[:, 0] < box[1] + 1) & (c[:, 1] > box[2] - 1) & (c[:, 1] < box[3] + 1) & (c[:, 2] > box[4] - 1) & (c[:, 2] < box[5] + 1)
        per.append(E.surface_samples(V, F[sel], 3_000_000, dev) if sel.sum() else None)
    meshes[run] = per; print("loaded", run, flush=True)
for ri, (nm, box, phs) in enumerate(regions):
    rows = []
    for ph in phs:
        key = ph.casefold()
        if key not in seed or key not in photos: print("no camera/photo for", ph); continue
        B = imread(str(photos[key].path)); H, W = B.shape[:2]
        cb = crop_box(key, box, W, H); scale = min(4.0, 330 / max(1, cb[2] - cb[0]))
        tiles = [cv2.resize(B[cb[1]:cb[3], cb[0]:cb[2]], (int((cb[2] - cb[0]) * scale), int((cb[3] - cb[1]) * scale)), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)]
        cv2.putText(tiles[0], ph[:40], (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
        for run in runs:
            Sp = meshes[run][ri]
            t_ = render(Sp, key, cb, scale) if Sp is not None else np.zeros_like(tiles[0])
            t_ = cv2.resize(t_, (tiles[0].shape[1], tiles[0].shape[0])); cv2.putText(t_, run, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1); tiles.append(t_)
        rows.append(np.hstack(tiles))
    if rows:
        wmax = max(r.shape[1] for r in rows); rows = [cv2.copyMakeBorder(r, 0, 4, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
        cv2.imwrite(f"{out}_{nm}.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print("wrote", f"{out}_{nm}.jpg")
