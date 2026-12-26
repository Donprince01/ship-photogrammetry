"""Shaded renders of OBJ meshes (BA frame) from photo cameras next to the photo crop.
usage: render_objs.py out.jpg x0,x1,y0,y1,z0,z1 photo1,photo2,.. label=mesh.obj [label=mesh.obj ...]"""
import sys, numpy as np, torch, cv2
torch.cuda.set_per_process_memory_fraction(0.12)
sys.path.insert(0, "."); import tools_sil_eval as E
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
sys.path.insert(0, "work-rs-data2/points_tool"); import points_tool as PT
out, box, phs = sys.argv[1], [float(v) for v in sys.argv[2].split(",")], sys.argv[3].split(",")
dev = "cuda"
lo = np.array([box[0], box[2], box[4]]) - 1.0; hi = np.array([box[1], box[3], box[5]]) + 1.0
meshes = []
for a in sys.argv[4:]:
    lab, p = a.split("=", 1); V, F = E.read_obj(p); V = np.asarray(V, np.float32); F = np.asarray(F)
    inb = ((V >= lo) & (V <= hi)).all(1); keep = inb[F].all(1); F = F[keep]
    u, inv = np.unique(F, return_inverse=True); V = V[u]; F = inv.reshape(-1, 3)
    meshes.append((lab, torch.tensor(V, device=dev), torch.tensor(F, device=dev, dtype=torch.long))); print(lab, len(V), "vertices in the box", flush=True)
photos, _ = PT.catalog(); rows = []
for ph in phs:
    key = ph.casefold(); B = cv2.imdecode(np.fromfile(str(photos[key].path), np.uint8), cv2.IMREAD_COLOR); H, W = B.shape[:2]
    R, t, (f, cx, cy, kk) = seed[key]
    C8 = np.array([[x, y, zz] for x in box[:2] for y in box[2:4] for zz in box[4:]]); q = C8 @ R.T + t
    a_, b_ = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]; d = 1 + kk * (a_ * a_ + b_ * b_); u, v = f * a_ * d + cx, f * b_ * d + cy
    x0, y0, x1, y1 = int(max(0, u.min())), int(max(0, v.min())), int(min(W, u.max())), int(min(H, v.max()))
    sc = min(4.0, 400 / max(1, x1 - x0)); Wr, Hr = int((x1 - x0) * sc), int((y1 - y0) * sc)
    tiles = [cv2.resize(B[y0:y1, x0:x1], (Wr, Hr), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)]
    cv2.putText(tiles[0], ph[:44], (3, 13), 0, 0.4, (0, 255, 255), 1)
    Rt, tt = torch.tensor(R, dtype=torch.float32, device=dev), torch.tensor(t, dtype=torch.float32, device=dev)
    for lab, V, F in meshes:
        Sp = E.surface_samples(V, F, 4_000_000, dev)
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
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR); cv2.putText(img, lab, (3, 13), 0, 0.45, (0, 255, 255), 1); tiles.append(img)
    rows.append(np.hstack(tiles))
w = max(r.shape[1] for r in rows); rows = [cv2.copyMakeBorder(r, 0, 4, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(out)
