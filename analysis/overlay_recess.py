"""Photo crop with its training mask outline (cyan) next to a run's mesh render coloured by |y| (how far outboard the
surface is), same crop. usage: overlay_recess.py out.jpg run box(x0,x1,y0,y1,z0,z1) ylo,yhi photo1 photo2 ..."""
import sys, numpy as np, torch, cv2
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
def crop_box(key, box, W, H):
    R, t, (f, cx, cy, kk) = seed[key]
    C = np.array([[x, y, z] for x in box[:2] for y in box[2:4] for z in box[4:]])
    q = C @ R.T + t; a, b = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]; d = 1 + kk * (a * a + b * b)
    u, v = f * a * d + cx, f * b * d + cy
    return int(max(0, u.min())), int(max(0, v.min())), int(min(W, u.max())), int(min(H, v.max()))
import tools_sil_eval as E
sys.path.insert(0, "work-rs-data2/points_tool"); import points_tool as PT
photos, _ = PT.catalog()
out, run, box = sys.argv[1], sys.argv[2], [float(v) for v in sys.argv[3].split(",")]
ylo, yhi = [float(v) for v in sys.argv[4].split(",")]
V, F = E.read_obj(f"work-rs-data2/shipsdf/{run}/sdf_final.obj", False)
c = V[F].mean(1); sel = (c[:, 0] > box[0] - 2) & (c[:, 0] < box[1] + 2) & (c[:, 1] > box[2] - 2) & (c[:, 1] < box[3] + 2) & (c[:, 2] > box[4] - 2) & (c[:, 2] < box[5] + 2)
Sp = E.surface_samples(V, F[sel], 4_000_000, dev)
rows = []
for ph in sys.argv[5:]:
    key = ph.casefold(); B = cv2.imdecode(np.fromfile(str(photos[key].path), np.uint8), cv2.IMREAD_COLOR); H, W = B.shape[:2]
    R, t, (f, cx, cy, kk) = seed[key]
    x0, y0, x1, y1 = crop_box(key, box, W, H); sc = min(4.0, 700 / max(1, x1 - x0))
    Wr, Hr = int((x1 - x0) * sc), int((y1 - y0) * sc)
    Rt, tt = torch.tensor(R, dtype=torch.float32, device=dev), torch.tensor(t, dtype=torch.float32, device=dev)
    q = Sp @ Rt.T + tt; z = q[:, 2]; ok = z > 1; a, b = q[:, 0] / z, q[:, 1] / z; d = 1 + kk * (a * a + b * b)
    u, v = ((f * a * d + cx) - x0) * sc, ((f * b * d + cy) - y0) * sc
    iu, iv = u.floor().long(), v.floor().long(); ok &= (iu >= 0) & (iu < Wr) & (iv >= 0) & (iv < Hr)
    idx = (iv * Wr + iu)[ok]; zz = z[ok]; yy = Sp[ok, 1]
    dep = torch.full((Hr * Wr,), float("inf"), device=dev).scatter_reduce(0, idx, zz, reduce="amin")
    win = (zz <= dep[idx] + 1e-4)
    ymap = torch.full((Hr * Wr,), float("nan"), device=dev); ymap[idx[win]] = yy[win].abs()
    ymap = ymap.reshape(Hr, Wr).cpu().numpy()
    k = np.isfinite(ymap); y2 = np.where(k, ymap, 0).astype(np.float32); kern = np.ones((3, 3), np.float32)
    num = cv2.filter2D(y2, -1, kern); den = cv2.filter2D(k.astype(np.float32), -1, kern); ymap = np.where(k, ymap, np.where(den > 3, num / np.maximum(den, 1), np.nan))
    col = cv2.applyColorMap((np.clip((np.nan_to_num(ymap, nan=0) - ylo) / (yhi - ylo), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO); col[~np.isfinite(ymap)] = 25
    crop = cv2.resize(B[y0:y1, x0:x1], (Wr, Hr), interpolation=cv2.INTER_CUBIC)
    mp = f"work-rs-data2/control-mesh-ba12/fusion-masks-orig/{photos[key].path.name}.png"
    M = cv2.imdecode(np.fromfile(mp, np.uint8), cv2.IMREAD_GRAYSCALE)
    if M is not None:
        M = cv2.resize(M, (W, H), interpolation=cv2.INTER_NEAREST)[y0:y1, x0:x1]; M = cv2.resize(M, (Wr, Hr), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours((M > 127).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(crop, cs, -1, (255, 255, 0), 1); cv2.drawContours(col, cs, -1, (255, 255, 255), 1)
    cv2.putText(crop, ph[:44], (3, 13), 0, 0.42, (0, 255, 255), 1); cv2.putText(col, f"{run} |y| {ylo:g} (blue) .. {yhi:g} (red) m", (3, 13), 0, 0.42, (255, 255, 255), 1)
    rows.append(np.hstack([crop, col]))
w = max(r.shape[1] for r in rows); rows = [cv2.copyMakeBorder(r, 0, 4, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(out)
