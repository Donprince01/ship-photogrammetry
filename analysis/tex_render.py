"""Render Rhino binaries (mm) orthographically: textured (tools_shipsdf_texture .bin + jpg) and/or vertex-coloured
(tools_mesh_to_rhino_bin .bin). Point-sampled surface, nearest sample per pixel, mild shading.
usage: tex_render.py out.jpg az,el width [x0,x1,y0,y1,z0,z1 (mm) | -] label=file.bin[@tex.jpg] ...
   az: 0 = looking from +y (port side, Rhino frame), 90 = from +x (bow), el: degrees above the horizon"""
import sys, numpy as np, torch, cv2
import os
if os.environ.get("TEXR_DEV", "cuda") == "cuda": torch.cuda.set_per_process_memory_fraction(0.3)
dev = os.environ.get("TEXR_DEV", "cuda")
out = sys.argv[1]; az, el = [np.radians(float(v)) for v in sys.argv[2].split(",")]; Wpx = int(sys.argv[3])
box = None if sys.argv[4] == "-" else np.array([float(v) for v in sys.argv[4].split(",")])


def load(spec):
    f, _, tex = spec.partition("@")
    b = np.fromfile(f, np.uint8)
    if tex:
        nv, nf = np.frombuffer(b[:8].tobytes(), np.int32); o = 8
        xyz = np.frombuffer(b[o:o + 12 * nv].tobytes(), np.float32).reshape(-1, 3); o += 12 * nv
        uv = np.frombuffer(b[o:o + 8 * nv].tobytes(), np.float32).reshape(-1, 2); o += 20 * nv
        F = np.frombuffer(b[o:o + 12 * nf].tobytes(), np.int32).reshape(-1, 3)
        T = cv2.imread(tex)[:, :, ::-1].copy()
        return xyz, F, uv, None, T
    nv, nf, hc = np.frombuffer(b[:12].tobytes(), np.int32); o = 12
    xyz = np.frombuffer(b[o:o + 12 * nv].tobytes(), np.float32).reshape(-1, 3); o += 12 * nv
    col = None
    if hc:
        col = b[o:o + 3 * nv].reshape(-1, 3).copy(); o += 3 * nv + ((-3 * nv) % 4)
    F = np.frombuffer(b[o:o + 12 * nf].tobytes(), np.int32).reshape(-1, 3)
    return xyz, F, None, col, None


d = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])          # towards the viewer
right = np.array([-np.cos(az), np.sin(az), 0.0]) if abs(el) < np.radians(89) else np.array([1.0, 0, 0])
right = right - d * (right @ d); right /= np.linalg.norm(right); up = np.cross(d, right)
tiles = []
for spec in sys.argv[5:]:
    lab, path = spec.split("=", 1)
    xyz, F, uv, col, T = load(path)
    if box is not None:
        inb = ((xyz >= box[[0, 2, 4]]) & (xyz <= box[[1, 3, 5]])).all(1); F = F[inb[F].all(1)]
    V = torch.as_tensor(xyz, device=dev); Ft = torch.as_tensor(F.astype(np.int64), device=dev)
    P = V[Ft]; n = torch.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], dim=1); area = n.norm(dim=1)
    n = n / area[:, None].clamp(min=1e-9)
    A = torch.as_tensor(np.c_[right, up, d].T, dtype=torch.float32, device=dev)
    S = (V @ A.T)
    Sf = (P.reshape(-1, 3) @ A.T); lo = Sf.min(0).values; hi = Sf.max(0).values; del Sf
    mmpp = float((hi[0] - lo[0]) / (Wpx - 8)); Hpx = int(float(hi[1] - lo[1]) / mmpp) + 8
    N = int(min(60e6, max(4e6, float(area.sum() / 2) / (mmpp * mmpp) * 3)))
    g = torch.Generator(device=dev).manual_seed(0)
    zkey = torch.full((Hpx * Wpx,), 2 ** 62, dtype=torch.int64, device=dev)
    keep = []
    cdf = torch.cumsum(area.double(), 0); cdf /= cdf[-1].clone()
    for c0 in range(0, N, 1 << 23):
        m = min(1 << 23, N - c0)
        fi = torch.searchsorted(cdf, torch.rand(m, device=dev, generator=g, dtype=torch.float64)).clamp(max=len(F) - 1)
        r1 = torch.rand(m, device=dev, generator=g).sqrt(); r2 = torch.rand(m, device=dev, generator=g)
        w = torch.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
        p = (w[:, :, None] * P[fi]).sum(1); s = p @ A.T
        ix = ((s[:, 0] - lo[0]) / mmpp + 4).long(); iy = ((hi[1] - s[:, 1]) / mmpp + 4).long()
        ok = (ix >= 0) & (ix < Wpx) & (iy >= 0) & (iy < Hpx) & ((n[fi] @ A[2]) > -0.05)
        dq = ((hi[2] - s[:, 2]) * 4).long().clamp(0, 2 ** 28)                                     # 0.25 mm steps
        key = (dq << 33) | (torch.arange(c0, c0 + m, device=dev, dtype=torch.int64))
        zkey.scatter_reduce_(0, (iy * Wpx + ix)[ok], key[ok], reduce="amin")
        keep.append((fi.int(), w.half()))
    hit = zkey < 2 ** 62
    sid = (zkey[hit] & ((1 << 33) - 1))
    fi_all = torch.cat([k[0] for k in keep]); w_all = torch.cat([k[1] for k in keep]).float()
    fw, ww = fi_all[sid].long(), w_all[sid]
    if uv is not None:
        UV = torch.as_tensor(uv, device=dev)[Ft[fw]]; q = (ww[:, :, None] * UV).sum(1)
        Tt = torch.as_tensor(T, device=dev); h_, w_ = T.shape[:2]
        tx = (q[:, 0] * w_).long().clamp(0, w_ - 1); ty = ((1 - q[:, 1]) * h_).long().clamp(0, h_ - 1)
        c = Tt[ty, tx].float()
    else:
        C = torch.as_tensor(col if col is not None else np.full((len(xyz), 3), 200, np.uint8), device=dev).float()
        c = (ww[:, :, None] * C[Ft[fw]]).sum(1)
    shade = 0.75 + 0.25 * (n[fw] @ torch.as_tensor(d / 1.0, dtype=torch.float32, device=dev)).abs()
    img = torch.full((Hpx * Wpx, 3), 25.0, device=dev); img[hit] = c * shade[:, None]
    img = img.clamp(0, 255).byte().reshape(Hpx, Wpx, 3).cpu().numpy()[:, :, ::-1].copy()
    cv2.putText(img, lab, (8, 26), 0, 0.8, (0, 255, 255), 2)
    tiles.append(img); print(lab, f"{mmpp:.1f} mm/px, {N / 1e6:.0f} M samples", flush=True)
    del V, Ft, P, zkey, keep, fi_all, w_all
    torch.cuda.empty_cache()
w = max(t.shape[1] for t in tiles)
cv2.imwrite(out, np.vstack([cv2.copyMakeBorder(t, 0, 6, 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]), [cv2.IMWRITE_JPEG_QUALITY, 90])
print(out)
