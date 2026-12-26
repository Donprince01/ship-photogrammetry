"""Colour the user's model by the offset of the photo model's surface (from um_offsets.py samples): red = photo model
higher / further outboard / further forward, blue = lower / inboard / aft, grey = no photo surface within 1.5 m.
usage: PYTHONPATH=. python um_offset_render.py <samples.npy> <out.jpg> [title]"""
import sys, numpy as np, torch, cv2
sys.path.insert(0, "work-rs-data2/usermodel"); sys.path.insert(0, ".")
from um_load import load
import tools_mesh_shade as S
smp = np.load(sys.argv[1]); out = sys.argv[2]; ttl = sys.argv[3] if len(sys.argv) > 3 else ""
V, F, G, names = load()
app = [i for i, n in enumerate(names) if n.split("|")[1].startswith(("block:", "Solid"))]
F = F[~np.isin(G, app)]
vox = 400.0
key = lambda P: (np.floor(P[:, 0] / vox).astype(np.int64) * 1_000_003 + np.floor(P[:, 1] / vox).astype(np.int64)) * 1_000_003 + np.floor(P[:, 2] / vox).astype(np.int64)
k = key(smp[:, :3]); d = smp[:, 4]
uk, inv = np.unique(k, return_inverse=True)
fin = np.isfinite(d)
cnt = np.bincount(inv, minlength=len(uk)); cntf = np.bincount(inv[fin], minlength=len(uk))
sumd = np.bincount(inv[fin], weights=d[fin], minlength=len(uk))
vd = np.where(cntf >= max(1, 0), sumd / np.maximum(cntf, 1), np.nan); vd[cntf < 0.4 * cnt] = np.nan       # mostly no crossing: grey
P, N = S.samples(V / 1000.0, F, 9_000_000)
Pc = P.cpu().numpy() * 1000.0
kk = key(Pc); pos = np.searchsorted(uk, kk); pos = np.clip(pos, 0, len(uk) - 1)
dd = np.where(uk[pos] == kk, vd[pos], np.nan)
c = np.clip(np.nan_to_num(dd, nan=0.0) / 1.0, -1, 1)
col = np.where(c[:, None] >= 0, (1 - c[:, None]) * np.array([1.0, 1.0, 1.0]) + c[:, None] * np.array([0.85, 0.1, 0.1]),
               (1 + c[:, None]) * np.array([1.0, 1.0, 1.0]) - c[:, None] * np.array([0.1, 0.25, 0.85]))
col[np.isnan(dd)] = [0.55, 0.55, 0.55]
DEV = S.DEV
colt = torch.tensor(col, dtype=torch.float32, device=DEV)
views = [((50, -160, 12), (50, 0, 11), 40, "starboard side"), ((-35, -45, 32), (22, 0, 9), 35, "stern quarter"),
         ((140, -45, 40), (72, 0, 14), 35, "bow quarter"), ((50, 0.01, 210), (50, 0, 0), 33, "top")]
W, H = 1100, 560
tiles = []
for pos_, tgt, lens, label in views:
    R, C = S.look_at(pos_, tgt)
    Rt = torch.tensor(R, dtype=torch.float32, device=DEV); Ct = torch.tensor(C, dtype=torch.float32, device=DEV)
    f = lens / 36.0 * W
    X = (P - Ct) @ Rt.T; z = X[:, 2]
    u = (f * X[:, 0] / z.clamp(min=1e-3) + W / 2).long(); v = (f * X[:, 1] / z.clamp(min=1e-3) + H / 2).long()
    ok = (z > 0.5) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    light = torch.tensor(R.T @ np.array([-0.55, -0.6, -0.58]), dtype=torch.float32, device=DEV); light /= light.norm()
    nn_ = torch.where(((N @ Rt.T)[:, 2] > 0)[:, None], -N, N)
    sh = 0.45 + 0.55 * (nn_ @ light).clamp(min=0)
    idx = (v * W + u)[ok]; zz = z[ok]
    depth = torch.full((H * W,), float("inf"), device=DEV); depth.scatter_reduce_(0, idx, zz, reduce="amin")
    front = zz <= depth[idx] + 0.03
    img = torch.ones(H * W, 3, device=DEV)
    img[idx[front]] = colt[ok][front] * sh[ok][front, None]
    im = (img.view(H, W, 3).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1].copy()
    cv2.putText(im, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    tiles.append(im)
leg = np.full((70, 2 * W, 3), 255, np.uint8)
for i in range(400):
    cc = (i - 200) / 200.0
    rgb = (1 - cc) * np.array([1, 1, 1.0]) + cc * np.array([0.85, 0.1, 0.1]) if cc >= 0 else (1 + cc) * np.array([1, 1, 1.0]) - cc * np.array([0.1, 0.25, 0.85])
    cv2.line(leg, (40 + i, 10), (40 + i, 35), tuple(int(255 * x) for x in rgb[::-1]), 1)
for t, xx in (("-1 m", 30), ("0", 236), ("+1 m", 430)):
    cv2.putText(leg, t, (xx, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
cv2.rectangle(leg, (480, 12), (510, 35), (140, 140, 140), -1)
cv2.putText(leg, "no photo surface within 1.5 m (missing in ours, or inside / under water)", (520, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
cv2.putText(leg, ttl, (40, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
img = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:]), leg])
cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 88]); print("wrote", out)
