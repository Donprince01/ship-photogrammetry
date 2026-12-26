"""For a target point: the photos that see it best, each next to the shaded mesh rendered from that photo's camera.
usage: PYTHONPATH=. python photo_vs_mesh.py <mesh.obj> <out.jpg> x y z [n=6] [--exclude names.txt]"""
import sys, numpy as np, torch, cv2
from pathlib import Path
from tools_sil_eval import read_cameras, read_obj
import tools_mesh_shade as S
BA = Path('work-rs-data2/control-mesh-ba12')
mesh, out = sys.argv[1], sys.argv[2]
tgt = np.array(list(map(float, sys.argv[3:6])))
n = int(sys.argv[6]) if len(sys.argv) > 6 and not sys.argv[6].startswith('--') else 6
bad = set()
if '--exclude' in sys.argv:
    bad = {l.strip() for l in open(sys.argv[sys.argv.index('--exclude') + 1], encoding='utf-8') if l.strip()}
cams = [c for c in read_cameras(BA) if not any(k in c['name'] for k in ('_doubles', 'unplaced', 'DO NOT USE')) and Path(c['name']).stem not in bad]
V, F = read_obj(mesh, False)
F = F[V[F].mean(1)[:, 2] >= 4.7]
P, N = S.samples(V, F, 20_000_000)
Pt = torch.tensor(tgt, dtype=torch.float32, device='cuda')


def depth_render(c, W, H):
    R = torch.tensor(c['R'], dtype=torch.float32, device='cuda'); t = torch.tensor(c['t'], dtype=torch.float32, device='cuda')
    s = W / c['w']
    X = P @ R.T + t
    z = X[:, 2]; ok = z > 0.3
    u = (c['fx'] * s * X[:, 0] / z.clamp(min=1e-3) + c['cx'] * s).long(); v = (c['fy'] * s * X[:, 1] / z.clamp(min=1e-3) + c['cy'] * s).long()
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    idx = (v * W + u)[ok]; zz = z[ok]; nn_ = N[ok]
    depth = torch.full((H * W,), float('inf'), device='cuda'); depth.scatter_reduce_(0, idx, zz, reduce='amin')
    front = zz <= depth[idx] + 0.02
    nimg = torch.zeros(H * W, 3, device='cuda'); nimg.index_put_((idx[front],), nn_[front])
    C = -R.T @ t
    vd = P[ok][front] - C; vd = vd / vd.norm(dim=1, keepdim=True)
    nf = nimg[idx[front]]; nimg[idx[front]] = torch.where(((nf * vd).sum(1) > 0)[:, None], -nf, nf)
    light = R.T @ torch.tensor([-0.55, -0.6, -0.58], device='cuda'); light = light / light.norm()
    sh = 0.25 + 0.75 * (nimg @ light).clamp(min=0)
    hit = torch.isfinite(depth)
    img = torch.where(hit, sh, torch.ones_like(sh)).view(H, W)
    img = torch.nn.functional.max_pool2d(-img[None, None], 3, 1, 1)[0, 0].neg() * (~hit.view(H, W)) + img * hit.view(H, W)
    return (img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), depth.view(H, W)


score = []
for i, c in enumerate(cams):
    Xc = c['R'] @ tgt + c['t']
    if Xc[2] < 1:
        continue
    u, v = c['fx'] * Xc[0] / Xc[2] + c['cx'], c['fy'] * Xc[1] / Xc[2] + c['cy']
    if not (0.1 * c['w'] < u < 0.9 * c['w'] and 0.1 * c['h'] < v < 0.9 * c['h']):
        continue
    score.append((Xc[2], i, u, v))
score.sort()
# spread over viewing directions: greedily pick close cameras whose direction differs by > 20 deg
pick = []
for d, i, u, v in score:
    C = -cams[i]['R'].T @ cams[i]['t']; dv = (C - tgt) / np.linalg.norm(C - tgt)
    if all(np.dot(dv, q[4]) < np.cos(np.radians(20)) for q in pick):
        pick.append((d, i, u, v, dv))
    if len(pick) >= n:
        break
rows = []
for d, i, u, v, dv in pick:
    c = cams[i]
    W = 640; H = int(round(c['h'] * W / c['w']))
    im = cv2.imread(str(BA / 'realityscan/input' / c['name']))
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    sh, _ = depth_render(c, W, H)
    sh = cv2.cvtColor(sh, cv2.COLOR_GRAY2BGR)
    for t in (im, sh):
        cv2.circle(t, (int(u * W / c['w']), int(v * W / c['w'])), 9, (0, 0, 255), 2)
    cv2.putText(im, f"{Path(c['name']).stem[:40]}  {d:.0f} m", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    rows.append(np.hstack([im, sh]))
Wm = max(r.shape[1] for r in rows)
cv2.imwrite(out, np.vstack([cv2.copyMakeBorder(r, 0, 4, 0, Wm - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]),
            [cv2.IMWRITE_JPEG_QUALITY, 88])
print('wrote', out, [cams[p[1]]['name'] for p in pick])
