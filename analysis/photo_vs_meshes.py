"""Photos next to several meshes rendered (shaded) from the same photo cameras: one row per photo.
usage: PYTHONPATH=. python photo_vs_meshes.py <out.jpg> --meshes "run9=a.obj,run9 filled=b.obj" [--photos n1,n2]
                                              [--target x,y,z,n ...] [--samples 12000000] [--width 560]
--target picks the n photos closest to the point that see it inside the middle 80 % of the frame, spread over
directions; photos with trust rate > 0.6 in photo_trust_ba12_v4.txt (wrong cameras) and excluded images are skipped.
Env DEV=cpu renders on the CPU."""
import os, sys, argparse, numpy as np, torch, cv2
from pathlib import Path
from tools_sil_eval import read_cameras, read_obj
import tools_mesh_shade as S

DEV = os.environ.get('DEV', 'cuda'); S.DEV = DEV
BA = Path('work-rs-data2/control-mesh-ba12')
ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--meshes', required=True); ap.add_argument('--photos', default='')
ap.add_argument('--target', nargs='*', default=[]); ap.add_argument('--samples', type=int, default=12_000_000)
ap.add_argument('--width', type=int, default=560)
o = ap.parse_args()
trust = {l.split('\t')[0]: float(l.split('\t')[1]) for l in open('work-rs-data2/shipsdf/photo_trust_ba12_v4.txt', encoding='utf-8') if '\t' in l}
cams = [c for c in read_cameras(BA) if not any(k in c['name'] for k in ('_doubles', 'unplaced', 'DO NOT USE'))
        and trust.get(c['name'], trust.get(Path(c['name']).stem, 0)) <= 0.6]
byname = {Path(c['name']).stem: c for c in cams}

pick = [(byname[n], None) for n in o.photos.split(',') if n and n in byname]
missing = [n for n in o.photos.split(',') if n and n not in byname]
if missing:
    print('not found or dropped:', missing)
for tg in o.target:
    v = list(map(float, tg.split(','))); tgt = np.array(v[:3]); n = int(v[3]) if len(v) > 3 else 3
    score = []
    for c in cams:
        Xc = c['R'] @ tgt + c['t']
        if Xc[2] < 1:
            continue
        u, w = c['fx'] * Xc[0] / Xc[2] + c['cx'], c['fy'] * Xc[1] / Xc[2] + c['cy']
        if 0.1 * c['w'] < u < 0.9 * c['w'] and 0.1 * c['h'] < w < 0.9 * c['h']:
            score.append((Xc[2], c['name'], c, tgt))
    score.sort(key=lambda s: s[0])
    got = []
    for d, _, c, t in score:
        C = -c['R'].T @ c['t']; dv = (C - t) / np.linalg.norm(C - t)
        if all(np.dot(dv, g) < np.cos(np.radians(20)) for g in got) and all(c is not p[0] for p in pick):
            got.append(dv); pick.append((c, t))
        if len(got) >= n:
            break

meshes = []
for item in o.meshes.split(','):
    label, path = item.split('=', 1)
    V, F = read_obj(path, False)
    F = F[V[F].mean(1)[:, 2] >= 4.7]
    P, N = S.samples(V, F, o.samples)
    meshes.append((label, P.to(DEV), N.to(DEV)))
    print('loaded', label, len(F), 'faces', flush=True)


def render(P, N, c, W, H):
    R = torch.tensor(c['R'], dtype=torch.float32, device=DEV); t = torch.tensor(c['t'], dtype=torch.float32, device=DEV)
    s = W / c['w']
    X = P @ R.T + t
    z = X[:, 2]; ok = z > 0.3
    u = (c['fx'] * s * X[:, 0] / z.clamp(min=1e-3) + c['cx'] * s).long(); v = (c['fy'] * s * X[:, 1] / z.clamp(min=1e-3) + c['cy'] * s).long()
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    idx = (v * W + u)[ok]; zz = z[ok]; nn_ = N[ok]
    depth = torch.full((H * W,), float('inf'), device=DEV); depth.scatter_reduce_(0, idx, zz, reduce='amin')
    front = zz <= depth[idx] + 0.02
    nimg = torch.zeros(H * W, 3, device=DEV); nimg.index_put_((idx[front],), nn_[front])
    C = -R.T @ t
    vd = P[ok][front] - C; vd = vd / vd.norm(dim=1, keepdim=True)
    nf = nimg[idx[front]]; nimg[idx[front]] = torch.where(((nf * vd).sum(1) > 0)[:, None], -nf, nf)
    light = R.T @ torch.tensor([-0.55, -0.6, -0.58], device=DEV); light = light / light.norm()
    sh = 0.25 + 0.75 * (nimg @ light).clamp(min=0)
    hit = torch.isfinite(depth)
    img = torch.where(hit, sh, torch.ones_like(sh)).view(H, W)
    img = torch.nn.functional.max_pool2d(-img[None, None], 3, 1, 1)[0, 0].neg() * (~hit.view(H, W)) + img * hit.view(H, W)
    return (img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


rows = []
for c, tgt in pick:
    W = o.width; H = int(round(c['h'] * W / c['w']))
    im = cv2.resize(cv2.imread(str(BA / 'realityscan/input' / c['name'])), (W, H), interpolation=cv2.INTER_AREA)
    cv2.putText(im, Path(c['name']).stem[:44], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    tiles = [im]
    for label, P, N in meshes:
        sh = cv2.cvtColor(render(P, N, c, W, H), cv2.COLOR_GRAY2BGR)
        cv2.putText(sh, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2)
        tiles.append(sh)
    if tgt is not None:
        Xc = c['R'] @ tgt + c['t']; s = W / c['w']
        q = (int((c['fx'] * Xc[0] / Xc[2] + c['cx']) * s), int((c['fy'] * Xc[1] / Xc[2] + c['cy']) * s))
        for t_ in tiles:
            cv2.circle(t_, q, 10, (0, 0, 255), 2)
    rows.append(np.hstack(tiles))
Wm = max(r.shape[1] for r in rows)
cv2.imwrite(o.out, np.vstack([cv2.copyMakeBorder(r, 0, 4, 0, Wm - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]),
            [cv2.IMWRITE_JPEG_QUALITY, 86])
print('wrote', o.out, [Path(c['name']).stem for c, _ in pick])
