"""Slices through a ShipSDF run: solid (grey), open air reachable from outside (white), enclosed or pocket air (red).
usage: PYTHONPATH=. python sdf_slices.py <run-dir> <out-prefix> [step]"""
import sys, math, numpy as np, torch, cv2
import tools_shipsdf as T
torch.cuda.set_per_process_memory_fraction(0.4)
run, outp = sys.argv[1], sys.argv[2]
step = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
ck = torch.load(run + '/model.pt', weights_only=False, map_location='cuda')
ck['model'].setdefault('bend', torch.zeros(3, device='cuda')); ck['model'].setdefault('cam_rot', torch.zeros(ck['n_img'], 3, device='cuda'))
m = T.ShipSDF(ck['n_img'], ck['box_lo'], ck['box_hi']).cuda(); m.load_state_dict(ck['model']); m.eval()
lo, hi = ck['box_lo'], ck['box_hi']
xs = torch.arange(lo[0], hi[0] + 1e-6, step, device='cuda'); ys = torch.arange(lo[1], hi[1] + 1e-6, step, device='cuda')
zs = torch.arange(lo[2], hi[2] + 1e-6, step, device='cuda')
G = torch.empty(len(xs), len(ys), len(zs), device='cuda')
with torch.no_grad():
    for i in range(len(xs)):
        P = torch.stack(torch.meshgrid(xs[i:i + 1], ys, zs, indexing='ij'), -1).reshape(-1, 3)
        G[i] = torch.cat([m.sdf((q - T.CENTER.cuda()) / T.SCALE) for q in P.split(400_000)]).view(len(ys), len(zs)) * T.SCALE
print('grid', tuple(G.shape), flush=True)
empty = G >= 0


def flood(free):
    reach = torch.zeros_like(free)
    reach[0] = free[0]; reach[-1] = free[-1]; reach[:, 0] |= free[:, 0]; reach[:, -1] |= free[:, -1]; reach[:, :, -1] |= free[:, :, -1]
    while True:
        g = reach.clone()
        g[1:] |= reach[:-1]; g[:-1] |= reach[1:]; g[:, 1:] |= reach[:, :-1]; g[:, :-1] |= reach[:, 1:]
        g[:, :, 1:] |= reach[:, :, :-1]; g[:, :, :-1] |= reach[:, :, 1:]
        g &= free
        if torch.equal(g, reach):
            return reach
        reach = g


def dil(b, r):
    k = 2 * r + 1
    return Fn.max_pool3d(b[None, None].float(), k, 1, r)[0, 0] > 0


import torch.nn.functional as Fn
outside = flood(empty)
enclosed = empty & ~outside
r = int(round(0.4 / step))                       # probe ball ~0.8 m: air reachable only through gaps narrower than that
core = ~dil(~empty, r)                           # empty cells at least r from solid
outer_core = flood(core)
open_air = dil(outer_core, r) & empty
pocket = empty & outside & ~open_air
print(f'enclosed air {int(enclosed.sum()) * step ** 3:.0f} m3, pocket air (behind gaps < {2 * r * step:.1f} m) {int(pocket.sum()) * step ** 3:.0f} m3', flush=True)
torch.save(dict(G=G.half().cpu(), enclosed=enclosed.cpu(), pocket=pocket.cpu(), lo=lo, step=step), outp + '_grid.pt')


def img(sl_solid, sl_encl, sl_pock, scale):
    h, w = sl_solid.shape
    im = np.full((h, w, 3), 255, np.uint8)
    im[sl_solid] = (110, 110, 110); im[sl_pock] = (60, 140, 255); im[sl_encl] = (40, 40, 230)
    return cv2.resize(im, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)


S = (~empty).cpu().numpy(); E = enclosed.cpu().numpy(); Pk = pocket.cpu().numpy()
xv = xs.cpu().numpy(); yv = ys.cpu().numpy(); zv = zs.cpu().numpy()
# stations (y-z) every 4 m: rows of 6
tiles = []
for x in np.arange(6, 102, 4.0):
    i = int(round((x - lo[0]) / step))
    t = img(S[i].T[::-1], E[i].T[::-1], Pk[i].T[::-1], 1)
    t = cv2.copyMakeBorder(t, 22, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(t, f'x {x:.0f}', (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    tiles.append(t)
rows = [np.hstack(tiles[k:k + 8]) for k in range(0, len(tiles), 8)]
cv2.imwrite(outp + '_stations.png', np.vstack(rows))
# buttocks (x-z) at y = 0, 2, 4, 6, 8, 10
tiles = []
for y in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0):
    j = int(round((y - lo[1]) / step))
    t = img(S[:, j].T[::-1], E[:, j].T[::-1], Pk[:, j].T[::-1], 1)
    t = cv2.copyMakeBorder(t, 22, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(t, f'y {y:.0f} (port)', (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    tiles.append(t)
cv2.imwrite(outp + '_buttocks.png', np.vstack(tiles))
# waterlines (x-y) at z = 6, 9, 12, 15, 18, 21, 24, 28
tiles = []
for z in (6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 28.0):
    k = int(round((z - lo[2]) / step))
    t = img(S[:, :, k].T[::-1], E[:, :, k].T[::-1], Pk[:, :, k].T[::-1], 1)
    t = cv2.copyMakeBorder(t, 22, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(t, f'z {z:.0f}', (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    tiles.append(t)
cv2.imwrite(outp + '_waterlines.png', np.vstack(tiles))
print('wrote', outp + '_{stations,buttocks,waterlines}.png')
