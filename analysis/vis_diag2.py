"""Line of sight with tie points as occluders: how much air of a run is seen, and which cameras see the trench.
usage: PYTHONPATH=.;<scratch> python vis_diag2.py <run-dir> <out-prefix> [step 0.2]"""
import sys, time, numpy as np, torch, cv2
import tools_shipsdf as T
from tools_sil_eval import read_cameras
import vis
torch.cuda.set_per_process_memory_fraction(0.55)
run, outp = sys.argv[1], sys.argv[2]
step = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
ck = torch.load(run + '/model.pt', weights_only=False, map_location='cuda')
ck['model'].setdefault('bend', torch.zeros(3, device='cuda')); ck['model'].setdefault('cam_rot', torch.zeros(ck['n_img'], 3, device='cuda'))
m = T.ShipSDF(ck['n_img'], ck['box_lo'], ck['box_hi']).cuda(); m.load_state_dict(ck['model']); m.eval()
trust = {l.split('\t')[0]: float(l.split('\t')[1]) for l in open('work-rs-data2/shipsdf/photo_trust_ba12_v3.txt', encoding='utf-8') if '\t' in l}
names = set(ck['names'])
cams = [c for c in read_cameras('work-rs-data2/control-mesh-ba12') if c['name'] in names and trust.get(c['name'], 0) <= 0.6]
C = vis.cams_from_list(cams)
tP, tsig, op, oc = T.load_ties('work-rs-data2/control-mesh-ba12', [c['name'] for c in cams], ck['box_lo'], ck['box_hi'])
ties = torch.tensor(tP, dtype=torch.float32, device='cuda')
good = torch.tensor(tsig[op] < 0.5, device='cuda')
obs_t = torch.tensor(op, device='cuda')[good]; obs_c = torch.tensor(oc, device='cuda')[good]
print(len(cams), 'cameras', len(obs_t), 'tie observations', flush=True)
G, org = vis.sdf_grid(m, ck['box_lo'], ck['box_hi'], step, T.CENTER, T.SCALE)
dm = vis.depth_maps(G, org, step, C)
t0 = time.time()
dt = vis.tie_occlusion(dm, C, ties, obs_t, obs_c)
torch.cuda.synchronize(); print(f'tie occlusion {time.time() - t0:.1f} s; pixels lowered {(dt < dm - 0.3).float().mean():.3f}', flush=True)
empty = G >= 0
test = empty & (G < 3.0)
idx = torch.nonzero(test); P = org + idx.float() * step
v = step ** 3
res = {}
for name, d in (('model', dm), ('model+ties', dt)):
    cnt = vis.seen_counts(d, C, P, 1.5 * step, chunk=500_000)
    CNT = torch.full(G.shape, 9999, dtype=torch.int32, device='cuda'); CNT[idx[:, 0], idx[:, 1], idx[:, 2]] = cnt
    res[name] = CNT
    for k in (1, 2):
        seen = vis.grow(empty & (CNT >= k), empty, int(round(0.5 / step)))
        fill = empty & ~seen
        print(f'{name} k={k}: to fill {int(fill.sum()) * v:.0f} m3', flush=True)
# which cameras see the trench cells (model+ties)?
lo = ck['box_lo']
def cell(x, y, z):
    return int(round((x - lo[0]) / step)), int(round((y - lo[1]) / step)), int(round((z - lo[2]) / step))
tr = torch.zeros_like(empty)
i0, j0, k0 = cell(62, -4, 14); i1, j1, k1 = cell(74, 4, 16.4)
tr[i0:i1, j0:j1, k0:k1] = True
tr &= empty
print(f'trench box air {int(tr.sum()) * v:.1f} m3; seen (model) {int((tr & (res["model"] >= 1)).sum()) * v:.1f}; seen (model+ties) {int((tr & (res["model+ties"] >= 1)).sum()) * v:.1f}', flush=True)
Pt = org + torch.nonzero(tr).float() * step
dmin = -torch.nn.functional.max_pool2d(-dt[:, None], 3, 1, 1)[:, 0]
per = []
for ci in range(len(cams)):
    one = {k: v_[ci:ci + 1] for k, v_ in C.items()}
    n_ = int(vis.seen_counts(dt[ci:ci + 1], one, Pt, 1.5 * step).sum())
    if n_:
        per.append((n_, cams[ci]['name']))
per.sort(reverse=True)
print('cameras seeing trench cells (model+ties):', per[:25])
torch.save(dict(model=res['model'].cpu(), ties=res['model+ties'].cpu(), G=G.half().cpu(), step=step), outp + '_vis2.pt')
S = (~empty).cpu().numpy()
def tile(K, sl, label):
    h, w = sl[0].shape
    im = np.full((h, w, 3), 255, np.uint8)
    Kk = sl[1]
    im[(Kk < 1)] = (40, 40, 230); im[sl[0]] = (110, 110, 110)
    im = cv2.resize(im, (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
    im = cv2.copyMakeBorder(im, 22, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(im, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return im
rows = []
for y in (0.0, 2.0, 4.0):
    j = int(round((y - lo[1]) / step))
    t = [tile(None, (S[:, j].T[::-1], res[n].cpu().numpy()[:, j].T[::-1]), f'{n}  y {y:.0f}') for n in ('model', 'model+ties')]
    rows.append(np.hstack(t))
cv2.imwrite(outp + '_vis2_buttocks.png', np.vstack(rows))
print('done')
