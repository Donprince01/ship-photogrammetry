"""How many cameras see the air cells of a run (line of sight through the model itself).
usage: PYTHONPATH=.;<scratch> python vis_diag.py <run-dir> <out-prefix> [step 0.2]"""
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
print(len(cams), 'cameras', flush=True)
C = vis.cams_from_list(cams)
t0 = time.time()
G, org = vis.sdf_grid(m, ck['box_lo'], ck['box_hi'], step, T.CENTER, T.SCALE)
torch.cuda.synchronize(); print(f'grid {tuple(G.shape)} {time.time() - t0:.1f} s', flush=True)
t0 = time.time()
dm = vis.depth_maps(G, org, step, C)
torch.cuda.synchronize(); print(f'depth maps {time.time() - t0:.1f} s; hit share {torch.isfinite(dm).float().mean():.2f}', flush=True)
empty = G >= 0
test = empty & (G < 3.0)
idx = torch.nonzero(test)
P = org + idx.float() * step
t0 = time.time()
cnt = vis.seen_counts(dm, C, P, 1.5 * step, chunk=500_000)
torch.cuda.synchronize(); print(f'counts for {len(P)} cells {time.time() - t0:.1f} s', flush=True)
CNT = torch.full(G.shape, 9999, dtype=torch.int32, device='cuda'); CNT[idx[:, 0], idx[:, 1], idx[:, 2]] = cnt
v = step ** 3
for k in (1, 2, 3, 5):
    seen = empty & (CNT >= k)
    seen = vis.grow(seen, empty, int(round(0.5 / step)))
    fill = empty & ~seen
    print(f'k={k}: unseen air before growing {int((empty & (CNT < k)).sum()) * v:.0f} m3, to fill after growing 0.5 m {int(fill.sum()) * v:.0f} m3', flush=True)
torch.save(dict(CNT=CNT.cpu(), G=G.half().cpu(), org=org.cpu(), step=step), outp + '_vis.pt')
# slices: solid grey; air seen by 0 cameras red, 1-2 orange, 3-9 yellow, >= 10 white
S = (~empty).cpu().numpy(); K = CNT.cpu().numpy()
def tile(sl_s, sl_k, label):
    h, w = sl_s.shape
    im = np.full((h, w, 3), 255, np.uint8)
    im[(sl_k < 10)] = (120, 230, 255); im[(sl_k < 3)] = (40, 150, 255); im[(sl_k < 1)] = (40, 40, 230)
    im[sl_s] = (110, 110, 110)
    im = cv2.resize(im, (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
    im = cv2.copyMakeBorder(im, 22, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(im, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return im
lo = ck['box_lo']
rows = []
for y in (0.0, 2.0, 4.0, 6.0):
    j = int(round((y - lo[1]) / step))
    rows.append(tile(S[:, j].T[::-1], K[:, j].T[::-1], f'y {y:.0f} (port)'))
cv2.imwrite(outp + '_vis_buttocks.png', np.vstack(rows))
rows = []
for z in (9.0, 12.0, 15.0, 18.0):
    kk = int(round((z - lo[2]) / step))
    rows.append(tile(S[:, :, kk].T[::-1], K[:, :, kk].T[::-1], f'z {z:.0f}'))
cv2.imwrite(outp + '_vis_waterlines.png', np.vstack(rows))
tiles = []
for x in (38, 42, 46, 50, 54, 58, 62, 66, 70, 74):
    i = int(round((x - lo[0]) / step))
    tiles.append(tile(S[i].T[::-1], K[i].T[::-1], f'x {x}'))
cv2.imwrite(outp + '_vis_stations.png', np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])]))
print('done')
