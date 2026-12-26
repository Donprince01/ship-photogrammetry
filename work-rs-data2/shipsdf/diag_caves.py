"""Cave check of a ShipSDF run: air in the trench box behind the helideck, air that no photo sees (inner caves), and the
deck layer behind the helideck. usage: PYTHONPATH=. python work-rs-data2/shipsdf/diag_caves.py <run-dir> [<run-dir> ...]"""
import sys
import torch
import tools_shipsdf as T
from tools_sil_eval import read_cameras

torch.cuda.set_per_process_memory_fraction(0.3)
trust = {l.split('\t')[0]: float(l.split('\t')[1]) for l in open('work-rs-data2/shipsdf/photo_trust_ba12_v4.txt', encoding='utf-8') if '\t' in l}
allcams = read_cameras('work-rs-data2/control-mesh-ba12')
step = 0.2
for run in sys.argv[1:]:
    ck = torch.load(run + '/model.pt', weights_only=False, map_location='cuda')
    ck['model'].setdefault('bend', torch.zeros(3, device='cuda')); ck['model'].setdefault('cam_rot', torch.zeros(ck['n_img'], 3, device='cuda'))
    m = T.ShipSDF(ck['n_img'], ck['box_lo'], ck['box_hi']).cuda(); m.load_state_dict(ck['model']); m.eval()
    names = set(ck['names'])
    cl = [c for c in allcams if c['name'] in names and trust.get(c['name'], 0) <= 0.6]
    t = lambda k: torch.tensor([c[k].tolist() if hasattr(c[k], 'tolist') else c[k] for c in cl], dtype=torch.float32, device='cuda')
    cams = T.vis_cams(t('R'), torch.tensor([(-c['R'].T @ c['t']).tolist() for c in cl], dtype=torch.float32, device='cuda'),
                      t('fx'), t('fy'), t('cx'), t('cy'), t('w'), t('h'))
    G, org = T.grid_sdf(m, ck['box_lo'], ck['box_hi'], step, chunk=150_000)
    un = T.unseen_air(G, org, step, cams)
    lo = ck['box_lo']
    def box(x0, x1, y0, y1, z0, z1):
        i0, i1 = int((x0 - lo[0]) / step), int((x1 - lo[0]) / step); j0, j1 = int((y0 - lo[1]) / step), int((y1 - lo[1]) / step)
        k0, k1 = int((z0 - lo[2]) / step), int((z1 - lo[2]) / step)
        return float((G[i0:i1, j0:j1, k0:k1] >= 0).sum()) * step ** 3
    print(f"[{run.split('/')[-1]}] it {ck.get('iteration')}: air no photo sees {int(un.sum()) * step ** 3:.0f} m3; "
          f"trench box (x62-74 |y|<4 z14-16.4) air {box(62, 74, -4, 4, 14, 16.4):.0f} m3; "
          f"deck layer behind helideck (x66-76 |y|<6 z15.6-16.4) air {box(66, 76, -6, 6, 15.6, 16.4):.0f} of 96 m3; "
          f"superstructure core (x40-60 |y|<5 z9-20) air {box(40, 60, -5, 5, 9, 20):.0f} m3", flush=True)
    del G, un, m
    torch.cuda.empty_cache()
