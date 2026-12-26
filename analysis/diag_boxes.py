import sys, torch
import tools_shipsdf as T
from tools_sil_eval import read_cameras
trust = {l.split('\t')[0]: float(l.split('\t')[1]) for l in open('work-rs-data2/shipsdf/photo_trust_ba12_v4.txt', encoding='utf-8') if '\t' in l}
allcams = read_cameras('work-rs-data2/control-mesh-ba12')
step = 0.2
BOX = {"aft deck floor layer (x8-14 |y|<6 z7.4-8.6)": (8, 14, -6, 6, 7.4, 8.6),
       "rear superstructure top (x41-44 |y|<4 z16-17.6)": (41, 44, -4, 4, 16, 17.6),
       "bridge top (x60-66 |y|<4 z20-23.4)": (60, 66, -4, 4, 20, 23.4),
       "emergency gen room (x27-31 0<y<6 z8.5-10.5)": (27, 31, 0, 6, 8.5, 10.5),
       "bow pocket (x87-91 |y|<8.5 z12.5-15)": (87, 91, -8.5, 8.5, 12.5, 15)}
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
    print(f"[{run.split('/')[-1]}] cameras {len(cl)}")
    for name, (x0, x1, y0, y1, z0, z1) in BOX.items():
        i0, i1 = int((x0 - lo[0]) / step), int((x1 - lo[0]) / step); j0, j1 = int((y0 - lo[1]) / step), int((y1 - lo[1]) / step)
        k0, k1 = int((z0 - lo[2]) / step), int((z1 - lo[2]) / step)
        vol = (x1 - x0) * (y1 - y0) * (z1 - z0)
        air = float((G[i0:i1, j0:j1, k0:k1] >= 0).sum()) * step ** 3
        uns = float(un[i0:i1, j0:j1, k0:k1].sum()) * step ** 3
        print(f"   {name}: air {air:5.0f} of {vol:4.0f} m3, of which no photo sees {uns:5.0f} m3")
    del G, un, m; torch.cuda.empty_cache()
