"""Fairness statistic d2 (second difference of normals over +-h) on a trained model: hull sides vs everywhere."""
import sys, numpy as np, torch
import tools_shipsdf as T, tools_sil_eval as E
torch.cuda.set_per_process_memory_fraction(0.15)
ck = torch.load(sys.argv[1] + '/model.pt', weights_only=False, map_location='cuda')
ck['model'].setdefault('bend', torch.zeros(3, device='cuda')); ck['model'].setdefault('cam_rot', torch.zeros(ck['n_img'], 3, device='cuda'))
m = T.ShipSDF(ck['n_img'], ck['box_lo'], ck['box_hi']).cuda(); m.load_state_dict(ck['model']); m.grid.n_active = 16
V, F = E.read_obj(sys.argv[1] + '/sdf_mesh.obj', False)
rng = np.random.default_rng(0)
C, S = T.CENTER.numpy(), T.SCALE
def d2_of(P, h):
    p0 = torch.tensor((P - C) / S, dtype=torch.float32, device='cuda')
    _, n0 = T.sdf_normal(m, p0)
    tg = torch.cross(n0, torch.randn_like(n0), dim=-1); tg = tg / tg.norm(dim=-1, keepdim=True)
    q = torch.cat([p0 + tg * h / S, p0 - tg * h / S]); sq, nq = T.sdf_normal(m, q); q = q - sq[:, None] * nq
    _, nq = T.sdf_normal(m, q)
    return (nq[:len(p0)] + nq[len(p0):] - 2 * n0).pow(2).sum(-1).cpu().numpy()
hull = V[(V[:, 0] > 35) & (V[:, 0] < 55) & (V[:, 2] > 6) & (V[:, 2] < 10) & (np.abs(V[:, 1]) > 8)]
sets = {"hull sides x35-55 z6-10": hull[rng.choice(len(hull), 20000)], "all surface": V[rng.choice(len(V), 20000)]}
for h in (0.5, 1.0):
    for k, P in sets.items():
        d = d2_of(P, h); c2 = 0.01
        print(f"h {h} m  {k:26s}: d2 median {np.median(d):.4f}  p90 {np.percentile(d, 90):.4f}  angle-change median {np.degrees(np.sqrt(np.median(d))):.1f} deg  "
              f"robust loss mean {np.mean(d / (d + c2)):.3f}")
