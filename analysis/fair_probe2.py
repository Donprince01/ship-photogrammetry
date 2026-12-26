"""Third difference of the SDF along a surface tangent line (points at +-0.5h, +-1.5h): f''' h^3, zero for any constant curvature."""
import sys, numpy as np, torch
import tools_shipsdf as T, tools_sil_eval as E
torch.cuda.set_per_process_memory_fraction(0.15)
ck = torch.load(sys.argv[1] + '/model.pt', weights_only=False, map_location='cuda')
ck['model'].setdefault('bend', torch.zeros(3, device='cuda')); ck['model'].setdefault('cam_rot', torch.zeros(ck['n_img'], 3, device='cuda'))
m = T.ShipSDF(ck['n_img'], ck['box_lo'], ck['box_hi']).cuda(); m.load_state_dict(ck['model']); m.grid.n_active = 16
V, F = E.read_obj(sys.argv[1] + '/sdf_mesh.obj', False)
rng = np.random.default_rng(0); C, S = T.CENTER.numpy(), T.SCALE
def d3_of(P, h, along=None):
    p0 = torch.tensor((P - C) / S, dtype=torch.float32, device='cuda')
    _, n0 = T.sdf_normal(m, p0)
    a = torch.randn_like(n0) if along is None else torch.tensor(along, dtype=torch.float32, device='cuda').expand_as(n0)
    tg = torch.cross(n0, a, dim=-1); tg = tg / tg.norm(dim=-1, keepdim=True)
    with torch.no_grad():
        s = torch.stack([m.sdf(p0 + tg * (k * h / S)) for k in (1.5, 0.5, -0.5, -1.5)]) * S
    return (s[0] - 3 * s[1] + 3 * s[2] - s[3]).abs().cpu().numpy() * 100
hull = V[(V[:, 0] > 35) & (V[:, 0] < 55) & (V[:, 2] > 6) & (V[:, 2] < 10) & (np.abs(V[:, 1]) > 8)]
heli = V[(V[:, 0] > 80) & (V[:, 0] < 92) & (np.abs(V[:, 1]) < 5) & (V[:, 2] > 14)]
sets = {"hull sides x35-55 z6-10": hull[rng.choice(len(hull), 20000)], "helideck (flat)": heli[rng.choice(len(heli), 20000)], "all surface": V[rng.choice(len(V), 20000)]}
for h in (0.25, 0.5, 1.0):
    for k, P in sets.items():
        d = d3_of(P, h)
        print(f"h {h:4} m  {k:24s}: |d3| median {np.median(d):5.2f} cm  p75 {np.percentile(d, 75):5.2f}  p90 {np.percentile(d, 90):6.2f}")
d = d3_of(sets["hull sides x35-55 z6-10"], 1.0, along=[0, 0, 1.0]); print(f"hull, probe line horizontal (along the ship), h 1 m: median {np.median(d):.2f} cm, p90 {np.percentile(d, 90):.2f}")
d = d3_of(sets["hull sides x35-55 z6-10"], 1.0, along=[1.0, 0, 0]); print(f"hull, probe line vertical, h 1 m: median {np.median(d):.2f} cm, p90 {np.percentile(d, 90):.2f}")
