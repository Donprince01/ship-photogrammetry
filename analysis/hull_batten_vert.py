"""Hull waviness: |third difference| of the SDF along the ship over 3 m (h = 1 m) at hull-side surface points, per side."""
import sys, numpy as np, torch
import tools_shipsdf as T, tools_sil_eval as E
torch.cuda.set_per_process_memory_fraction(0.15)
run, mesh = sys.argv[1], sys.argv[2]
ck = torch.load(run + '/model.pt', weights_only=False, map_location='cuda')
ck['model'].setdefault('bend', torch.zeros(3, device='cuda')); ck['model'].setdefault('cam_rot', torch.zeros(ck['n_img'], 3, device='cuda'))
m = T.ShipSDF(ck['n_img'], ck['box_lo'], ck['box_hi']).cuda(); m.load_state_dict(ck['model']); m.grid.n_active = 16
V, F = E.read_obj(run + '/' + mesh, False)
rng = np.random.default_rng(0); C, S = T.CENTER.numpy(), T.SCALE
out = []
for side, sgn in (("port", 1), ("stbd", -1)):
    P = V[(V[:, 0] > 15) & (V[:, 0] < 75) & (V[:, 2] > 5.5) & (V[:, 2] < 10) & (sgn * V[:, 1] > 7)]
    P = P[rng.choice(len(P), min(len(P), 30000), replace=False)]
    p0 = torch.tensor((P - C) / S, dtype=torch.float32, device='cuda')
    _, n0 = T.sdf_normal(m, p0)
    tg = torch.tensor([0, 0, 1.0], device="cuda") - n0[:, 2:3] * n0; keep = tg.norm(dim=-1) > 0.6
    p0, tg = p0[keep], tg[keep] / tg[keep].norm(dim=-1, keepdim=True)
    with torch.no_grad():
        s = torch.stack([m.sdf(p0 + tg * (k / S)) for k in (1.5, 0.5, -0.5, -1.5)]) * S
    d = (s[0] - 3 * s[1] + 3 * s[2] - s[3]).abs().cpu().numpy() * 100
    out.append(f"{side} median {np.median(d):.1f} / p90 {np.percentile(d, 90):.1f} cm")
print(f"[{run.split('/')[-1]}] hull waviness up the side (3 m vertical batten, x 15-75, z 5.5-10): " + "; ".join(out))
