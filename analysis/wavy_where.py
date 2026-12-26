"""Where is a run's hull wavier than another's? Third difference along the ship (as hull_batten.py) at the same hull points
(taken from run A's mesh), for runs A and B, binned by x; plus the distance to the nearest trained automatic point.
usage: wavy_where.py runA runB auto.csv"""
import sys, csv, numpy as np, torch
import tools_shipsdf as T, tools_sil_eval as E
torch.cuda.set_per_process_memory_fraction(0.06)
ra, rb, f = sys.argv[1], sys.argv[2], sys.argv[3]
def load(run):
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location='cuda')
    ck['model'].setdefault('bend', torch.zeros(3, device='cuda')); ck['model'].setdefault('cam_rot', torch.zeros(ck['n_img'], 3, device='cuda'))
    m = T.ShipSDF(ck['n_img'], ck['box_lo'], ck['box_hi']).cuda(); m.load_state_dict(ck['model']); m.grid.n_active = 16; m.eval(); return m
ma, mb = load(ra), load(rb)
V, F = E.read_obj(f"work-rs-data2/shipsdf/{ra}/sdf_final.obj", False)
rows = [r for r in csv.DictReader(open(f, encoding="utf-8")) if int(r["point"].split()[-1]) % 5 != 0]
A = np.array([[float(r[c]) for c in "xyz"] for r in rows])
rng = np.random.default_rng(0); C, S = T.CENTER.numpy(), T.SCALE
for side, sgn in (("port", 1), ("stbd", -1)):
    P = V[(V[:, 0] > 15) & (V[:, 0] < 75) & (V[:, 2] > 5.5) & (V[:, 2] < 10) & (sgn * V[:, 1] > 7)]
    P = P[rng.choice(len(P), min(len(P), 30000), replace=False)]
    p0 = torch.tensor((P - C) / S, dtype=torch.float32, device='cuda')
    _, n0 = T.sdf_normal(ma, p0)
    tg = torch.tensor([1.0, 0, 0], device='cuda') - n0[:, :1] * n0; keep = tg.norm(dim=-1) > 0.6
    p0, tg = p0[keep], tg[keep] / tg[keep].norm(dim=-1, keepdim=True); Pk = P[keep.cpu().numpy()]
    out = {}
    for name, m in ((ra, ma), (rb, mb)):
        with torch.no_grad():
            s = torch.stack([m.sdf(p0 + tg * (k / S)) for k in (1.5, 0.5, -0.5, -1.5)]) * S
        out[name] = (s[0] - 3 * s[1] + 3 * s[2] - s[3]).abs().cpu().numpy() * 100
    gap = np.array([np.linalg.norm(A - q, axis=1).min() for q in Pk[::10]]); da, db = out[ra][::10], out[rb][::10]
    print(f"{side}: p90 {ra} {np.percentile(out[ra], 90):.1f} / {rb} {np.percentile(out[rb], 90):.1f} cm")
    for a, b in ((0, 0.4), (0.4, 0.8), (0.8, 1.6), (1.6, 99)):
        s_ = (gap >= a) & (gap < b)
        if s_.sum():
            print(f"   nearest trained point {a}-{b} m: n {s_.sum():5d}  p90 {ra} {np.percentile(da[s_], 90):5.1f}  {rb} {np.percentile(db[s_], 90):5.1f}")
    xs = Pk[:, 0]
    print("   by x (p90 " + ra + " / " + rb + "): " + "  ".join(f"{x0}-{x0+10}: {np.percentile(out[ra][(xs>=x0)&(xs<x0+10)],90):.1f}/{np.percentile(out[rb][(xs>=x0)&(xs<x0+10)],90):.1f}" for x0 in range(15, 75, 10)))
    zs = Pk[:, 2]
    print("   by z (p90 " + ra + " / " + rb + "): " + "  ".join(f"{z0}-{z0+1.5}: {np.percentile(out[ra][(zs>=z0)&(zs<z0+1.5)],90):.1f}/{np.percentile(out[rb][(zs>=z0)&(zs<z0+1.5)],90):.1f}" for z0 in (5.5, 7.0, 8.5)))
