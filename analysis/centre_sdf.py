import sys, numpy as np, torch
import tools_shipsdf as T
ck = torch.load(sys.argv[1], weights_only=False, map_location='cuda')
model = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to('cuda'); model.load_state_dict(ck["model"]); model.eval()
P, sig, op, oc = T.load_ties('work-rs-data2/control-mesh-ba12', ck['names'], ck['box_lo'], ck['box_hi'])
P = torch.as_tensor(np.asarray(P), dtype=torch.float32, device='cuda'); sig = torch.as_tensor(np.asarray(sig), dtype=torch.float32, device='cuda')
C, S = T.CENTER.to('cuda'), T.SCALE
def ev(asym):
    model.asym_on = asym
    with torch.no_grad():
        s = torch.cat([model.sdf((P[k:k+50000] - C) / S) for k in range(0, len(P), 50000)]) * S
    n = torch.cat([T.sdf_normal(model, (P[k:k+20000] - C) / S)[1] for k in range(0, len(P), 20000)])
    return s, n
for asym in (True, False):
    s, n = ev(asym)
    good = (s.abs() < 0.8) & (sig < 0.15) & (P[:, 1].abs() > 3)
    print(f"--- {'full model' if asym else 'symmetric part only'}: {int(good.sum())} precise ties within 0.8 m of walls")
    print("   region                  port ties  stbd ties   -> centreline shift   (n port/stbd)")
    def region(lab, m):
        p = good & m & (n[:, 1] > 0.7) & (P[:, 1] > 0); q = good & m & (n[:, 1] < -0.7) & (P[:, 1] < 0)
        if p.sum() < 15 or q.sum() < 15: print(f"   {lab:24s} too few ties ({int(p.sum())}/{int(q.sum())})"); return None
        mp, mq = s[p].median().item(), s[q].median().item()
        print(f"   {lab:24s} {mp*100:+7.1f} cm {mq*100:+8.1f} cm   -> {((mp - mq) / 2)*100:+6.1f} cm   ({int(p.sum())}/{int(q.sum())})")
        return (mp - mq) / 2
    X, Z = P[:, 0], P[:, 2]
    region("all walls", torch.ones_like(X, dtype=torch.bool))
    for z0, z1, lab in ((4.6, 10.5, "hull side z<10.5"), (10.5, 40, "above z 10.5")):
        for x0 in range(0, 100, 12):
            region(f"{lab} x {x0}-{x0+12}", (X > x0) & (X < x0 + 12) & (Z > z0) & (Z < z1))
