"""Like side_bias.py but on ALL points of a file (for an independent set), split by x thirds and height.
positive = point outside the model. usage: side_bias2.py csv run..."""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.06)
f = sys.argv[1]; runs = sys.argv[2:]
rows = list(csv.DictReader(open(f, encoding="utf-8")))
X = torch.tensor([[float(r[c]) for c in "xyz"] for r in rows], dtype=torch.float32, device=dev)
for run in runs:
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    with torch.no_grad():
        c0 = T.CENTER.to(dev)
        d = (m.sdf((X - c0) / T.SCALE) * T.SCALE * 100).cpu().numpy()
        g = torch.stack([m.sdf((X + 0.05 * e - c0) / T.SCALE) - m.sdf((X - 0.05 * e - c0) / T.SCALE) for e in torch.eye(3, device=dev)], -1)
        g = (g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6)).cpu().numpy()
    x = X[:, 0].cpu().numpy(); y = X[:, 1].cpu().numpy(); z = X[:, 2].cpu().numpy()
    print(f"{run}: bend b = {ck['model']['bend'].cpu().numpy()}")
    for name, sel in (("port out", (y > 0) & (g[:, 1] > 0.7)), ("stbd out", (y < 0) & (g[:, 1] < -0.7))):
        for xname, xs in (("x<40", x < 40), ("40-70", (x >= 40) & (x < 70)), ("x>=70", x >= 70)):
            for zname, zs in (("z<12", z < 12), ("z>=12", z >= 12)):
                s = sel & xs & zs
                if s.sum():
                    print(f"  {name} {xname:6s} {zname:6s} n {int(s.sum()):3d}  signed median {np.median(d[s]):+5.1f} cm  mean {d[s].mean():+5.1f}")
