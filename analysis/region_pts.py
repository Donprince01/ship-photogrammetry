"""List never-trained points of some regions with each run's signed distance, plus the mirror point's distance
(the same point with y -> -y) to see whether an error is one-sided. usage: region_pts.py runs regions pts.csv..."""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
runs = sys.argv[1].split(","); regs = sys.argv[2].split(","); files = sys.argv[3:]
rows = [r for f in files for r in csv.DictReader(open(f, encoding="utf-8")) if r["region"] in regs]
X = torch.tensor([[float(r[k]) for k in "xyz"] for r in rows], dtype=torch.float32, device=dev)
Xm = X * torch.tensor([1.0, -1.0, 1.0], device=dev)
out = []
for run in runs:
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    with torch.no_grad():
        f = lambda P: (m.sdf((P - T.CENTER.to(dev)) / T.SCALE) * T.SCALE * 100).cpu().numpy()
        out.append((f(X), f(Xm)))
    del m, ck; torch.cuda.empty_cache()
print("point      region          x      y      z views scenes sigma | " + " ".join(f"{r:>13s}" for r in runs) + "   (sdf cm at point / at mirror point)")
for i, r in enumerate(rows):
    print(f"{r['point']:10s} {r['region']:13s} {float(r['x']):6.2f} {float(r['y']):6.2f} {float(r['z']):6.2f} {r['views']:>5s} {r['scenes']:>6s} {r['sigma_cm']:>5s} | "
          + " ".join(f"{a[i]:+6.1f}/{b[i]:+6.1f}" for a, b in out))
