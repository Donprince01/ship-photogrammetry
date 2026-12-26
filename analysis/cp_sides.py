"""Signed distance of a run's field at the user's control points on the outer sides (|y| > 6), and at their mirror points."""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.06)
rows = [r for r in csv.DictReader(open("work-rs-data2/control-mesh-ba12/ba-points.csv", encoding="utf-8"))]
rows = [r for r in rows if abs(float(r["y"])) > 6]
X = torch.tensor([[float(r[k]) for k in "xyz"] for r in rows], dtype=torch.float32, device=dev)
for run in sys.argv[1].split(","):
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    with torch.no_grad():
        f = lambda P: (m.sdf((P - T.CENTER.to(dev)) / T.SCALE) * T.SCALE * 100).cpu().numpy()
        a = f(X); b = f(X * torch.tensor([1.0, -1.0, 1.0], device=dev))
    print(f"{run}: user control points with |y| > 6 (sdf cm; negative = inside the model)")
    for r, u, v in sorted(zip(rows, a, b), key=lambda t: float(t[0]["x"])):
        print(f"   {r['point']:>4s}  x {float(r['x']):6.2f} y {float(r['y']):+6.2f} z {float(r['z']):6.2f}   at point {u:+6.1f}   at mirror {v:+6.1f}")
