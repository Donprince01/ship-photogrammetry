"""Prior SDF, network SDF and union SDF (cm) at points from a CSV (x,y,z columns) and at chosen control points."""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
run, f = sys.argv[1], sys.argv[2]; cps = sys.argv[3].split(",") if len(sys.argv) > 3 else []
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
rows = [(r["point"], [float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f, encoding="utf-8"))]
bp = T.read_ba_points("work-rs-data2/control-mesh-ba12")
rows += [(k, list(v)) for k, v in bp.items() if k.split()[-1] in cps]
X = torch.tensor([r[1] for r in rows], dtype=torch.float32, device=dev)
with torch.no_grad():
    p = (X - T.CENTER.to(dev)) / T.SCALE
    u = (m.sdf(p) * T.SCALE * 100).cpu().numpy(); n = (m.net_sdf(p) * T.SCALE * 100).cpu().numpy(); pr = (m.prior_sdf(p) * T.SCALE * 100).cpu().numpy()
print(f"{'point':10s} {'x':>6s} {'y':>6s} {'z':>6s}   union  network  prior (cm; negative = point inside the solid)")
for (k, x), a, b, c in zip(rows, u, n, pr):
    print(f"{k:10s} {x[0]:6.2f} {x[1]:6.2f} {x[2]:6.2f}  {a:6.1f}  {b:7.1f}  {c:6.1f}")
auto = np.array([not k.startswith("point") for k, _ in rows])
print(f"auto points: union median {np.median(u[auto]):.1f}, network median {np.median(n[auto]):.1f}, prior median {np.median(pr[auto]):.1f} cm; "
      f"prior < 0 at {int((pr[auto] < 0).sum())} of {int(auto.sum())}")
