"""Is the prior (union, photos cannot dig into it) what keeps the model fat at points it bulges past?
For every point: run sdf (union), network-only sdf, prior sdf (cm). usage: prior_at_points.py run auto.csv [--held]"""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.06)
run, f = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(f, encoding="utf-8")))
if "--held" in sys.argv:
    rows = [r for r in rows if int(r["point"].split()[-1]) % 5 == 0]
X = torch.tensor([[float(r[k]) for k in "xyz"] for r in rows], dtype=torch.float32, device=dev)
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
p = (X - T.CENTER.to(dev)) / T.SCALE
with torch.no_grad():
    s = (m.sdf(p) * T.SCALE * 100).cpu().numpy()
    pr = (m.prior_sdf(p) * T.SCALE * 100).cpu().numpy() if hasattr(m, "prior_grid") else np.full(len(rows), np.inf)
reg = np.array([r["region"] for r in rows])
fat = s < -5
print(f"{run}: {len(rows)} points; {fat.sum()} with the model > 5 cm past them; prior within 5 cm of the union there: {(pr[fat] < s[fat] + 5).sum()}")
print(f"prior sdf at all points: median {np.median(pr):.0f} cm, min {pr.min():.0f}; points inside the prior (pr < 0): {(pr < 0).sum()}")
for i in np.argsort(s)[:25]:
    if s[i] > -5: break
    print(f"  {rows[i]['point']:9s} {reg[i]:13s} x {X[i,0]:6.2f} y {X[i,1]:6.2f} z {X[i,2]:5.2f}  union {s[i]:+6.1f}  prior {pr[i]:+6.1f}")
