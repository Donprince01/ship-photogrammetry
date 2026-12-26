"""Distance of each run's surface to the automatic control points, per region (signed: negative = point inside the solid,
i.e. the model bulges out past it). usage: auto_eval.py <auto.csv> run... [--holdout 5]  (holdout k: only points with index % k == 0)"""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
args = [a for a in sys.argv[1:] if not a.startswith("--")]
hold = int(sys.argv[sys.argv.index("--holdout") + 1]) if "--holdout" in sys.argv else 0
if hold:
    args = [a for a in args if a != str(hold)]
f, runs = args[0], args[1:]
rows = list(csv.DictReader(open(f, encoding="utf-8")))
if hold:
    rows = [r for r in rows if int(r["point"].split()[-1]) % hold == 0]
X = torch.tensor([[float(r[k]) for k in "xyz"] for r in rows], dtype=torch.float32, device=dev)
reg = np.array([r["region"] for r in rows])
print(f"{len(rows)} automatic points" + (f" (held out: index % {hold} == 0)" if hold else ""))
for run in runs:
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    with torch.no_grad():
        d = (m.sdf((X - T.CENTER.to(dev)) / T.SCALE) * T.SCALE * 100).cpu().numpy()
    print(f"{run}: all  |d| median {np.median(np.abs(d)):5.1f} cm, p90 {np.percentile(np.abs(d), 90):5.1f}, signed median {np.median(d):+5.1f}")
    for g in sorted(set(reg)):
        s = reg == g
        print(f"   {g:12s} n {int(s.sum()):3d}  |d| median {np.median(np.abs(d[s])):5.1f}  p90 {np.percentile(np.abs(d[s]), 90):5.1f}  signed median {np.median(d[s]):+5.1f}")
