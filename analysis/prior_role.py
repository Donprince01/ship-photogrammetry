"""At the automatic points: is the model's surface there set by the network or by the user-model prior (union)?
signed cm (negative = point inside), per region: union / net alone / prior alone, and how many points the prior
makes inside (prior < 0 at the point while the net alone has it outside)."""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
files = [a for a in sys.argv[1:] if a.endswith(".csv")]; runs = [a for a in sys.argv[1:] if not a.endswith(".csv")]
rows = [r for f in files for r in csv.DictReader(open(f, encoding="utf-8"))]
X = torch.tensor([[float(r[k]) for k in "xyz"] for r in rows], dtype=torch.float32, device=dev)
reg = np.array([r["region"] for r in rows]); held = np.array([int(r["point"].split()[-1]) % 5 == 0 for r in rows])
for run in runs:
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    p = (X - T.CENTER.to(dev)) / T.SCALE
    with torch.no_grad():
        u = (m.sdf(p) * T.SCALE * 100).cpu().numpy(); n = (m.net_sdf(p) * T.SCALE * 100).cpu().numpy()
        pr = (m.prior_sdf(p) * T.SCALE * 100).cpu().numpy()
    pr = np.where(np.isfinite(pr), pr, 999)
    print(f"{run}: points where the prior decides (prior < net): {(pr < n).sum()} of {len(n)}; prior puts the point inside while the net alone does not: {((pr < 0) & (n >= 0)).sum()}")
    for g in sorted(set(reg)):
        s = reg == g
        print(f"   {g:14s} n {s.sum():3d}  union {np.median(u[s]):+6.1f}  net {np.median(n[s]):+6.1f}  prior {np.median(np.clip(pr[s],-999,999)):+6.1f}  prior decides {int((pr[s] < n[s]).sum()):3d}")
