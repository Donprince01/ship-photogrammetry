"""Worst automatic points for a run (signed SDF in cm; negative = model bulges out past the point)."""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.06)
f, run, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
hold = "--holdout" in sys.argv
rows = list(csv.DictReader(open(f, encoding="utf-8")))
if hold: rows = [r for r in rows if int(r["point"].split()[-1]) % 5 == 0]
X = torch.tensor([[float(r[c]) for c in "xyz"] for r in rows], dtype=torch.float32, device=dev)
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
with torch.no_grad():
    d = (m.sdf((X - T.CENTER.to(dev)) / T.SCALE) * T.SCALE * 100).cpu().numpy()
    g = torch.stack([m.sdf((X + 0.05 * e - T.CENTER.to(dev)) / T.SCALE) - m.sdf((X - 0.05 * e - T.CENTER.to(dev)) / T.SCALE) for e in torch.eye(3, device=dev)], -1)
    g = (g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6)).cpu().numpy()
for i in np.argsort(-np.abs(d))[:k]:
    r = rows[i]
    print(f"{r['point']:9s} {r['region']:13s} x {float(r['x']):6.2f} y {float(r['y']):6.2f} z {float(r['z']):5.2f}  sdf {d[i]:+6.1f} cm  normal {np.round(g[i], 2)}  views {r['views']} shots {r['scenes']} rms {r['rms_px']} sig {r['sigma_cm']} loso {r['loso_cm']}  seed {r['seed']}")
