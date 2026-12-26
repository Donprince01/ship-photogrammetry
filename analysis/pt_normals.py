"""Signed SDF (cm) and field normal of a run at automatic points of given regions. usage: pt_normals.py csv run region[,region]"""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.06)
f, run, regs = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
rows = [r for r in csv.DictReader(open(f, encoding="utf-8")) if r["region"] in regs]
X = torch.tensor([[float(r[k]) for k in "xyz"] for r in rows], dtype=torch.float32, device=dev)
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
c0 = T.CENTER.to(dev)
with torch.no_grad():
    s = m.sdf((X - c0) / T.SCALE) * T.SCALE
    h = 0.05
    g = torch.stack([m.sdf((X + h * e - c0) / T.SCALE) - m.sdf((X - h * e - c0) / T.SCALE) for e in torch.eye(3, device=dev)], -1)
    g = g / g.norm(dim=-1, keepdim=True).clamp(min=1e-9)
for r, si, gi in zip(rows, s.cpu().numpy(), g.cpu().numpy()):
    ax = "xyz"[int(np.argmax(abs(gi)))]
    print(f"{r['point']:9s} {r['region']:12s} x {float(r['x']):6.2f} y {float(r['y']):6.2f} z {float(r['z']):6.2f}  sdf {si*100:+6.1f} cm  n ({gi[0]:+.2f},{gi[1]:+.2f},{gi[2]:+.2f}) ~{'+' if gi['xyz'.index(ax)]>0 else '-'}{ax}  views {r['views']}")
