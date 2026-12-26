"""Held-out automatic point error against the distance to the nearest trained automatic point."""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.06)
f = sys.argv[1]; runs = sys.argv[2:]
rows = list(csv.DictReader(open(f, encoding="utf-8")))
idx = np.array([int(r["point"].split()[-1]) for r in rows]); X = np.array([[float(r[c]) for c in "xyz"] for r in rows])
H, Tr = X[idx % 5 == 0], X[idx % 5 != 0]
gap = np.array([np.linalg.norm(Tr - h, axis=1).min() for h in H])
bins = [(0, 0.3), (0.3, 0.6), (0.6, 1.2), (1.2, 99)]
for run in runs:
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    with torch.no_grad():
        d = np.abs((m.sdf((torch.tensor(H, dtype=torch.float32, device=dev) - T.CENTER.to(dev)) / T.SCALE) * T.SCALE * 100).cpu().numpy())
    print(run, " | ".join(f"gap {a}-{b} m: n {int(((gap >= a) & (gap < b)).sum())} |d| med {np.median(d[(gap >= a) & (gap < b)]):.1f}" for a, b in bins if ((gap >= a) & (gap < b)).sum()))
# detail for the last run: held-out points far from trained ones
with torch.no_grad():
    P = torch.tensor(H, dtype=torch.float32, device=dev); c0 = T.CENTER.to(dev)
    s = (m.sdf((P - c0) / T.SCALE) * T.SCALE * 100).cpu().numpy()
    g = torch.stack([m.sdf((P + 0.05 * e - c0) / T.SCALE) - m.sdf((P - 0.05 * e - c0) / T.SCALE) for e in torch.eye(3, device=dev)], -1)
    g = (g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6)).cpu().numpy()
reg = np.array([r["region"] for r in rows])[idx % 5 == 0]
far = np.where(gap >= 0.6)[0]
print(f"far held-out points (gap >= 0.6 m): {len(far)}; signed median {np.median(s[far]):+.1f}")
for i in far[np.argsort(-np.abs(s[far]))]:
    print(f"  {reg[i]:13s} x {H[i,0]:6.2f} y {H[i,1]:6.2f} z {H[i,2]:5.2f} gap {gap[i]:.2f}  sdf {s[i]:+5.1f}  normal {np.round(g[i], 1)}")
