"""Spikes and pits at trained automatic points: share of 98 directions at radius r where the SDF is negative (inside).
A point on a smooth surface gives about 50 %; a spike tip (the surface reaches out into the air to touch the point) gives
near 0 %, a pit near 100 %. usage: spike_test.py <run> <auto.csv> [r=0.15] [--all] (default: trained points, index % 5 != 0)"""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.12)
run, f = sys.argv[1], sys.argv[2]
r = float(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else 0.15
rows = list(csv.DictReader(open(f, encoding="utf-8")))
if "--all" not in sys.argv:
    rows = [q for q in rows if int(q["point"].split()[-1]) % 5 != 0]
X = torch.tensor([[float(q[k]) for k in "xyz"] for q in rows], dtype=torch.float32, device=dev)
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
g = np.random.default_rng(0).normal(size=(98, 3)); g /= np.linalg.norm(g, axis=1, keepdims=True)
G = torch.tensor(g, dtype=torch.float32, device=dev); c0 = T.CENTER.to(dev)
with torch.no_grad():
    s0 = (m.sdf((X - c0) / T.SCALE) * T.SCALE).cpu().numpy()
    res = {}
    for rr in (r, 2 * r):
        s = []
        for i0 in range(0, len(X), 200):   # chunks, so 1000+ points fit in the small GPU share
            Q = X[i0:i0 + 200, None] + rr * G[None]
            s.append((m.sdf((Q.reshape(-1, 3) - c0) / T.SCALE) * T.SCALE).reshape(len(Q), -1))
        s = torch.cat(s)
        res[rr] = ((s < 0).float().mean(1).cpu().numpy(), s.min(1).values.cpu().numpy(), s.max(1).values.cpu().numpy())
neg, smin, smax = res[r]; neg2 = res[2 * r][0]
reg = np.array([q["region"] for q in rows]); name = np.array([q["point"] for q in rows])
spike = (neg < 0.12) & (neg2 < 0.2); pit = (neg > 0.88) & (neg2 > 0.8)
print(f"{run}: {len(rows)} points; share inside at r {r}: median {np.median(neg):.2f}; spikes {spike.sum()}, pits {pit.sum()}")
print("  share inside at r: " + " ".join(f"{a:.1f}-{a + 0.1:.1f}: {int(((neg >= a) & (neg < a + 0.1 + 1e-9 * (a > 0.85))).sum())}" for a in np.arange(0, 1, 0.1)))
for i in np.where(spike | pit)[0]:
    q = rows[i]
    print(f"  {'spike' if spike[i] else 'pit  '} {name[i]:9s} {reg[i]:13s} x {X[i,0]:6.2f} y {X[i,1]:6.2f} z {X[i,2]:5.2f}  sdf {s0[i]*100:+5.1f}  in {neg[i]:.2f}/{neg2[i]:.2f}  "
          f"search dist {q.get('dist_cm', '?')} cm  views {q['views']}  sigma {q['sigma_cm']}")
