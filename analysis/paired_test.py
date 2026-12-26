"""Paired comparison of runs on points none of them trained on: per point |d| differences, wins, bootstrap 90 % interval.
usage: paired_test.py "runA,runB,..." pts1.csv [pts2.csv ...]"""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
runs = sys.argv[1].split(","); files = sys.argv[2:]
rows = [r for f in files for r in csv.DictReader(open(f, encoding="utf-8"))]
X = torch.tensor([[float(r[k]) for k in "xyz"] for r in rows], dtype=torch.float32, device=dev)
D = []
for run in runs:
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    with torch.no_grad():
        D.append((m.sdf((X - T.CENTER.to(dev)) / T.SCALE) * T.SCALE * 100).cpu().numpy())
    del m, ck; torch.cuda.empty_cache()
A = np.abs(np.array(D)); rng = np.random.default_rng(0); n = len(rows)
print(f"{n} points; |d| capped at 30 cm for the means (a few points may be wrong)")
Ac = np.minimum(A, 30)
for i in range(len(runs)):
    for j in range(i + 1, len(runs)):
        d = Ac[j] - Ac[i]; bs = [d[rng.integers(0, n, n)].mean() for _ in range(4000)]
        print(f"{runs[j]} - {runs[i]}: mean {d.mean():+5.2f} cm  (90 % {np.percentile(bs, 5):+5.2f} .. {np.percentile(bs, 95):+5.2f})  "
              f"better at {np.sum(d < -0.5):2d}, worse at {np.sum(d > 0.5):2d}, within 0.5 cm at {np.sum(np.abs(d) <= 0.5):2d}")
reg = np.array([r["region"] for r in rows])
print("per region mean |d| (capped): " + " ".join(f"{r:>7s}" for r in runs))
for g in sorted(set(reg)):
    k = reg == g; print(f"   {g:14s} n {k.sum():2d}  " + " ".join(f"{Ac[i][k].mean():7.1f}" for i in range(len(runs))))
