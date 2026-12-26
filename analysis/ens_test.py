"""Does averaging the SDF of several runs beat each run on points none of them trained on?
usage: ens_test.py "runA,runB,..." pts1.csv [pts2.csv ...]   (all points of the csv files are used)"""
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
D = np.array(D)
def st(d): a = np.abs(d); return f"|d| median {np.median(a):5.2f}  mean {a.mean():5.2f}  p90 {np.percentile(a, 90):5.1f}  signed median {np.median(d):+5.2f}"
print(f"{len(rows)} points from {', '.join(files)}")
for run, d in zip(runs, D): print(f"{run:>10s}: {st(d)}")
for k in range(2, len(runs) + 1):
    sub = runs[-k:]; e = D[-k:].mean(0)
    print(f"{'mean of ' + '+'.join(sub):>10s}: {st(e)}")
med = np.median(D[-3:], 0) if len(runs) >= 3 else None
if med is not None: print(f"{'median of last 3':>10s}: {st(med)}")
# how much of the error is shared: correlation of the runs' signed errors
c = np.corrcoef(D); print("correlation of signed errors between runs:\n" + "\n".join(f"{r:>8s} " + " ".join(f"{v:5.2f}" for v in row) for r, row in zip(runs, c)))
print("spread between runs per point (std, cm): median %.2f  p90 %.2f" % (np.median(D.std(0)), np.percentile(D.std(0), 90)))
