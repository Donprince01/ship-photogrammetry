"""List held-out automatic points (index % 5 == 0) with large |sdf| in the given runs. usage: held_worst.py auto.csv thr_cm run..."""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
f, thr, runs = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
rows = [r for r in csv.DictReader(open(f, encoding="utf-8")) if int(r["point"].split()[-1]) % 5 == 0]
X = torch.tensor([[float(r[k]) for k in "xyz"] for r in rows], dtype=torch.float32, device=dev)
D = []
for run in runs:
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    with torch.no_grad():
        D.append((m.sdf((X - T.CENTER.to(dev)) / T.SCALE) * T.SCALE * 100).cpu().numpy())
D = np.array(D)
o = np.argsort(-np.abs(D[-1]))
print("idx   region          x      y      z  views scenes rms_px sigma loso | " + " ".join(f"{r:>6s}" for r in runs))
for i in o:
    if abs(D[-1][i]) < thr: break
    r = rows[i]
    print(f"{r['point'].split()[-1]:>4s}  {r['region']:13s} {float(r['x']):6.2f} {float(r['y']):6.2f} {float(r['z']):6.2f}  {r['views']:>4s} {r['scenes']:>5s} {r['rms_px']:>6s} {r['sigma_cm']:>5s} {r['loso_cm']:>5s} | " + " ".join(f"{d[i]:+6.1f}" for d in D))
