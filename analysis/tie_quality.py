"""How far are BA ties from a run's surface, by track length / depth sigma and region? Are the best ties as good as
control points (then they could be promoted)? usage: tie_quality.py <run>"""
import sys, numpy as np, torch
import tools_shipsdf as T
from tools_sil_eval import read_cameras
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.12)
run = sys.argv[1]
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
names = ck["names"]
P, sig, op, oc = T.load_ties("work-rs-data2/control-mesh-ba12", names, ck["box_lo"], ck["box_hi"])
P = np.asarray(P); sig = np.asarray(sig); op = np.asarray(op); oc = np.asarray(oc)
track = np.bincount(op, minlength=len(P))
with torch.no_grad():
    X = torch.tensor(P, dtype=torch.float32, device=dev)
    d = torch.cat([m.sdf((X[k:k + 100000] - T.CENTER.to(dev)) / T.SCALE) * T.SCALE for k in range(0, len(X), 100000)]).abs().cpu().numpy()
regions = {"helideck/forecastle top": (P[:, 0] > 72) & (P[:, 2] > 16.3) & (P[:, 2] < 17.5),
           "hull sides x15-75 z5-10": (P[:, 0] > 15) & (P[:, 0] < 75) & (P[:, 2] > 5) & (P[:, 2] < 10) & (np.abs(P[:, 1]) > 7.5),
           "wheelhouse x56-70 z18.5-23": (P[:, 0] > 56) & (P[:, 0] < 70) & (P[:, 2] > 18.5) & (P[:, 2] < 23),
           "superstructure sides x40-66 |y|>5 z11-20": (P[:, 0] > 40) & (P[:, 0] < 66) & (np.abs(P[:, 1]) > 5) & (P[:, 2] > 11) & (P[:, 2] < 20),
           "rear superstructure x25-45 z9-17": (P[:, 0] > 25) & (P[:, 0] < 45) & (P[:, 2] > 9) & (P[:, 2] < 17),
           "aft deck x3-25 z7-9": (P[:, 0] > 3) & (P[:, 0] < 25) & (P[:, 2] > 7) & (P[:, 2] < 9)}
print(f"{run}: {len(P)} ties; distance to the surface (cm) median / p75 for ties with")
for nm, r in regions.items():
    row = f"  {nm:42s}"
    for lab, q in (("all", np.ones(len(P), bool)), ("track>=6 sig<=5cm", (track >= 6) & (sig <= 0.05)), ("track>=10 sig<=3cm", (track >= 10) & (sig <= 0.03))):
        s = r & q
        row += f" | {lab}: n {int(s.sum()):5d} {np.median(d[s]) * 100 if s.any() else np.nan:5.1f} / {np.percentile(d[s], 75) * 100 if s.any() else np.nan:5.1f}"
    print(row)
np.savez("C:/Projects/Turva-Photogrammetry/scratch/ties_" + run + ".npz", P=P, sig=sig, track=track, d=d)
