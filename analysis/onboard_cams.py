"""On-board cameras (inside the box): run11 SDF at the camera, height, scene."""
import sys, json, numpy as np, torch
from pathlib import Path
from collections import defaultdict
import tools_shipsdf as T
cams = T.read_cameras(Path("work-rs-data2/control-mesh-ba12"))
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.5)
ck = torch.load("work-rs-data2/shipsdf/run11/model.pt", weights_only=False, map_location=dev)
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
names = [c["name"] for c in cams]; C = np.array([-c["R"].T @ c["t"] for c in cams])
lo, hi = np.array([0, -13, 4.6]), np.array([104, 13, 40])
inb = np.all(C > lo, 1) & np.all(C < hi, 1) & (np.abs(C[:, 1]) < 11)
with torch.no_grad():
    s = (m.sdf((torch.tensor(C[inb], dtype=torch.float32, device=dev) - T.CENTER.to(dev)) / T.SCALE) * T.SCALE).cpu().numpy()
grp = defaultdict(list)
for n, c, v in zip(np.array(names)[inb], C[inb], s):
    key = n.rsplit("_", 1)[0] if "_s0" in n else n
    grp[key].append((c, v))
print(f"{inb.sum()} cameras inside the ship box (|y| < 11)")
print(f"{'scene':42s} {'n':>3s}   x range       y range      z range    sdf at camera (m): min / median / max")
for k, L in sorted(grp.items(), key=lambda kv: np.mean([c[0] for c, _ in kv[1]])):
    P = np.array([c for c, _ in L]); v = np.array([x for _, x in L])
    print(f"{k[:42]:42s} {len(L):3d}  {P[:,0].min():5.1f}-{P[:,0].max():5.1f}  {P[:,1].min():5.1f}-{P[:,1].max():5.1f}  {P[:,2].min():5.1f}-{P[:,2].max():5.1f}   {v.min():+6.2f} / {np.median(v):+6.2f} / {v.max():+6.2f}")
