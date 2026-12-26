import sys, numpy as np, torch
import torch.nn.functional as Fn
from pathlib import Path
import tools_shipsdf as T
z = np.load("work-rs-data2/usermodel/prior_12cl_m15.npz"); G = torch.tensor(z["grid"].astype(np.float32)); org = z["org"]; st = float(z["step"]); n = np.array(G.shape)
pts = T.read_ba_points(Path("work-rs-data2/control-mesh-ba12"))
names = list(pts.keys()); P = np.array(list(pts.values()))
g = torch.tensor((P - org) / ((n - 1) * st) * 2 - 1, dtype=torch.float32)
v = Fn.grid_sample(G.permute(2, 1, 0)[None, None], g[None, :, None, None, :], align_corners=True, padding_mode="border").view(-1).numpy()
o = np.argsort(v)
print("control points closest to / inside the prior (prior SDF m, negative = inside):")
for i in o[:12]: print(f"  {names[i]:>4}  {P[i].round(2)}  {v[i]:+.2f}")
print(f"{(v < 0.05).sum()} of {len(v)} control points within 5 cm of or inside the prior")
