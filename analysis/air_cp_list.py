import json, numpy as np
from pathlib import Path
import tools_shipsdf as T
tf = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
s, R, t = float(tf["s"]), np.array(tf["R"]), np.array(tf["t"]); to_rh = lambda X: s * X @ R.T + t
z = np.load("work-rs-data2/usermodel/prior_12cl_m15.npz"); A = z["air"]; org = z["org"]; st = float(z["step"]); n = np.array(A.shape)
pts = T.read_ba_points(Path("work-rs-data2/control-mesh-ba12"))
for nm in ["point %d" % i for i in (26, 33, 34, 36, 37, 38, 39, 40, 41, 62, 63, 64, 65, 66, 67, 73, 74, 75, 76)]:
    p = pts[nm]; r = to_rh(p); i = np.round((p - org) / st).astype(int)
    col = A[i[0], i[1], :]; k = np.flatnonzero(col)
    band = f"air in this column from BA z {org[2] + k.min() * st:.2f} to {org[2] + k.max() * st:.2f} (Rhino {to_rh(org + np.array([0, 0, k.min() * st]) + [p[0] - org[0], p[1] - org[1], 0])[2]:.2f}..)" if len(k) else "no air in this column"
    print(f"{nm:9s} BA {p.round(2)}  Rhino {r.round(2)}  {band}")
