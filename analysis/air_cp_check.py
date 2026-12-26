import numpy as np
from pathlib import Path
import tools_shipsdf as T
z = np.load("work-rs-data2/usermodel/prior_12cl_m15.npz"); A = z["air"]; org = z["org"]; st = float(z["step"]); n = np.array(A.shape)
pts = T.read_ba_points(Path("work-rs-data2/control-mesh-ba12")); names = list(pts); P = np.array(list(pts.values()))
for r in (0.0, 0.2, 0.4):
    hit = []
    for nm, p in zip(names, P):
        lo = np.floor((p - r - org) / st).astype(int); hi = np.ceil((p + r - org) / st).astype(int)
        lo = np.clip(lo, 0, n - 1); hi = np.clip(hi, 0, n - 1)
        if A[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1].any(): hit.append(nm)
    print(f"control points with deck air within {r} m: {hit}")
