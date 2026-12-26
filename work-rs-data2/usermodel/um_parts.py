import sys, numpy as np
sys.path.insert(0, "work-rs-data2/usermodel")
from um_load import load
V, F, G, names = load()
print(len(V), "vertices", len(F), "faces", len(names), "objects")
T = V[F]
area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 1e6   # m2
for g, n in enumerate(names):
    s = G == g
    P = T[s].reshape(-1, 3)
    lo, hi = P.min(0), P.max(0)
    print(f"{g:3d} {n[:70]:70s} tri {s.sum():8d} area {area[s].sum():8.1f} m2  x {lo[0]:7.0f}..{hi[0]:7.0f} y {lo[1]:6.0f}..{hi[1]:6.0f} z {lo[2]:6.0f}..{hi[2]:6.0f}")
