import sys, numpy as np
sys.path.insert(0, "work-rs-data2/usermodel"); sys.path.insert(0, ".")
from um_load import load
from tools_shipsdf_sections import cut, env
V, F, G, names = load()
nord = [i for i, n in enumerate(names) if n.startswith("Layer_01_NORDIC")]
up = [i for i, n in enumerate(names) if n.split("|")[2] in ("084fed7b-5bbf-4e04-b0ea-aa09846164db", "43368326-d334-4b0a-9e9e-7669f8345abd")]
z0, dz, nz = 9000.0, 250.0, 30
zs = z0 + dz * np.arange(nz)
for x in (64000, 70000, 76000, 82000, 88000, 94000):
    line = []
    for lab, ids in (("NORDIC", nord), ("upper side", up)):
        _, pts = cut(V, F[np.isin(G, ids)], 0, float(x))
        mx = env(pts, 1, z0, dz, nz)[0] if len(pts) else np.full(nz, -np.inf)
        line.append(mx)
    print(f"x {x}: " + "  ".join(f"z{z:.0f}: {a if np.isfinite(a) else 0:5.0f}/{b if np.isfinite(b) else 0:5.0f}" for z, a, b in zip(zs, *line) if 11500 <= z <= 14500))
