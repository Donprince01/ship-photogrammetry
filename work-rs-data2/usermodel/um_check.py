import sys, numpy as np
sys.path.insert(0, "work-rs-data2/usermodel"); sys.path.insert(0, ".")
from um_load import load
from tools_shipsdf_sections import cut, env
V, F, G, names = load()
gid = {n.split("|")[2]: i for i, n in enumerate(names)}
def sel(ids):
    s = np.isin(G, [gid[i] for i in ids]); return F[s]
hullA = ["70816773-730c-463f-b735-9f92e41f481d", "26369e2b-afd1-408f-9426-a0681e1b7546"]   # area 501.5
hullB = ["f51859e5-c86c-4f99-bd6b-982b16ebd1a7", "eedbaea5-90f0-47d8-84d3-f17756635f43"]   # area 491.4
cont = [n.split("|")[2] for n in names if n.startswith("Container_ship")]
nord = [n.split("|")[2] for n in names if n.startswith("Layer_01_NORDIC")]
dz = 100.0; z0 = -3000.0; nz = 120
for x in (8000, 12000, 16000, 20000, 25000, 30000, 35000, 40000, 45000, 50000):
    rows = {}
    for lab, ids in (("A", hullA), ("B", hullB), ("C", cont)):
        _, pts = cut(V, sel(ids), 0, float(x))
        if len(pts):
            mx, mn = env(pts, 1, z0, dz, nz)
            rows[lab] = mx
        else:
            rows[lab] = np.full(nz, -np.inf)
    zs = z0 + dz * np.arange(nz)
    okA = np.isfinite(rows["A"]); okB = np.isfinite(rows["B"]); okC = np.isfinite(rows["C"])
    dAB = np.abs(rows["A"] - rows["B"])[okA & okB]
    out = (rows["C"] > np.where(okA, rows["A"], -1e9) + 5) & okC
    print(f"x {x:6d}: hull A z {zs[okA].min() if okA.any() else 0:6.0f}..{zs[okA].max() if okA.any() else 0:6.0f} "
          f"B z {zs[okB].min() if okB.any() else 0:6.0f}..{zs[okB].max() if okB.any() else 0:6.0f} | A-B half-breadth diff max {dAB.max() if len(dAB) else -1:6.0f} mean {dAB.mean() if len(dAB) else -1:5.0f} "
          f"| container rows {okC.sum():3d}, outside hull A {out.sum():3d}" + (f" (z {zs[out].min():.0f}..{zs[out].max():.0f}, by up to {np.max((rows['C']-np.where(okA, rows['A'], 0))[out]):.0f})" if out.any() else ""))
