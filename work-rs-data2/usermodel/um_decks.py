"""List the user's model horizontal faces (decks/roofs) above the waterline: level, extent, area, facing up/down, per object."""
import sys, numpy as np
sys.path.insert(0, "work-rs-data2/usermodel")
from um_load import load
V, F, G, names = load()
a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
cr = np.cross(b - a, c - a); ar = 0.5 * np.linalg.norm(cr, axis=1); n = cr / (2 * ar[:, None] + 1e-12)
cz = (a[:, 2] + b[:, 2] + c[:, 2]) / 3
hor = (np.abs(n[:, 2]) > 0.995) & (cz > 5000)
rows = []
for g in np.unique(G[hor]):
    for sgn in (1, -1):
        s = hor & (G == g) & (np.sign(n[:, 2]) == sgn)
        A = ar[s].sum() / 1e6
        if A < 2: continue
        P = np.vstack([a[s], b[s], c[s]])
        zs = np.round(cz[s] / 10) * 10
        zl, cnt = np.unique(zs, return_counts=True)
        rows.append((np.median(cz[s]), names[g].split("|")[0][:14], names[g].split("|")[1][:18], "up" if sgn > 0 else "down", A,
                     P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max(), len(zl)))
rows.sort()
print(f"{'z mm':>7s} {'layer':14s} {'name':18s} face  area m2   x range (m)      y range (m)   levels")
for r in rows:
    print(f"{r[0]:7.0f} {r[1]:14s} {r[2]:18s} {r[3]:4s} {r[4]:7.1f}   {r[5]/1000:6.1f}..{r[6]/1000:6.1f}   {r[7]/1000:6.1f}..{r[8]/1000:6.1f}   {r[9]}")
