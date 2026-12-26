"""Each side's hull line along the ship: half-breadth per 2.5 m station at fixed heights, from the run's mesh (outermost
surface at that x,z) and from automatic points (|y| > 8, z band). usage: hull_lines.py mesh.obj auto.csv"""
import sys, csv, numpy as np
V = []
with open(sys.argv[1], "rb") as f:
    for line in f:
        if line[:2] == b"v ": V.append(line[2:].split()[:3])
        elif line[:1] == b"f": break
V = np.array(V, dtype=np.float32); x, y, z = V.T
rows = list(csv.DictReader(open(sys.argv[2], encoding="utf-8")))
P = np.array([[float(r[k]) for k in "xyz"] for r in rows])
zs = (6.0, 7.0, 8.0, 9.0, 10.0)
print("mesh half-breadth (outermost vertex within 0.6 m of x and 0.25 m of z): port / stbd / diff cm")
print("   x    " + "".join(f"     z {z0:4.1f}         " for z0 in zs) + "  auto z 7.5-10.5 port/stbd (n)")
for x0 in np.arange(5, 100, 2.5):
    s = f" {x0:5.1f} "
    for z0 in zs:
        k = (np.abs(x - x0) < 0.6) & (np.abs(z - z0) < 0.25)
        p = y[k & (y > 0)].max() if (k & (y > 0)).sum() > 5 else np.nan
        q = -y[k & (y < 0)].min() if (k & (y < 0)).sum() > 5 else np.nan
        s += f"  {p:5.2f} {q:5.2f} {100 * (p - q):+5.0f}  "
    k = (np.abs(P[:, 0] - x0) < 1.25) & (P[:, 2] > 7.5) & (P[:, 2] < 10.5) & (np.abs(P[:, 1]) > 8)
    pp = P[k & (P[:, 1] > 0), 1]; qq = -P[k & (P[:, 1] < 0), 1]
    s += f"  {np.median(pp) if len(pp) else np.nan:5.2f} ({len(pp):2d}) / {np.median(qq) if len(qq) else np.nan:5.2f} ({len(qq):2d})"
    print(s)
