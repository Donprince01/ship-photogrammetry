"""Half-breadth of a run's mesh on each side per x station, and overall length, to compare with the official 95.9 x 17.4 m."""
import sys, numpy as np
V = []
with open(sys.argv[1], "rb") as f:
    for line in f:
        if line[:2] == b"v ": V.append(line[2:].split()[:3])
        elif line[:1] == b"f": break
V = np.array(V, dtype=np.float32); print(f"{len(V)} vertices")
x, y, z = V.T
hull = z > 4.7
print(f"x range above the waterline cut: {x[hull].min():.2f} .. {x[hull].max():.2f} m  (length {x[hull].max() - x[hull].min():.2f})")
print(" x station | z 6-10.5: port max y  stbd max -y  diff cm | z 11-20: port  stbd  diff cm")
for x0 in (20, 30, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85):
    k = np.abs(x - x0) < 0.5
    out = []
    for z0, z1 in ((6, 10.5), (11, 20)):
        kk = k & (z > z0) & (z < z1)
        p = np.percentile(y[kk & (y > 0)], 99.5) if (kk & (y > 0)).sum() > 20 else np.nan
        s = -np.percentile(y[kk & (y < 0)], 0.5) if (kk & (y < 0)).sum() > 20 else np.nan
        out.append((p, s))
    (p1, s1), (p2, s2) = out
    print(f"   {x0:5.1f}  |          {p1:6.2f}      {s1:6.2f}   {100 * (p1 - s1):+6.1f} |          {p2:6.2f} {s2:6.2f} {100 * (p2 - s2):+6.1f}")
