"""Centre offset of the outer surfaces, delta(x, z) = (|y_port| - |y_stbd|) / 2 from port/stbd automatic-point pairs,
binned and smoothed; written as a grid for tools_shipsdf.py --sym-fix. usage: delta_field.py auto.csv out.npz"""
import sys, csv, numpy as np
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
P = np.array([[float(r[k]) for k in "xyz"] for r in rows])
sel = np.flatnonzero(np.abs(P[:, 1]) > 7.0)
port, stbd = sel[P[sel, 1] > 0], sel[P[sel, 1] < 0]
pr = []
for i in port:
    k = stbd[(np.abs(P[stbd, 0] - P[i, 0]) < 1.5) & (np.abs(P[stbd, 2] - P[i, 2]) < 0.4) & (np.abs(-P[stbd, 1] - P[i, 1]) < 0.6)]
    if len(k):
        j = k[np.argmin(np.abs(P[k, 0] - P[i, 0]) + 2 * np.abs(P[k, 2] - P[i, 2]))]
        pr.append(((P[i, 0] + P[j, 0]) / 2, (P[i, 2] + P[j, 2]) / 2, (P[i, 1] + P[j, 1]) / 2))
pr = np.array(pr); print(f"{len(pr)} outer pairs (|y| > 7)")
xs = np.arange(0, 104.1, 1.0); zs = np.arange(4, 28.1, 0.5)
X, Z = np.meshgrid(xs, zs, indexing="ij")
# kernel regression (Gaussian 3 m in x, 1.5 m in z) with a prior of 0 (weight of 3 pairs) so sparse areas fade to 0
num = np.zeros_like(X); den = np.full_like(X, 3.0)
for x, z, d in pr:
    w = np.exp(-0.5 * (((X - x) / 3.0) ** 2 + ((Z - z) / 1.5) ** 2))
    num += w * d; den += w
D = num / den
np.savez(sys.argv[2], xs=xs, zs=zs, delta=D)
print("delta (cm) by x (rows) and z (columns):")
print("   x   " + "".join(f"{z:6.1f}" for z in zs[::4]))
for i in range(25, 80, 5):
    print(f"  {xs[i]:4.0f} " + "".join(f"{D[i, j] * 100:6.1f}" for j in range(0, len(zs), 4)))
for lo, hi in ((5.5, 11.5),):
    k = (np.abs(P[:, 1]) > 7.6) & (P[:, 0] > 36) & (P[:, 0] < 68) & (P[:, 2] > lo) & (P[:, 2] < hi)
    print(f"hull zone points: port {(k & (P[:, 1] > 0)).sum()}, stbd {(k & (P[:, 1] < 0)).sum()}")
