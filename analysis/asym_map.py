"""Map of the port/stbd mismatch along the ship and by height, from the user's mirror-pair control points
(pixel-weighted free triangulation with BA12 cameras) and from automatic-point pairs; and which photo sources drive it
(leave-one-source-out over all pairs of a zone). usage: asym_map.py auto.csv"""
import sys, csv, collections, numpy as np
exec(open(r"C:/Projects/Turva-Photogrammetry/scratch/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
def auto_rays(r):
    out = []
    for o in r["obs"].split(";"):
        n, uv = o.split("@"); u, v = map(float, uv.split(","))
        if n.casefold() in pin: out.append((src(n), ray_pin(n, u, v)))
    return out

pairs = [(0,5),(1,6),(3,7),(4,8),(13,14),(12,11),(9,10),(19,22),(21,20),(39,40),(16,15),(44,46),(36,37),(38,41),(17,18),
         (48,47),(24,32),(53,54),(55,56),(58,60),(59,61),(77,78),(79,80),(62,63),(65,66)]
cpX = {}
for lab in {f"point {a}" for p in pairs for a in p}:
    cr = [(src(n), ray_click(n, u, v)) for n, u, v in clicks.get(lab, [])]
    if len(cr) >= 3 and azim_spread([r for _, r in cr]) > 3:
        cpX[lab] = (tri([r for _, r in cr])[0], cr)
print("user mirror pairs, free (pixel-weighted): x, z, |y| of each, port |y| - stbd |y|")
for a, b in pairs:
    A, B = f"point {a}", f"point {b}"
    if A in cpX and B in cpX:
        Xa, Xb = cpX[A][0], cpX[B][0]
        P, S = (Xa, Xb) if Xa[1] > 0 else (Xb, Xa)
        print(f"   {a:2d}/{b:2d}  x {P[0]:5.1f}  z {P[2]:4.1f}  port |y| {P[1]:6.3f}  stbd |y| {-S[1]:6.3f}  diff {(P[1] + S[1]) * 100:+6.1f} cm   (clicks {len(cpX[A][1])}/{len(cpX[B][1])})")

# automatic pairs (same x within 1.5 m, z within 0.4 m, both |y| > 2)
P = np.array([[float(r[k]) for k in "xyz"] for r in rows])
port = np.flatnonzero(P[:, 1] > 2); stbd = np.flatnonzero(P[:, 1] < -2)
prs = []
for i in port:
    k = stbd[(np.abs(P[stbd, 0] - P[i, 0]) < 1.5) & (np.abs(P[stbd, 2] - P[i, 2]) < 0.4) & (np.abs(-P[stbd, 1] - P[i, 1]) < 0.8)]
    if len(k):
        j = k[np.argmin(np.abs(P[k, 0] - P[i, 0]) + np.abs(P[k, 2] - P[i, 2]))]; prs.append((i, j))
prs = np.array(prs)
d = (P[prs[:, 0], 1] + P[prs[:, 1], 1]) * 100       # port |y| - stbd |y|  (cm)
xm = (P[prs[:, 0], 0] + P[prs[:, 1], 0]) / 2; zm = (P[prs[:, 0], 2] + P[prs[:, 1], 2]) / 2; ym = (P[prs[:, 0], 1] - P[prs[:, 1], 1]) / 2
print(f"\nautomatic pairs: {len(prs)}; port |y| - stbd |y| median (cm) by x (rows) and height z (columns)")
zb = [(4, 8), (8, 11), (11, 15), (15, 19), (19, 26)]
print("   x \\ z    " + "".join(f"{a:>3d}-{b:<3d}      " for a, b in zb))
for x0 in range(0, 105, 10):
    s = f"  {x0:3d}-{x0 + 10:<3d}  "
    for a, b in zb:
        k = (xm >= x0) & (xm < x0 + 10) & (zm >= a) & (zm < b)
        s += f"{np.median(d[k]):+6.1f} ({k.sum():3d})  " if k.sum() >= 3 else "      .       "
    print(s)
print("\n by |y| (x 40-65):")
for a, b in ((2, 5), (5, 7), (7, 8.5), (8.5, 10)):
    k = (xm >= 40) & (xm < 65) & (ym >= a) & (ym < b)
    if k.sum() >= 3: print(f"   |y| {a}-{b}: {np.median(d[k]):+6.1f} cm  ({k.sum()} pairs)")

# leave-one-source-out for the midship zone: re-triangulate every point of the zone's pairs without one source
zone = (xm >= 40) & (xm < 65) & (ym > 7)
ids = sorted(set(prs[zone].ravel()))
R = {i: auto_rays(rows[i]) for i in ids}
X0 = {i: tri([r for _, r in R[i]])[0] for i in ids}
cnt = collections.Counter(s for i in ids for s in {s for s, _ in R[i]})
base = np.median([(X0[i][1] + X0[j][1]) * 100 for i, j in prs[zone]])
print(f"\nmidship hull/side zone: {zone.sum()} pairs, {len(ids)} points, re-triangulated diff {base:+.1f} cm")
for s, k in cnt.most_common(18):
    Xs = {}
    for i in ids:
        rest = [r for ss, r in R[i] if ss != s]
        Xs[i] = tri(rest, X0[i])[0] if len(rest) >= 3 and azim_spread(rest) > 2 else None
    dd = [(Xs[i][1] + Xs[j][1]) * 100 for i, j in prs[zone] if Xs[i] is not None and Xs[j] is not None]
    pm = [(Xs[i][1] - X0[i][1]) * 100 for i in ids if Xs[i] is not None and P[i, 1] > 0 and s in {q for q, _ in R[i]}]
    sm = [(Xs[i][1] - X0[i][1]) * 100 for i in ids if Xs[i] is not None and P[i, 1] < 0 and s in {q for q, _ in R[i]}]
    print(f"   without {s[:40]:40s} in {k:3d} pts: diff {np.median(dd):+6.1f} cm   port pts move {np.median(pm) if pm else 0:+5.1f} ({len(pm)})  stbd pts move {np.median(sm) if sm else 0:+5.1f} ({len(sm)})")
