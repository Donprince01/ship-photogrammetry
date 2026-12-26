"""Are the automatic points mirror-symmetric about y = 0? For each point on one side, find points on the other side
at nearly the same x and z (mirror neighbours) and compare |y|. usage: side_asym.py auto.csv [cps.csv]"""
import sys, csv, numpy as np
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
P = np.array([[float(r[k]) for k in "xyz"] for r in rows]); reg = np.array([r["region"] for r in rows])
def pairs(sel, dx=1.5, dz=0.4):
    S = P[sel]; port = S[S[:, 1] > 0]; stbd = S[S[:, 1] < 0]; out = []
    for p in port:
        k = (np.abs(stbd[:, 0] - p[0]) < dx) & (np.abs(stbd[:, 2] - p[2]) < dz)
        if k.any():
            q = stbd[k]; j = np.argmin(np.abs(q[:, 0] - p[0]) + np.abs(q[:, 2] - p[2]))
            out.append((p[0], p[2], p[1], -q[j, 1]))
    return np.array(out)
groups = [("hull x 10-40 (|y|>7, z<11)", (P[:, 0] < 40) & (P[:, 0] > 10) & (np.abs(P[:, 1]) > 7) & (P[:, 2] < 11)),
          ("hull x 40-65 (|y|>7, z<11)", (P[:, 0] >= 40) & (P[:, 0] < 65) & (np.abs(P[:, 1]) > 7) & (P[:, 2] < 11)),
          ("hull x 65-95 (|y|>5, z<14)", (P[:, 0] >= 65) & (np.abs(P[:, 1]) > 5) & (P[:, 2] < 14)),
          ("superstructure sides (|y|>7, z 11-22)", (np.abs(P[:, 1]) > 7) & (P[:, 2] >= 11) & (P[:, 2] < 22)),
          ("inner faces (2<|y|<7, z>11)", (np.abs(P[:, 1]) > 2) & (np.abs(P[:, 1]) < 7) & (P[:, 2] >= 11))]
print("pairs of a port point and a starboard point at nearly the same x (1.5 m) and z (0.4 m); port |y| minus stbd |y|:")
for name, sel in groups:
    o = pairs(sel)
    if len(o) == 0: print(f"  {name}: no pairs"); continue
    d = (o[:, 2] - o[:, 3]) * 100
    print(f"  {name:40s} pairs {len(o):4d}  port-stbd median {np.median(d):+6.1f} cm  (p25 {np.percentile(d, 25):+6.1f}, p75 {np.percentile(d, 75):+6.1f})"
          f"  -> centre offset {np.median(d) / 2:+5.1f} cm")
    if "hull" in name:
        for x0 in range(int(o[:, 0].min() // 5 * 5), int(o[:, 0].max()) + 1, 5):
            k = (o[:, 0] >= x0) & (o[:, 0] < x0 + 5)
            if k.sum() >= 3: print(f"      x {x0:3d}-{x0 + 5:3d}: n {k.sum():3d}  port |y| {np.median(o[k, 2]):5.2f}  stbd |y| {np.median(o[k, 3]):5.2f}  diff {np.median(d[k]):+6.1f} cm")
