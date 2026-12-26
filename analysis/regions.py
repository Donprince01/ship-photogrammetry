import csv, sys, numpy as np
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
for g in sorted(set(r["region"] for r in rows)):
    P = np.array([[float(r[k]) for k in "xyz"] for r in rows if r["region"] == g])
    print(f"{g:14s} n {len(P):3d}  x {P[:,0].min():5.1f}..{P[:,0].max():5.1f}  y {P[:,1].min():6.1f}..{P[:,1].max():6.1f}  z {P[:,2].min():5.1f}..{P[:,2].max():5.1f}")
