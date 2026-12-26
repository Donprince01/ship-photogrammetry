"""For listed points of a CSV, the points of a second CSV within R m and their dist_cm (signed distance to the run surface
at search time) - independent confirmation of where a run's surface is off. usage: near_new.py a.csv b.csv idx,idx R"""
import sys, csv, numpy as np
A = {int(r["point"].split()[-1]): r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
B = list(csv.DictReader(open(sys.argv[2], encoding="utf-8"))); R = float(sys.argv[4])
XB = np.array([[float(r[k]) for k in "xyz"] for r in B])
for k in [int(v) for v in sys.argv[3].split(",")]:
    a = A[k]; x = np.array([float(a[c]) for c in "xyz"]); d = np.linalg.norm(XB - x, axis=1)
    near = np.argsort(d)[:6]; near = near[d[near] < R]
    print(f"auto {k:3d} {a['region']:13s} ({x[0]:.2f},{x[1]:.2f},{x[2]:.2f}): " + ("; ".join(f"{B[i]['point']} at {d[i]:.2f} m dist {B[i]['dist_cm']}" for i in near) or "none"))
