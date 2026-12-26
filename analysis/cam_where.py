"""Where are the cameras of a source that clicked a control point? usage: cam_where.py point_label source [point_label2]"""
import sys, csv, collections, numpy as np
sys.path.insert(0, "."); sys.argv += []
exec(open(r"C:/Projects/Turva-Photogrammetry/scratch/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
src_want = sys.argv[2].casefold()
for lab in sys.argv[1].split(","):
    lab = f"point {lab}"
    print(f"== {lab}")
    for n, u, v in sorted(clicks[lab]):
        if not n.startswith(src_want): continue
        R, t, (f, cx, cy, kk) = seed[n]; C = -R.T @ t; d = R.T @ np.array([0, 0, 1.0])
        print(f"  {n:34s} cam ({C[0]:7.1f} {C[1]:7.1f} {C[2]:6.1f})  dist to CP {np.linalg.norm(C - bp[lab]):6.1f} m  f {f:7.0f}  look ({d[0]:+.2f} {d[1]:+.2f} {d[2]:+.2f})")
