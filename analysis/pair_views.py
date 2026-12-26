"""Mirror CP pairs: triangulate each point from (a) photos that see BOTH points (from astern/ahead/above: the width is
lateral there) and (b) photos that see only one (side views: the width is depth). usage: pair_views.py a/b ..."""
import sys, numpy as np
exec(open(r"C:/Projects/Turva-Photogrammetry/scratch/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
for pr in sys.argv[1:]:
    a, b = pr.split("/"); A, B = f"point {a}", f"point {b}"
    na = {n for n, _, _ in clicks[A]}; nb = {n for n, _, _ in clicks[B]}; both = na & nb
    out = []
    for lab in (A, B):
        allr = [(n, ray_click(n, u, v)) for n, u, v in clicks[lab]]
        res = []
        for nm, sub in (("all", allr), ("both-photos", [r for r in allr if r[0] in both]), ("one-side", [r for r in allr if r[0] not in both])):
            rr = [r for _, r in sub]
            if len(rr) >= 3 and azim_spread(rr) > 2:
                X = tri(rr)[0]; res.append((nm, X, len(rr), azim_spread(rr)))
            else: res.append((nm, None, len(rr), 0))
        out.append(res)
    print(f"== pair {pr}: photos seeing both {len(both)}")
    for k in range(3):
        (nm, Xa, n1, s1), (_, Xb, n2, s2) = out[0][k], out[1][k]
        if Xa is None or Xb is None: print(f"   {nm:12s} n {n1}/{n2}: too few"); continue
        Pp, Ss = (Xa, Xb) if Xa[1] > 0 else (Xb, Xa)
        print(f"   {nm:12s} n {n1:3d}/{n2:3d} (az {s1:5.1f}/{s2:5.1f}):  port |y| {Pp[1]:6.3f}  stbd |y| {-Ss[1]:6.3f}  diff {(Pp[1] + Ss[1]) * 100:+6.1f} cm  centre {(Pp[1] + Ss[1]) * 50:+5.1f}  x {Pp[0]:5.2f}/{Ss[0]:5.2f} z {Pp[2]:5.2f}/{Ss[2]:5.2f}")
